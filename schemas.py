"""OpenAI / Anthropic 请求解析、统一校验与响应/SSE 格式化。"""
from __future__ import annotations

import base64
import json
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

from config import (
    ALLOWED_IMAGE_MIMES,
    ALLOWED_SPEED_TIERS,
    MODEL_ID_CARD,
    PDF_MIME,
    SUPPORTED_MODELS,
    Settings,
)


class APIError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        error_type: str = "invalid_request_error",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.error_type = error_type


@dataclass
class OCRRequest:
    model: str
    file_bytes: bytes
    mime_type: str
    filename: str
    stream: bool
    max_tokens: int
    speed_tier: str
    skip_preprocess: bool
    page_range: str | None
    custom_prompt: str | None

    @property
    def is_pdf(self) -> bool:
        return self.mime_type == PDF_MIME


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class OCRResult:
    content: str
    finish_reason: str = "stop"
    usage: Usage = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.usage is None:
            self.usage = Usage()


@dataclass
class StreamEvent:
    """内部统一流式事件：delta 文本或最终结束信号。"""
    delta: str = ""
    done: bool = False
    finish_reason: str = "stop"
    usage: Usage | None = None


_DATA_URI_RE = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)


def _decode_data_uri(uri: str) -> tuple[str, bytes]:
    m = _DATA_URI_RE.match(uri.strip())
    if not m:
        raise APIError(400, "invalid_request", "文件必须使用 data:<mime>;base64,<data> 格式")
    mime = m.group(1).strip().lower()
    raw_b64 = m.group(2).strip()
    return mime, _decode_b64(raw_b64)


def _decode_b64(raw_b64: str) -> bytes:
    try:
        data = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise APIError(400, "invalid_request", f"Base64 解码失败: {exc}") from exc
    if not data:
        raise APIError(400, "invalid_request", "上传文件内容为空")
    return data


def parse_page_range(page_range: str, total_pages: int | None = None) -> list[int]:
    """解析 '1-5,8' 为 1-based 升序页码列表；语法非法抛 400。"""
    if not isinstance(page_range, str) or not page_range.strip():
        raise APIError(400, "invalid_request", "page_range 必须是非空字符串，如 '1-5,8'")
    pages: set[int] = set()
    for part in page_range.split(","):
        token = part.strip()
        if not token:
            raise APIError(400, "invalid_request", f"page_range 格式非法: {page_range!r}")
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                raise APIError(400, "invalid_request", f"page_range 范围非法: {token!r}")
            start, end = int(bounds[0]), int(bounds[1])
            if start < 1 or end < start:
                raise APIError(400, "invalid_request", f"page_range 页码非法: {token!r}")
            pages.update(range(start, end + 1))
        else:
            if not token.isdigit() or int(token) < 1:
                raise APIError(400, "invalid_request", f"page_range 页码非法: {token!r}")
            pages.add(int(token))
    ordered = sorted(pages)
    if total_pages is not None:
        ordered = [p for p in ordered if p <= total_pages]
        if not ordered:
            raise APIError(400, "invalid_request", f"page_range 超出 PDF 总页数 ({total_pages})")
    return ordered


def _validate_common_fields(body: dict[str, Any], protocol: str, settings: Settings) -> OCRRequest:
    if not isinstance(body, dict):
        raise APIError(400, "invalid_request", "请求体必须是 JSON 对象")

    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise APIError(400, "invalid_request", "缺少必填字段 model")
    if model not in SUPPORTED_MODELS:
        raise APIError(404, "model_not_found", f"模型不存在: {model}", error_type="not_found_error")

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise APIError(400, "invalid_request", "stream 必须是布尔值")

    if protocol == "anthropic":
        max_tokens = body.get("max_tokens")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise APIError(400, "invalid_request", "Anthropic 接口必须提供正整数 max_tokens")
    else:
        max_tokens = body.get("max_tokens", 512)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise APIError(400, "invalid_request", "max_tokens 必须是正整数")

    speed_tier = body.get("speed_tier", "standard")
    if speed_tier not in ALLOWED_SPEED_TIERS:
        raise APIError(400, "invalid_request", "speed_tier 仅支持 'standard' 或 'fast'")

    skip_preprocess = body.get("skip_preprocess", False)
    if not isinstance(skip_preprocess, bool):
        raise APIError(400, "invalid_request", "skip_preprocess 必须是布尔值")

    page_range = body.get("page_range")
    if page_range is not None:
        parse_page_range(page_range)

    messages = body.get("messages")
    if not isinstance(messages, list) or len(messages) != 1 or not isinstance(messages[0], dict):
        raise APIError(400, "invalid_request", "messages 必须包含 1 条 user 消息")
    msg = messages[0]
    if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
        raise APIError(400, "invalid_request", "messages[0] 必须是 role='user' 且 content 为数组")

    file_bytes: bytes | None = None
    mime_type: str | None = None
    filename = "upload"
    custom_prompt: str | None = None

    for block in msg["content"]:
        if not isinstance(block, dict):
            raise APIError(400, "invalid_request", "content 元素必须是对象")
        btype = block.get("type")
        if btype == "text":
            text = block.get("text")
            if isinstance(text, str) and text.strip():
                custom_prompt = text.strip()
        elif protocol == "openai" and btype == "image_url":
            if file_bytes is not None:
                raise APIError(400, "invalid_request", "单次请求仅支持上传 1 个文件")
            url = (block.get("image_url") or {}).get("url")
            if not isinstance(url, str):
                raise APIError(400, "invalid_request", "image_url.url 缺失")
            mime_type, file_bytes = _decode_data_uri(url)
            filename = "image"
        elif protocol == "openai" and btype == "file":
            if file_bytes is not None:
                raise APIError(400, "invalid_request", "单次请求仅支持上传 1 个文件")
            fobj = block.get("file") or {}
            file_data = fobj.get("file_data")
            if not isinstance(file_data, str):
                raise APIError(400, "invalid_request", "file.file_data 缺失")
            mime_type, file_bytes = _decode_data_uri(file_data)
            filename = str(fobj.get("filename") or "document.pdf")
        elif protocol == "anthropic" and btype in ("image", "document"):
            if file_bytes is not None:
                raise APIError(400, "invalid_request", "单次请求仅支持上传 1 个文件")
            src = block.get("source") or {}
            if src.get("type") != "base64":
                raise APIError(400, "invalid_request", "v1 仅支持 source.type='base64'")
            media_type = str(src.get("media_type") or "").strip().lower()
            data_str = src.get("data")
            if not isinstance(data_str, str):
                raise APIError(400, "invalid_request", "source.data 缺失")
            mime_type = media_type
            file_bytes = _decode_b64(data_str)
            filename = "document.pdf" if btype == "document" else "image"
        else:
            raise APIError(400, "invalid_request", f"不支持的 content 块类型: {btype}")

    if file_bytes is None or mime_type is None:
        raise APIError(400, "invalid_request", "缺少图片或 PDF 文件")

    if mime_type not in ALLOWED_IMAGE_MIMES and mime_type != PDF_MIME:
        raise APIError(400, "invalid_request", f"不支持的 MIME 类型: {mime_type}")

    if mime_type == PDF_MIME:
        if model == MODEL_ID_CARD:
            raise APIError(
                404,
                "model_not_found",
                f"模型 {MODEL_ID_CARD} 不支持 PDF 输入",
                error_type="not_found_error",
            )
        if not stream:
            raise APIError(400, "invalid_request", "PDF 输入必须设置 stream=true")
        if skip_preprocess:
            raise APIError(400, "invalid_request", "PDF 输入不支持 skip_preprocess=true")

    # 仅身份证模型生效自定义提示词
    if model != MODEL_ID_CARD:
        custom_prompt = None

    return OCRRequest(
        model=model,
        file_bytes=file_bytes,
        mime_type=mime_type,
        filename=filename,
        stream=stream,
        max_tokens=max_tokens,
        speed_tier=speed_tier,
        skip_preprocess=skip_preprocess,
        page_range=page_range,
        custom_prompt=custom_prompt,
    )


def parse_openai_request(body: dict[str, Any], settings: Settings) -> OCRRequest:
    return _validate_common_fields(body, "openai", settings)


def parse_anthropic_request(body: dict[str, Any], settings: Settings) -> OCRRequest:
    return _validate_common_fields(body, "anthropic", settings)


# ---------- OpenAI 响应 / SSE 格式化 ----------

def new_openai_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:12]}"


def format_openai_response(req_id: str, model: str, result: OCRResult) -> dict[str, Any]:
    return {
        "id": req_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.content},
                "finish_reason": result.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "total_tokens": result.usage.total_tokens,
        },
    }


def format_openai_sse_chunk(
    req_id: str,
    model: str,
    created: int,
    *,
    delta: dict[str, Any],
    finish_reason: str | None = None,
) -> str:
    payload = {
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def format_openai_sse_usage(req_id: str, model: str, created: int, usage: Usage) -> str:
    payload = {
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        },
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def format_openai_sse_error(message: str, code: str = "internal_error") -> str:
    payload = {"error": {"type": "server_error", "code": code, "message": message}}
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


# ---------- Anthropic 响应 / SSE 格式化 ----------

def new_anthropic_id() -> str:
    return f"msg_{uuid.uuid4().hex[:12]}"


def _to_anthropic_stop_reason(finish_reason: str) -> str:
    return "max_tokens" if finish_reason == "length" else "end_turn"


def format_anthropic_response(msg_id: str, model: str, result: OCRResult) -> dict[str, Any]:
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": result.content}],
        "stop_reason": _to_anthropic_stop_reason(result.finish_reason),
        "usage": {
            "input_tokens": result.usage.prompt_tokens,
            "output_tokens": result.usage.completion_tokens,
        },
    }


def format_anthropic_sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
