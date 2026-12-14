"""Diligram OCR API v1 统一入口（OpenAI Chat Completions + Anthropic Messages 兼容）。"""
from __future__ import annotations

import json
import time
import uuid
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from config import MODEL_ID_CARD, SUPPORTED_MODELS, Settings, load_settings
from pipelines.id_card import IdCardPipeline
from pipelines.ja_doc import JaDocPipeline
from schemas import (
    APIError,
    OCRRequest,
    Usage,
    format_anthropic_response,
    format_anthropic_sse_event,
    format_openai_response,
    format_openai_sse_chunk,
    format_openai_sse_error,
    format_openai_sse_usage,
    new_anthropic_id,
    new_openai_id,
    parse_anthropic_request,
    parse_openai_request,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    id_card_pipe = IdCardPipeline(cfg)
    ja_doc_pipe = JaDocPipeline(cfg)

    app = FastAPI(title="Diligram OCR API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-Id"],
    )

    def _error_response(
        protocol: str,
        request_id: str,
        status_code: int,
        code: str,
        message: str,
        error_type: str,
    ) -> JSONResponse:
        if protocol == "anthropic":
            body = {"type": "error", "error": {"type": error_type, "message": message}}
        else:
            body = {"error": {"type": error_type, "code": code, "message": message}}
        return JSONResponse(
            status_code=status_code,
            content=body,
            headers={"X-Request-Id": request_id},
        )

    def _check_auth(request: Request, protocol: str) -> None:
        if not cfg.api_keys:
            return
        if protocol == "anthropic":
            token = (request.headers.get("x-api-key") or "").strip()
        else:
            auth = (request.headers.get("authorization") or "").strip()
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if not token or token not in cfg.api_keys:
            raise APIError(
                401,
                "invalid_api_key",
                "缺少 API Key 或 API Key 无效",
                error_type="authentication_error",
            )

    async def _read_json_body(request: Request) -> dict:
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > cfg.max_body_bytes:
            raise APIError(
                413,
                "payload_too_large",
                f"请求体超过上限 ({cfg.max_body_bytes // (1024 * 1024)} MB)",
                error_type="request_too_large",
            )
        raw = await request.body()
        if len(raw) > cfg.max_body_bytes:
            raise APIError(
                413,
                "payload_too_large",
                f"请求体超过上限 ({cfg.max_body_bytes // (1024 * 1024)} MB)",
                error_type="request_too_large",
            )
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise APIError(400, "invalid_request", f"JSON 解析失败: {exc}") from exc

    def _select_pipeline(model: str):
        return id_card_pipe if model == MODEL_ID_CARD else ja_doc_pipe

    async def _openai_sse_stream(req: OCRRequest) -> AsyncIterator[str]:
        pipe = _select_pipeline(req.model)
        req_id = new_openai_id()
        created = int(time.time())
        first = True
        final_usage = Usage()
        final_reason = "stop"
        try:
            async for ev in pipe.run_stream(req):
                if ev.delta:
                    delta = {"role": "assistant", "content": ev.delta} if first else {"content": ev.delta}
                    first = False
                    yield format_openai_sse_chunk(req_id, req.model, created, delta=delta, finish_reason=None)
                if ev.done:
                    final_reason = ev.finish_reason
                    if ev.usage:
                        final_usage = ev.usage
            yield format_openai_sse_chunk(req_id, req.model, created, delta={}, finish_reason=final_reason)
            yield format_openai_sse_usage(req_id, req.model, created, final_usage)
            yield "data: [DONE]\n\n"
        except APIError as exc:
            yield format_openai_sse_error(exc.message, code=exc.code)
        except Exception as exc:
            yield format_openai_sse_error(str(exc), code="internal_error")

    async def _anthropic_sse_stream(req: OCRRequest) -> AsyncIterator[str]:
        pipe = _select_pipeline(req.model)
        msg_id = new_anthropic_id()
        final_usage = Usage()
        final_reason = "end_turn"
        yield format_anthropic_sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": req.model,
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )
        yield format_anthropic_sse_event(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        )
        try:
            async for ev in pipe.run_stream(req):
                if ev.delta:
                    yield format_anthropic_sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": ev.delta},
                        },
                    )
                if ev.done:
                    final_reason = "max_tokens" if ev.finish_reason == "length" else "end_turn"
                    if ev.usage:
                        final_usage = ev.usage
            yield format_anthropic_sse_event("content_block_stop", {"type": "content_block_stop", "index": 0})
            yield format_anthropic_sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": final_reason},
                    "usage": {"output_tokens": final_usage.completion_tokens},
                },
            )
            yield format_anthropic_sse_event("message_stop", {"type": "message_stop"})
        except Exception as exc:
            yield format_anthropic_sse_event(
                "error",
                {"type": "error", "error": {"type": "api_error", "message": str(exc)}},
            )

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "mock_mode": cfg.mock_mode, "models": list(SUPPORTED_MODELS)}

    @app.get("/models")
    @app.get("/v1/models")
    async def list_models(request: Request):
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        try:
            _check_auth(request, "openai")
        except APIError as exc:
            return _error_response("openai", request_id, exc.status_code, exc.code, exc.message, exc.error_type)
        now = int(time.time())
        return JSONResponse(
            content={
                "object": "list",
                "data": [{"id": m, "object": "model", "created": now, "owned_by": "diligram"} for m in SUPPORTED_MODELS],
            },
            headers={"X-Request-Id": request_id},
        )

    @app.post("/chat/completions")
    @app.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request):
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        try:
            _check_auth(request, "openai")
            body = await _read_json_body(request)
            ocr_req = parse_openai_request(body, cfg)
            # 若为 PDF，先同步做一次页数校验，超 50 页能在建立 SSE 前直接返回 HTTP 413
            if ocr_req.is_pdf:
                from pipelines.ja_doc import inspect_and_slice_pdf
                inspect_and_slice_pdf(ocr_req.file_bytes, cfg.max_pdf_pages, ocr_req.page_range)
            if ocr_req.stream:
                return StreamingResponse(
                    _openai_sse_stream(ocr_req),
                    media_type="text/event-stream",
                    headers={"X-Request-Id": request_id, "Cache-Control": "no-cache"},
                )
            result = await _select_pipeline(ocr_req.model).run_sync(ocr_req)
            return JSONResponse(
                content=format_openai_response(new_openai_id(), ocr_req.model, result),
                headers={"X-Request-Id": request_id},
            )
        except APIError as exc:
            return _error_response("openai", request_id, exc.status_code, exc.code, exc.message, exc.error_type)
        except Exception as exc:
            return _error_response("openai", request_id, 500, "internal_error", str(exc), "server_error")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        try:
            _check_auth(request, "anthropic")
            body = await _read_json_body(request)
            ocr_req = parse_anthropic_request(body, cfg)
            if ocr_req.is_pdf:
                from pipelines.ja_doc import inspect_and_slice_pdf
                inspect_and_slice_pdf(ocr_req.file_bytes, cfg.max_pdf_pages, ocr_req.page_range)
            if ocr_req.stream:
                return StreamingResponse(
                    _anthropic_sse_stream(ocr_req),
                    media_type="text/event-stream",
                    headers={"X-Request-Id": request_id, "Cache-Control": "no-cache"},
                )
            result = await _select_pipeline(ocr_req.model).run_sync(ocr_req)
            return JSONResponse(
                content=format_anthropic_response(new_anthropic_id(), ocr_req.model, result),
                headers={"X-Request-Id": request_id},
            )
        except APIError as exc:
            return _error_response("anthropic", request_id, exc.status_code, exc.code, exc.message, exc.error_type)
        except Exception as exc:
            return _error_response("anthropic", request_id, 500, "internal_error", str(exc), "api_error")

    return app


app = create_app()
