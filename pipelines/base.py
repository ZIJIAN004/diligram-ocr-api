"""底层 vLLM OpenAI-compatible 客户端封装（供身份证与日语文档直接推理复用）。"""
from __future__ import annotations

import base64
import json
from typing import AsyncIterator

import httpx

from schemas import APIError, OCRResult, StreamEvent, Usage


async def call_vllm_sync(
    base_url: str,
    served_model: str,
    image_bytes: bytes,
    mime_type: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
) -> OCRResult:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": served_model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{base_url}/chat/completions", json=payload)
    except httpx.HTTPError as exc:
        raise APIError(500, "internal_error", f"底层推理服务连接失败: {exc}", "server_error") from exc

    if resp.status_code >= 400:
        raise APIError(
            500,
            "internal_error",
            f"底层推理服务返回 {resp.status_code}: {resp.text[:300]}",
            "server_error",
        )
    data = resp.json()
    choice = (data.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content", "")
    finish_reason = choice.get("finish_reason") or "stop"
    u = data.get("usage") or {}
    return OCRResult(
        content=content,
        finish_reason=finish_reason,
        usage=Usage(
            prompt_tokens=int(u.get("prompt_tokens", 0)),
            completion_tokens=int(u.get("completion_tokens", 0)),
        ),
    )


async def call_vllm_stream(
    base_url: str,
    served_model: str,
    image_bytes: bytes,
    mime_type: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
) -> AsyncIterator[StreamEvent]:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": served_model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    usage = Usage()
    finish_reason = "stop"
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", f"{base_url}/chat/completions", json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(f"底层推理服务返回 {resp.status_code}: {body[:300]}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                chunk = json.loads(raw)
                if chunk.get("usage"):
                    u = chunk["usage"]
                    usage = Usage(
                        prompt_tokens=int(u.get("prompt_tokens", 0)),
                        completion_tokens=int(u.get("completion_tokens", 0)),
                    )
                choices = chunk.get("choices") or []
                if choices:
                    delta_text = (choices[0].get("delta") or {}).get("content") or ""
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
                    if delta_text:
                        yield StreamEvent(delta=delta_text)
    yield StreamEvent(done=True, finish_reason=finish_reason, usage=usage)
