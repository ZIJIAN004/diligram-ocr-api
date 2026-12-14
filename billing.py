"""结构化计费审计日志：按 (model, speed_tier) + 实际 usage 记录每次请求用量。"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

from schemas import Usage

billing_logger = logging.getLogger("diligram.billing")
if not billing_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    billing_logger.addHandler(_handler)
    billing_logger.setLevel(logging.INFO)
    billing_logger.propagate = False


def hash_api_key(raw_key: str) -> str:
    if not raw_key:
        return "anonymous"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]


def record_billing_event(
    *,
    request_id: str,
    api_key_id: str,
    protocol: str,
    model: str,
    speed_tier: str,
    is_pdf: bool,
    stream: bool,
    usage: Usage,
    latency_ms: float,
    status: str = "ok",
    error_code: str | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event": "billing_usage",
        "ts": int(time.time()),
        "request_id": request_id,
        "api_key_id": api_key_id,
        "protocol": protocol,
        "model": model,
        "speed_tier": speed_tier,
        "input_type": "pdf" if is_pdf else "image",
        "stream": stream,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "latency_ms": round(latency_ms, 2),
        "status": status,
    }
    if error_code:
        event["error_code"] = error_code
    billing_logger.info(json.dumps(event, ensure_ascii=False))
    return event
