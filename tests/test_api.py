"""覆盖 接口方案_v1.md 全部协议与边界条件的单元测试（Mock 模式，无需 GPU）。"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from config import MODEL_ID_CARD, MODEL_JA_DOC, Settings
from app import create_app


def _make_pdf_bytes(num_pages: int) -> bytes:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


_FAKE_IMG_B64 = base64.b64encode(b"\xff\xd8\xff\xe0fakejpeg").decode("ascii")
_API_KEY = "sk-test-secret"


@pytest.fixture()
def client() -> TestClient:
    settings = Settings(
        api_keys={_API_KEY},
        max_body_bytes=20 * 1024 * 1024,
        max_pdf_pages=5,
        mock_mode=True,
    )
    return TestClient(create_app(settings))


def test_auth_required_and_request_id(client: TestClient):
    resp = client.post("/chat/completions", json={"model": MODEL_ID_CARD, "messages": []})
    assert resp.status_code == 401
    assert resp.headers.get("X-Request-Id", "").startswith("req_")
    assert resp.json()["error"]["code"] == "invalid_api_key"

    resp2 = client.post("/v1/messages", json={"model": MODEL_ID_CARD, "max_tokens": 512, "messages": []})
    assert resp2.status_code == 401
    assert resp2.json()["type"] == "error"


def test_openai_id_card_sync_and_custom_prompt(client: TestClient):
    resp = client.post(
        "/chat/completions",
        headers={"Authorization": f"Bearer {_API_KEY}"},
        json={
            "model": MODEL_ID_CARD,
            "speed_tier": "fast",
            "skip_preprocess": True,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_FAKE_IMG_B64}"}},
                        {"type": "text", "text": "Extract only surname"},
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("X-Request-Id")
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert len(body["choices"]) == 1
    parsed = json.loads(body["choices"][0]["message"]["content"])
    assert parsed["surname"] == "Qerimi"


def test_openai_pdf_requires_stream_and_forbids_skip_preprocess(client: TestClient):
    pdf_b64 = base64.b64encode(_make_pdf_bytes(2)).decode("ascii")
    headers = {"Authorization": f"Bearer {_API_KEY}"}

    # 未开 stream -> 400
    r1 = client.post(
        "/chat/completions",
        headers=headers,
        json={
            "model": MODEL_JA_DOC,
            "stream": False,
            "messages": [{"role": "user", "content": [{"type": "file", "file": {"filename": "a.pdf", "file_data": f"data:application/pdf;base64,{pdf_b64}"}}]}],
        },
    )
    assert r1.status_code == 400

    # PDF + skip_preprocess=True -> 400
    r2 = client.post(
        "/chat/completions",
        headers=headers,
        json={
            "model": MODEL_JA_DOC,
            "stream": True,
            "skip_preprocess": True,
            "messages": [{"role": "user", "content": [{"type": "file", "file": {"filename": "a.pdf", "file_data": f"data:application/pdf;base64,{pdf_b64}"}}]}],
        },
    )
    assert r2.status_code == 400

    # 身份证模型传 PDF -> 404
    r3 = client.post(
        "/chat/completions",
        headers=headers,
        json={
            "model": MODEL_ID_CARD,
            "stream": True,
            "messages": [{"role": "user", "content": [{"type": "file", "file": {"filename": "a.pdf", "file_data": f"data:application/pdf;base64,{pdf_b64}"}}]}],
        },
    )
    assert r3.status_code == 404


def test_openai_pdf_stream_with_page_range_and_usage(client: TestClient):
    pdf_b64 = base64.b64encode(_make_pdf_bytes(4)).decode("ascii")
    resp = client.post(
        "/chat/completions",
        headers={"Authorization": f"Bearer {_API_KEY}"},
        json={
            "model": MODEL_JA_DOC,
            "stream": True,
            "speed_tier": "fast",
            "page_range": "1,3-4",
            "messages": [{"role": "user", "content": [{"type": "file", "file": {"filename": "a.pdf", "file_data": f"data:application/pdf;base64,{pdf_b64}"}}]}],
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    usage_chunk = json.loads(lines[-2][6:])
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"]["total_tokens"] > 0
    full_text = "".join(
        (json.loads(ln[6:])["choices"][0]["delta"].get("content", ""))
        for ln in lines[:-2]
        if json.loads(ln[6:])["choices"]
    )
    assert "碧洋総合自動車保険" in full_text
    assert "page 3" in full_text and "page 4" in full_text


def test_pdf_over_max_pages_returns_413(client: TestClient):
    pdf_b64 = base64.b64encode(_make_pdf_bytes(6)).decode("ascii")
    resp = client.post(
        "/chat/completions",
        headers={"Authorization": f"Bearer {_API_KEY}"},
        json={
            "model": MODEL_JA_DOC,
            "stream": True,
            "messages": [{"role": "user", "content": [{"type": "file", "file": {"filename": "big.pdf", "file_data": f"data:application/pdf;base64,{pdf_b64}"}}]}],
        },
    )
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "payload_too_large"


def test_anthropic_image_sync_and_pdf_stream(client: TestClient):
    headers = {"x-api-key": _API_KEY, "anthropic-version": "2023-06-01"}
    r_img = client.post(
        "/v1/messages",
        headers=headers,
        json={
            "model": MODEL_ID_CARD,
            "max_tokens": 512,
            "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _FAKE_IMG_B64}}]}],
        },
    )
    assert r_img.status_code == 200
    assert r_img.json()["type"] == "message"
    assert r_img.json()["stop_reason"] == "end_turn"

    pdf_b64 = base64.b64encode(_make_pdf_bytes(2)).decode("ascii")
    r_pdf = client.post(
        "/v1/messages",
        headers=headers,
        json={
            "model": MODEL_JA_DOC,
            "max_tokens": 4096,
            "stream": True,
            "messages": [{"role": "user", "content": [{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64}}]}],
        },
    )
    assert r_pdf.status_code == 200
    assert "event: message_start" in r_pdf.text
    assert "event: content_block_delta" in r_pdf.text
    assert "event: message_stop" in r_pdf.text


def test_list_models(client: TestClient):
    resp = client.get("/v1/models", headers={"Authorization": f"Bearer {_API_KEY}"})
    assert resp.status_code == 200
    ids = {m["id"] for m in resp.json()["data"]}
    assert ids == {MODEL_ID_CARD, MODEL_JA_DOC}
