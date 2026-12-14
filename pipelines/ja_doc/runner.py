"""日语文档解析 Pipeline：内置 minicpmvocr SDK + PDF 校验/裁剪 + 按页流式解析。"""
from __future__ import annotations

import asyncio
import copy
import io
import logging
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, AsyncIterator

from config import DEFAULT_JA_DIRECT_PROMPT, Settings
from pipelines.base import call_vllm_stream, call_vllm_sync
from schemas import APIError, OCRRequest, OCRResult, StreamEvent, Usage, parse_page_range

logger = logging.getLogger(__name__)

_BUILTIN_SDK_PARENT = Path(__file__).resolve().parent
_BUILTIN_SDK_CONFIG = _BUILTIN_SDK_PARENT / "minicpmvocr" / "configs" / "minicpmvocr.yaml"

_MOCK_JA_PAGE_1 = (
    "# 碧洋総合自動車保険　普通保険約款\n\n"
    "2026年10月1日以降始期契約用\n\n"
    "第1条（用語の定義）\n\n"
    "<table><tr><td>用語</td><td>意義</td></tr>"
    "<tr><td>保険契約者</td><td>この保険契約を締結し、保険料を払い込む義務を負う団体をいいます。</td></tr></table>"
)


def inspect_and_slice_pdf(
    pdf_bytes: bytes, max_pages: int, page_range: str | None
) -> tuple[bytes, list[int]]:
    """校验 PDF 合法性与总页数（超限抛 413），如指定 page_range 则裁剪为子 PDF。"""
    from pypdf import PdfReader, PdfWriter

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        raise APIError(400, "invalid_request", f"PDF 解析失败: {exc}") from exc

    total_pages = len(reader.pages)
    if total_pages < 1:
        raise APIError(400, "invalid_request", "PDF 不包含任何页面")
    if total_pages > max_pages:
        raise APIError(
            413,
            "payload_too_large",
            f"PDF 页数 ({total_pages}) 超过上限 ({max_pages})",
            error_type="request_too_large",
        )

    if not page_range:
        return pdf_bytes, list(range(1, total_pages + 1))

    selected = parse_page_range(page_range, total_pages=total_pages)
    writer = PdfWriter()
    for p in selected:
        writer.add_page(reader.pages[p - 1])
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue(), selected


class JaDocPipeline:
    def __init__(self, settings: Settings, executor: ThreadPoolExecutor | None = None) -> None:
        self.settings = settings
        self._executor = executor
        self._sdk = None
        self._sdk_lock = threading.Lock()
        self._shared_resources: dict[str, Any] | None = None

    def _ensure_sdk(self):
        with self._sdk_lock:
            if self._sdk is not None:
                return self._sdk
            # 优先使用环境变量指定的 SDK 目录，否则使用仓库内置的 pipelines/ja_doc/minicpmvocr
            sdk_parent = (
                Path(self.settings.jp_ocr_sdk_dir)
                if self.settings.jp_ocr_sdk_dir
                else _BUILTIN_SDK_PARENT
            )
            if sdk_parent.is_dir() and str(sdk_parent) not in sys.path:
                sys.path.insert(0, str(sdk_parent))
            try:
                import minicpmvocr  # type: ignore[import-not-found]
            except ImportError as exc:
                raise APIError(
                    500,
                    "internal_error",
                    f"无法导入 minicpmvocr SDK（目录={sdk_parent}）: {exc}",
                    "server_error",
                ) from exc
            self._sdk = minicpmvocr
            return self._sdk

    def _target_url(self, speed_tier: str) -> str:
        if speed_tier == "fast" and self.settings.ja_doc_vllm_fast_url:
            return self.settings.ja_doc_vllm_fast_url
        return self.settings.ja_doc_vllm_url

    def _build_sdk_cfg(self, input_path: Path, run_dir: Path, speed_tier: str) -> dict[str, Any]:
        sdk = self._ensure_sdk()
        cfg_path = (
            Path(self.settings.jp_ocr_sdk_config)
            if self.settings.jp_ocr_sdk_config
            else _BUILTIN_SDK_CONFIG
        )
        cfg = copy.deepcopy(
            sdk.load_config(str(cfg_path)) if cfg_path.is_file() else sdk.DEFAULT_CONFIG
        )
        cfg.setdefault("input", {})["path"] = str(input_path)
        cfg.setdefault("output", {})["dir"] = str(run_dir)
        cfg.setdefault("_meta", {})["run_dir"] = str(run_dir)
        cfg["_meta"]["runtime_intermediate_dir"] = str(run_dir / "intermediate")
        cfg.setdefault("backend", {}).update(
            {
                "base_url": self._target_url(speed_tier),
                "model": self.settings.ja_doc_served_model,
            }
        )
        return cfg

    def _get_or_load_resources(self, cfg: dict[str, Any]) -> dict[str, Any]:
        sdk = self._ensure_sdk()
        with self._sdk_lock:
            if self._shared_resources is None:
                self._shared_resources = sdk.load_models(cfg)
            return self._shared_resources

    async def run_sync(self, req: OCRRequest) -> OCRResult:
        if self.settings.mock_mode:
            return OCRResult(
                content=_MOCK_JA_PAGE_1,
                finish_reason="stop",
                usage=Usage(prompt_tokens=9820, completion_tokens=1430),
            )

        if req.skip_preprocess:
            return await call_vllm_sync(
                base_url=self._target_url(req.speed_tier),
                served_model=self.settings.ja_doc_served_model,
                image_bytes=req.file_bytes,
                mime_type=req.mime_type,
                prompt=DEFAULT_JA_DIRECT_PROMPT,
                max_tokens=4096,
                timeout=self.settings.vllm_timeout_seconds,
            )

        chunks: list[str] = []
        usage = Usage()
        async for ev in self.run_stream(req):
            if ev.delta:
                chunks.append(ev.delta)
            if ev.done and ev.usage:
                usage = ev.usage
        return OCRResult(content="".join(chunks), finish_reason="stop", usage=usage)

    async def run_stream(self, req: OCRRequest) -> AsyncIterator[StreamEvent]:
        selected_pages: list[int] = [1]
        file_bytes = req.file_bytes

        if req.is_pdf:
            file_bytes, selected_pages = await asyncio.to_thread(
                inspect_and_slice_pdf, req.file_bytes, self.settings.max_pdf_pages, req.page_range
            )

        if self.settings.mock_mode:
            prompt_total, completion_total = 0, 0
            for idx, page_no in enumerate(selected_pages):
                text = (
                    _MOCK_JA_PAGE_1
                    if idx == 0
                    else f"\n\n<!-- page {page_no} -->\n\n第{page_no}頁の解析結果（Mock）"
                )
                prompt_total += 2000
                completion_total += 350
                yield StreamEvent(delta=text)
            yield StreamEvent(
                done=True,
                finish_reason="stop",
                usage=Usage(prompt_tokens=prompt_total, completion_tokens=completion_total),
            )
            return

        if req.skip_preprocess and not req.is_pdf:
            async for ev in call_vllm_stream(
                base_url=self._target_url(req.speed_tier),
                served_model=self.settings.ja_doc_served_model,
                image_bytes=file_bytes,
                mime_type=req.mime_type,
                prompt=DEFAULT_JA_DIRECT_PROMPT,
                max_tokens=4096,
                timeout=self.settings.vllm_timeout_seconds,
            ):
                yield ev
            return

        sdk = self._ensure_sdk()
        ext = ".pdf" if req.is_pdf else {
            "image/jpeg": ".jpg",
            "image/png": ".png",
            "image/webp": ".webp",
        }.get(req.mime_type, ".png")

        queue: asyncio.Queue[StreamEvent | Exception | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _worker() -> None:
            try:
                with tempfile.TemporaryDirectory(prefix="diligram_ja_") as tmp:
                    tmp_dir = Path(tmp)
                    input_path = tmp_dir / f"input{ext}"
                    input_path.write_bytes(file_bytes)
                    run_dir = tmp_dir / "run"
                    cfg = self._build_sdk_cfg(input_path, run_dir, req.speed_tier)
                    resources = self._get_or_load_resources(cfg)

                    prompt_tokens = 0
                    completion_tokens = 0
                    first_page = True
                    for event in sdk.stream_pages(
                        cfg, ordered=True, resources=resources, detail="page"
                    ):
                        if event.get("status") == "failed":
                            raise RuntimeError(event.get("error") or "页面解析失败")
                        md = event.get("markdown") or ""
                        usage_ev = event.get("usage") or {}
                        prompt_tokens += int(usage_ev.get("prompt_tokens", 0))
                        completion_tokens += int(usage_ev.get("completion_tokens", 0))
                        if md:
                            piece = md if first_page else f"\n\n{md}"
                            first_page = False
                            loop.call_soon_threadsafe(queue.put_nowait, StreamEvent(delta=piece))

                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        StreamEvent(
                            done=True,
                            finish_reason="stop",
                            usage=Usage(
                                prompt_tokens=prompt_tokens,
                                completion_tokens=completion_tokens,
                            ),
                        ),
                    )
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        if self._executor is not None:
            loop.run_in_executor(self._executor, _worker)
        else:
            threading.Thread(target=_worker, daemon=True).start()

        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
