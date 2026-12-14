"""身份证识别 Pipeline：内置几何校正（whole_card）+ 底层 vLLM 推理（standard / fast）。"""
from __future__ import annotations

import asyncio
import io
import json
import logging
from typing import AsyncIterator

from config import Settings
from pipelines.base import call_vllm_stream, call_vllm_sync
from pipelines.id_card.common import PROMPT as DEFAULT_ID_CARD_PROMPT
from schemas import OCRRequest, OCRResult, StreamEvent, Usage

logger = logging.getLogger(__name__)

_MOCK_ID_CARD_JSON = json.dumps(
    {
        "card_access_number": None,
        "date_of_birth": "1998-06-05",
        "date_of_expiry": "2034-02-05",
        "date_of_issue": "2024-02-06",
        "document_number": "IX8260819",
        "document_type": "identity_card",
        "gender": "M",
        "given_name": "Ardit",
        "issuing_authority": None,
        "issuing_country": "ALB",
        "nationality": None,
        "personal_identification_number": "J64943229C",
        "place_of_birth": None,
        "printed_initials": None,
        "second_surname": None,
        "surname": "Qerimi",
    },
    ensure_ascii=False,
    separators=(",", ":"),
)


class IdCardPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _rectify_if_needed(self, image_bytes: bytes, mime_type: str, skip_preprocess: bool) -> tuple[bytes, str]:
        if skip_preprocess:
            return image_bytes, mime_type
        try:
            from PIL import Image
            from pipelines.id_card import whole_card

            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            rectified = whole_card.process_card(img)
            if isinstance(rectified, tuple):
                rectified = rectified[0]
            if rectified is not None:
                buf = io.BytesIO()
                rectified.save(buf, format="JPEG", quality=95)
                return buf.getvalue(), "image/jpeg"
        except Exception as exc:
            logger.warning("身份证几何校正失败，回退原图推理: %s", exc)
        return image_bytes, mime_type

    def _target_url(self, speed_tier: str) -> str:
        if speed_tier == "fast" and self.settings.id_card_vllm_fast_url:
            return self.settings.id_card_vllm_fast_url
        return self.settings.id_card_vllm_url

    async def run_sync(self, req: OCRRequest) -> OCRResult:
        if self.settings.mock_mode:
            return OCRResult(
                content=_MOCK_ID_CARD_JSON,
                finish_reason="stop",
                usage=Usage(prompt_tokens=412, completion_tokens=138),
            )
        img_bytes, mime = await asyncio.to_thread(
            self._rectify_if_needed, req.file_bytes, req.mime_type, req.skip_preprocess
        )
        prompt = req.custom_prompt or DEFAULT_ID_CARD_PROMPT
        return await call_vllm_sync(
            base_url=self._target_url(req.speed_tier),
            served_model=self.settings.id_card_served_model,
            image_bytes=img_bytes,
            mime_type=mime,
            prompt=prompt,
            max_tokens=req.max_tokens,
            timeout=self.settings.vllm_timeout_seconds,
        )

    async def run_stream(self, req: OCRRequest) -> AsyncIterator[StreamEvent]:
        if self.settings.mock_mode:
            step = 48
            for i in range(0, len(_MOCK_ID_CARD_JSON), step):
                yield StreamEvent(delta=_MOCK_ID_CARD_JSON[i : i + step])
            yield StreamEvent(
                done=True,
                finish_reason="stop",
                usage=Usage(prompt_tokens=412, completion_tokens=138),
            )
            return

        img_bytes, mime = await asyncio.to_thread(
            self._rectify_if_needed, req.file_bytes, req.mime_type, req.skip_preprocess
        )
        prompt = req.custom_prompt or DEFAULT_ID_CARD_PROMPT
        async for ev in call_vllm_stream(
            base_url=self._target_url(req.speed_tier),
            served_model=self.settings.id_card_served_model,
            image_bytes=img_bytes,
            mime_type=mime,
            prompt=prompt,
            max_tokens=req.max_tokens,
            timeout=self.settings.vllm_timeout_seconds,
        ):
            yield ev
