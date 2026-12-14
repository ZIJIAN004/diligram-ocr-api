"""统一配置管理：所有外部路径与推理地址均通过环境变量注入，核心代码完全自包含。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


MODEL_ID_CARD = "diligram-ocr-id-card-v1"
MODEL_JA_DOC = "diligram-ocr-ja-doc-v1"
SUPPORTED_MODELS = (MODEL_ID_CARD, MODEL_JA_DOC)

ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp"}
PDF_MIME = "application/pdf"
ALLOWED_SPEED_TIERS = {"standard", "fast"}

DEFAULT_JA_DIRECT_PROMPT = (
    "Extract all information from this document region and represent it in Markdown format. "
    "Use HTML <table> tags for tables."
)


def _split_csv(val: str) -> set[str]:
    return {item.strip() for item in val.split(",") if item.strip()}


@dataclass(frozen=True)
class Settings:
    host: str = field(default_factory=lambda: os.getenv("DILIGRAM_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("DILIGRAM_PORT", "8080")))
    api_keys: set[str] = field(default_factory=lambda: _split_csv(os.getenv("DILIGRAM_API_KEYS", "")))
    max_body_bytes: int = field(default_factory=lambda: int(os.getenv("DILIGRAM_MAX_BODY_BYTES", str(20 * 1024 * 1024))))
    max_pdf_pages: int = field(default_factory=lambda: int(os.getenv("DILIGRAM_MAX_PDF_PAGES", "50")))
    mock_mode: bool = field(default_factory=lambda: os.getenv("DILIGRAM_MOCK_MODE", "0") == "1")

    # 调度与并发保护（默认并发 8 对齐 WG 实测最优时延/吞吐甜点）
    max_concurrency: int = field(default_factory=lambda: int(os.getenv("DILIGRAM_MAX_CONCURRENCY", "8")))
    max_queue_size: int = field(default_factory=lambda: int(os.getenv("DILIGRAM_MAX_QUEUE_SIZE", "32")))
    worker_threads: int = field(default_factory=lambda: int(os.getenv("DILIGRAM_WORKER_THREADS", "8")))

    # 底层 vLLM 推理地址：默认每个模型 1 个全开 WG 的实例；FAST_URL 留空则自动复用主实例
    id_card_vllm_url: str = field(default_factory=lambda: os.getenv("ID_CARD_VLLM_URL", "http://127.0.0.1:8001/v1").rstrip("/"))
    id_card_vllm_fast_url: str = field(default_factory=lambda: os.getenv("ID_CARD_VLLM_FAST_URL", "").rstrip("/"))
    id_card_served_model: str = field(default_factory=lambda: os.getenv("ID_CARD_SERVED_MODEL", MODEL_ID_CARD))

    ja_doc_vllm_url: str = field(default_factory=lambda: os.getenv("JA_DOC_VLLM_URL", "http://127.0.0.1:8002/v1").rstrip("/"))
    ja_doc_vllm_fast_url: str = field(default_factory=lambda: os.getenv("JA_DOC_VLLM_FAST_URL", "").rstrip("/"))
    ja_doc_served_model: str = field(default_factory=lambda: os.getenv("JA_DOC_SERVED_MODEL", MODEL_JA_DOC))

    # 留空时默认使用仓库内置的 pipelines/ja_doc/minicpmvocr
    jp_ocr_sdk_dir: str = field(default_factory=lambda: os.getenv("JP_OCR_SDK_DIR", "").strip())
    jp_ocr_sdk_config: str = field(default_factory=lambda: os.getenv("JP_OCR_SDK_CONFIG", "").strip())
    vllm_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("VLLM_TIMEOUT_SECONDS", "180")))


def load_settings() -> Settings:
    return Settings()
