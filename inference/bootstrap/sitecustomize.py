"""vLLM 启动前钩子：当 VLLM_GDN_STATIC_CAPTURE=1 时自动启用 GDN 静态图捕获补丁。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

if os.environ.get("VLLM_GDN_STATIC_CAPTURE") == "1":
    _repo_root = Path(__file__).resolve().parents[2]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))
    try:
        from inference.vllm_patches.gdn_static_capture import overlay

        overlay.install()
    except Exception as exc:
        sys.stderr.write(f"[diligram-bootstrap] failed to install gdn_static_capture: {exc}\n")
