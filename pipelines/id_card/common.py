"""Shared ID-card schema, image policy, and reproducible I/O for this chain."""
from __future__ import annotations

import json
import math
from pathlib import Path

FIELDS = (
    "card_access_number", "date_of_birth", "date_of_expiry", "date_of_issue",
    "document_number", "document_type", "gender", "given_name",
    "issuing_authority", "issuing_country", "nationality",
    "personal_identification_number", "place_of_birth", "printed_initials",
    "second_surname", "surname",
)
COUNTRIES = ("ALB", "ESP", "EST", "FIN", "SVK")
PROMPT = (
    'Extract the identity-card information visible in this image. Return ONLY one JSON object. '
    'Include EVERY key in this exact schema, even when its value is null:\n'
    + json.dumps({key:None for key in FIELDS},separators=(',', ':')) + '\n'
    'Use null when a field is absent or unreadable. Preserve visible spelling, accents, '
    'punctuation and identifier characters. Normalize unambiguous dates to YYYY-MM-DD. '
    'given_name is the first name; surname is the family name. document_number is the '
    'card number, and personal_identification_number is the personal number. '
    'document_type is identity_card. issuing_country uses the ISO three-letter country code. '
    'Do not infer missing information, omit keys, or add commentary.'
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def schema_valid(value) -> bool:
    return (isinstance(value, dict) and set(value) == set(FIELDS)
            and all(v is None or isinstance(v, str) for v in value.values()))


def require_whole_card_dataset(root: Path) -> dict:
    """Require a completed, label-preserving whole-card cache at every entry."""
    summary=json.loads((root/'completed.json').read_text(encoding='utf8'))
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf8'))
    if protocol['pipeline']!='whole_card_v2' or protocol['models']!=['PP-LCNet_x1_0_doc_ori']:
        raise RuntimeError('Dataset does not use the default whole-card pipeline')
    if protocol['route']!={key:'whole_card_foreground_fused_warp_batched_LCNet' for key in ('template','scan')}:
        raise RuntimeError('Unexpected template/scan routing')
    if protocol['annotations_modified'] or not summary['labels_unchanged'] or not summary['completed']:
        raise RuntimeError('Incomplete cache or altered labels')
    if summary['group_overlap'] or summary['processed_mobile'] or summary['samples']!=summary['train']+summary['validation']:
        raise RuntimeError('Invalid inventory or document-group split')
    for name in ('all.jsonl','records.jsonl','train.jsonl','validation.jsonl'):
        if not (root/name).is_file():raise RuntimeError('Missing whole-card artifact: '+name)
    rows=read_jsonl(root/'all.jsonl')
    if len(rows)!=summary['samples'] or len({r['index'] for r in rows})!=len(rows):
        raise RuntimeError('Whole-card manifest inventory mismatch')
    if any(r['modality'] not in ('template','scan') or not schema_valid(r['target']) for r in rows):
        raise RuntimeError('Invalid modality or target schema')
    if summary['operations']!={'whole_card_template':sum(r['modality']=='template' for r in rows),
                               'whole_card_scan':sum(r['modality']=='scan' for r in rows)}:
        raise RuntimeError('Incomplete modality routing')
    return summary


def open_image(path: Path, max_pixels: int):
    from PIL import Image
    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.width * image.height > max_pixels:
        ratio = math.sqrt(max_pixels / (image.width * image.height))
        image = image.resize((max(1, int(image.width * ratio)), max(1, int(image.height * ratio))), Image.Resampling.LANCZOS)
    return image


def require_native_kernels() -> dict:
    """Reject an installed package whose CUDA extension cannot actually execute."""
    import torch
    import causal_conv1d
    import causal_conv1d_cuda  # noqa: F401
    import fla
    from causal_conv1d import causal_conv1d_fn
    x = torch.randn(1, 16, 16, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    weight = torch.randn(16, 4, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    result = causal_conv1d_fn(x, weight, activation="silu")
    result.float().square().mean().backward()
    torch.cuda.synchronize()
    if not torch.isfinite(result).all() or x.grad is None or not torch.isfinite(x.grad).all():
        raise RuntimeError("Native causal-conv1d forward/backward check failed")
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "causal_conv1d": getattr(causal_conv1d, "__version__", "unknown"),
            "fla": getattr(fla, "__version__", "unknown"), "native_causal_conv1d_verified": True}
