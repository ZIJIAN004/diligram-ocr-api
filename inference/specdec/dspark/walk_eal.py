#!/usr/bin/env python3
"""Offline eal (anchor average) vs the acceptance length a greedy decode walk would see, same draft, same data.

speculators' eal averages the accepted length over anchor blocks placed at every answer position (up to
--max-anchors per sample). vLLM instead reports tokens / draft steps along ONE path: the first draft is anchored
at the first answer token, and each step moves the anchor by (accepted + 1). Positions inside an easy run are
visited once online but each is an anchor offline, so long correct runs are over-counted by the anchor average.

This runs the trainer's own validation forward (train_dspark.Pipeline, --no-compile) and captures, per sample,
the anchors (select_anchors) and the per-slot correctness (compute_accepted_length_counts). From that it reports:
  anchor_eal   = mean over anchors of (leading correct slots + 1)   -- the training metric
  walk_eal     = sum(tokens) / sum(steps) of the decode walk         -- what vLLM's counters measure
  ceiling      = the walk for a perfect draft (only the answer length limits it)
overall, by prompt kind (text / table) and by answer-length bucket. Samples whose anchors were subsampled
(answer longer than --max-anchors) are left out of the walk.

Usage (same data args as run_dspark.sh eval for TASK=yakkan):
  python specdec/dspark/walk_eal.py --model <merged> --init-draft <draft best> --train-jsonl <..> \
    --image-root <region_sft> --val-jsonl <region_sft/validation.jsonl> --task yakkan --max-slice-nums 0 \
    --tail-pad --max-anchors 512 --no-compile --output-dir <dir> [--eval-limit N]
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_dspark  # noqa: E402
from idspace_minicpm_dataset import collate_single  # noqa: E402

CAPTURE: dict = {}


def patch_speculators():
    """Wrap select_anchors / compute_accepted_length_counts wherever speculators bound them."""
    patched = []
    for name, module in list(sys.modules.items()):
        if not name.startswith("speculators") or module is None:
            continue
        fn = getattr(module, "select_anchors", None)
        if callable(fn) and not getattr(fn, "_walk", False):
            def anchors(*a, _f=fn, **k):
                out = _f(*a, **k)
                CAPTURE["anchors"], CAPTURE["anchor_valid"] = out[0].detach(), out[1].detach()
                return out
            anchors._walk = True
            setattr(module, "select_anchors", anchors)
            patched.append(f"{name}.select_anchors")
        fn = getattr(module, "compute_accepted_length_counts", None)
        if callable(fn) and not getattr(fn, "_walk", False):
            def counts(correct, valid, _f=fn):
                CAPTURE["correct"], CAPTURE["valid"] = correct.detach(), valid.detach()
                return _f(correct, valid)
            counts._walk = True
            setattr(module, "compute_accepted_length_counts", counts)
            patched.append(f"{name}.compute_accepted_length_counts")
    return patched


def bucket(n):
    for edge in (8, 16, 32, 64, 128, 256, 512):
        if n <= edge:
            return f"<={edge}"
    return ">512"


def main(argv=None):
    args = train_dspark.parse_args(argv)
    # Dynamo stays on: speculators compiles flex attention with fullgraph=True internally. The capture hooks
    # wrap module-level functions the eager draft forward calls (pass --no-compile so no wrapper is compiled).
    device = torch.device("cuda:0")
    cap_gb = float(os.environ.get("WALK_MEM_CAP_GB", "0"))  # host rule: GPU0 jobs must stay under 15 GB
    if cap_gb:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb * 2**30 / total), device)
    train_dspark.set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pipe = train_dspark.Pipeline(args, device)
    _, val_set = train_dspark.build_datasets(args, pipe.processor)
    rows = [json.loads(line) for line in args.val_jsonl.read_text(encoding="utf-8").split("\n") if line.strip()]
    loader = DataLoader(val_set, batch_size=1, shuffle=False, collate_fn=collate_single, num_workers=2)
    import speculators.models.dspark.core  # noqa: F401  make sure the modules exist before patching
    import speculators.models.dspark.metrics  # noqa: F401
    patched = patch_speculators()
    print("patched:", patched, flush=True)
    if not any("select_anchors" in p for p in patched) or not any("accepted_length" in p for p in patched):
        raise RuntimeError("capture hooks not installed")
    block = pipe.model.block_size
    agg = defaultdict(lambda: defaultdict(float))
    pipe.model.eval()
    with torch.no_grad(), torch.random.fork_rng(devices=[device]):
        torch.manual_seed(args.seed)
        for index, raw in enumerate(loader):
            if args.eval_limit and index >= args.eval_limit:
                break
            CAPTURE.clear()
            pipe.sample(raw)
            anchors = CAPTURE["anchors"].cpu()
            anchor_valid = CAPTURE["anchor_valid"].cpu()
            correct, valid = CAPTURE["correct"].cpu().bool(), CAPTURE["valid"].cpu().bool()
            if correct.shape[0] != anchors.shape[0]:
                raise RuntimeError(f"blocks {correct.shape} vs anchors {anchors.shape}")
            runs = torch.logical_and(correct, valid).float().cumprod(-1).sum(-1).long()
            blocks = valid.any(-1)
            if bool((blocks & ~anchor_valid).any()):  # an anchor whose slots all fall in the pad is fine; the reverse is not
                raise RuntimeError("a block has valid slots but its anchor is not valid: block/anchor order mismatch")
            length = {int(a): int(r) for a, r, ok in zip(anchors, runs, blocks) if ok}
            answer = int(raw["loss_mask"].sum())
            truncated = answer > args.max_anchors
            prompt = rows[index]["messages"][0]["content"]
            kind = "table" if "Table" in prompt else "text"
            keys = ("all", f"kind={kind}", f"len={bucket(answer)}")
            for key in keys:
                a = agg[key]
                a["samples"] += 1
                a["anchor_sum"] += sum(v + 1 for v in length.values())
                a["anchor_n"] += len(length)
                a["answer_tokens"] += answer
            if truncated or not length:
                for key in keys:
                    agg[key]["walk_skipped"] += 1
                continue
            p, tokens, steps = min(length), 0, 0
            while p in length:
                steps += 1
                tokens += length[p] + 1
                p += length[p] + 1
            perfect = math.ceil(len(length) / block)
            for key in keys:
                a = agg[key]
                a["walk_tokens"] += tokens
                a["walk_steps"] += steps
                a["ceiling_tokens"] += len(length)
                a["ceiling_steps"] += perfect
            if index % 500 == 0:
                print(f"{index}/{len(rows)} anchor_eal={agg['all']['anchor_sum'] / agg['all']['anchor_n']:.3f} "
                      f"walk_eal={agg['all']['walk_tokens'] / max(1, agg['all']['walk_steps']):.3f}", flush=True)
    report = {}
    for key, a in sorted(agg.items()):
        report[key] = {"samples": int(a["samples"]), "walk_skipped": int(a["walk_skipped"]),
                       "mean_answer_tokens": a["answer_tokens"] / a["samples"],
                       "anchor_eal": a["anchor_sum"] / a["anchor_n"] if a["anchor_n"] else None,
                       "walk_eal": a["walk_tokens"] / a["walk_steps"] if a["walk_steps"] else None,
                       "perfect_draft_ceiling": a["ceiling_tokens"] / a["ceiling_steps"] if a["ceiling_steps"] else None,
                       "walk_steps": int(a["walk_steps"]), "anchors": int(a["anchor_n"])}
    out = args.output_dir / "walk_eal.json"
    out.write_text(json.dumps({"init_draft": str(args.init_draft), "block_size": block, **report}, indent=2) + "\n",
                   encoding="utf-8")
    for key, r in report.items():
        print(key, json.dumps(r), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
