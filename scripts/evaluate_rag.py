#!/usr/bin/env python
"""Run the evaluation suite on a manually validated dataset.

  python scripts/evaluate_rag.py --dataset data/eval/agri_eval_v1.jsonl
  python scripts/evaluate_rag.py --dataset data/eval/agri_eval_v1.jsonl --retrieval-only

Writes eval_reports/<timestamp>.json. No numbers are reported unless computed from your data.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from _common import make_container

from app.evaluation.dataset import load_dataset
from app.evaluation.runner import EvaluationRunner
from app.generation.prompts.templates import PROMPT_VERSION


async def main(args: argparse.Namespace) -> int:
    items = load_dataset(Path(args.dataset), allow_unvalidated=args.allow_unvalidated)
    if not items:
        print("dataset is empty")
        return 1
    c = make_container()
    await c.startup(recover_index=True)
    try:
        runner = EvaluationRunner(c, ks=args.k, generate=not args.retrieval_only)
        report = await runner.run(items)
        bundle = c.index_manager.bundle
        report["meta"] = {
            "dataset": args.dataset,
            "created_at": datetime.now(UTC).isoformat(),
            "prompt_version": PROMPT_VERSION,
            "index_version": bundle.version if bundle else None,
            "embedding_model": c.settings.embedding.model_name,
            "reranker": c.settings.reranker.provider,
            "retrieval": c.settings.retrieval.model_dump(),
            "unvalidated_items_allowed": args.allow_unvalidated,
        }
        out = Path(args.out_dir) / f"eval_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps(report["aggregate"], indent=2, default=str))
        print(f"\nfull report: {out}")
        return 0
    finally:
        await c.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--allow-unvalidated", action="store_true", help="smoke tests only; do not report results")
    p.add_argument("--out-dir", default="eval_reports")
    raise SystemExit(asyncio.run(main(p.parse_args())))
