#!/usr/bin/env python
"""Ingest documents for one source, then embed and update the index.

Examples:
  python scripts/ingest_documents.py --source icar --path raw/icar
  python scripts/ingest_documents.py --source kvk --path raw/kvk/ludhiana --states punjab --seasons rabi
  python scripts/ingest_documents.py --source cibrc --url https://<allow-listed-domain>/file.pdf

Paths are relative to PATHS__DATA_DIR. Re-running is safe: unchanged files are skipped.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from _common import make_container


async def main(args: argparse.Namespace) -> int:
    c = make_container()
    await c.startup(recover_index=True)
    try:
        hints = {k: v for k, v in {
            "states": args.states, "seasons": args.seasons, "crops": args.crops,
            "publisher": args.publisher, "publication_date": args.publication_date,
            "document_type": args.document_type,
        }.items() if v}
        connector = "url_list" if args.url else "local"
        params = {"paths": args.path or [], "urls": args.url or [], "hints": hints}
        job_id = await c.ingestion_service.create_job(
            source_code=args.source, connector=connector, params=params, requested_by=None
        )
        result = await c.ingestion_service.run_job(job_id)
        print(json.dumps({"job_id": str(job_id), **result}, indent=2, default=str))
        return 0 if result["status"] in ("succeeded", "partially_failed") else 1
    finally:
        await c.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="source code: icar | kvk | cibrc | <custom>")
    p.add_argument("--path", action="append", help="file or directory relative to the data dir (repeatable)")
    p.add_argument("--url", action="append", help="allow-listed URL (repeatable)")
    p.add_argument("--states", nargs="*", default=[])
    p.add_argument("--seasons", nargs="*", default=[], choices=["kharif", "rabi", "zaid"])
    p.add_argument("--crops", nargs="*", default=[])
    p.add_argument("--publisher")
    p.add_argument("--publication-date", help="YYYY or YYYY-MM or YYYY-MM-DD")
    p.add_argument("--document-type")
    a = p.parse_args()
    if not a.path and not a.url:
        p.error("provide --path or --url")
    raise SystemExit(asyncio.run(main(a)))
