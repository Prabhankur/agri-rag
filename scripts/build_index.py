#!/usr/bin/env python
"""Embed pending chunks and build a new index version.

  python scripts/build_index.py              # incremental (falls back to full when needed)
  python scripts/build_index.py --full       # full rebuild from Postgres vectors
  python scripts/build_index.py --reembed    # model changed: re-embed every active chunk, then full
  python scripts/build_index.py --verify     # verify the active version's checksums only
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from _common import make_container
from sqlalchemy import update

from app.database.models import Chunk
from app.database.repositories import IndexVersionRepository


async def main(args: argparse.Namespace) -> int:
    c = make_container()
    await c.startup(recover_index=not args.reembed)
    try:
        if args.verify:
            async with c.db.session() as s:
                active = await IndexVersionRepository(s).get_active()
            if active is None:
                print("no active index version")
                return 1
            c.index_manager._load_dir(Path(active.path), active.manifest_sha256)
            print(f"index v{active.version} OK ({active.vector_count} vectors)")
            return 0
        if args.reembed:
            async with c.db.session() as s:
                await s.execute(
                    update(Chunk).where(Chunk.is_active, Chunk.kind == "child").values(embedding_status="pending")
                )
        stats = await c.embedding_service.embed_pending()
        result = await c.index_manager.build(full=args.full or args.reembed, reason="cli")
        print(json.dumps({"embedding": stats, "index": asdict(result)}, indent=2))
        return 0
    finally:
        await c.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full", action="store_true")
    p.add_argument("--reembed", action="store_true")
    p.add_argument("--verify", action="store_true")
    raise SystemExit(asyncio.run(main(p.parse_args())))
