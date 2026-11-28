#!/usr/bin/env python
"""Create an API key. The plaintext key is printed ONCE; only its HMAC is stored.

  python scripts/create_api_key.py --name "mobile-app" --roles reader
  python scripts/create_api_key.py --name "ops" --roles admin
"""

from __future__ import annotations

import argparse
import asyncio

from _common import make_container

from app.domain.enums import Role


async def main(args: argparse.Namespace) -> int:
    c = make_container()
    try:
        key, key_id = await c.authenticator.create_key(args.name, [Role(r) for r in args.roles])
        print(f"API key id {key_id} created for '{args.name}' with roles {args.roles}.")
        print("Store this key now; it cannot be shown again:\n")
        print(key)
        return 0
    finally:
        await c.db.dispose()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--roles", nargs="+", required=True, choices=[r.value for r in Role])
    raise SystemExit(asyncio.run(main(p.parse_args())))
