"""Manage API keys: ``python -m src.gateway.keys create alice``."""

from __future__ import annotations

import argparse
import os
import sqlite3

from src.config import DEFAULT_CONFIG, load_config, resolve
from src.gateway.store import Store


def main() -> None:
    """Create or revoke a key."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "revoke"])
    parser.add_argument("name")
    args = parser.parse_args()
    config = load_config(os.environ.get("AIGUILLEUR_CONFIG", DEFAULT_CONFIG))
    store = Store(resolve(config["gateway"]["database"]))
    if args.action == "revoke":
        print("Key revoked." if store.revoke_key(args.name) else "No such key.")
        return
    try:
        print(f"Key for {args.name} (shown only once): {store.create_key(args.name)}")
    except sqlite3.IntegrityError:
        parser.error(f"a key named '{args.name}' already exists")


if __name__ == "__main__":
    main()
