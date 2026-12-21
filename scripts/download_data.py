#!/usr/bin/env python
"""Download and verify the King County house-sales CSV.

Usage:
    python scripts/download_data.py [--config config/pipeline.yaml] [--force]

Source URL, pinned commit and SHA-256 live in ``config/pipeline.yaml``;
provenance and licence are documented in ``docs/DATA.md``.
"""

from __future__ import annotations

import argparse
import json

from housing_pipeline.config import load_config
from housing_pipeline.download import download_source
from housing_pipeline.logging_utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None, help="path to pipeline.yaml")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    configure_logging()
    info = download_source(load_config(args.config), force=args.force)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
