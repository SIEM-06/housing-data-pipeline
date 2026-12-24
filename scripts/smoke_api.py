#!/usr/bin/env python
"""Start the API on a free port, call every endpoint once, print what came back, stop it.

    python scripts/smoke_api.py

Needs a trained model (``housing-pipeline run --stage all``). Uses a random API
key for the lifetime of the process, so nothing secret is stored or printed. On
success the real request/response pair is saved to ``reports/api_example.json``.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAT = json.loads((ROOT / "config" / "example_flat.json").read_text(encoding="utf-8"))


def call(url: str, *, body: dict | None = None, key: str | None = None) -> tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["X-API-Key"] = key
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def main() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(16)
    env = os.environ | {"HOUSING_API_KEY": key, "HOUSING_LOG_FORMAT": "json"}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port),
         "--log-level", "warning"],
        cwd=ROOT, env=env,
    )  # fmt: skip
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                call(f"{base}/health")
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.5)
        checks = [
            ("GET /health", call(f"{base}/health"), 200),
            ("POST /predict (valid key)", call(f"{base}/predict", body=FLAT, key=key), 200),
            ("POST /predict (no key)", call(f"{base}/predict", body=FLAT), 401),
            ("POST /predict (wrong key)", call(f"{base}/predict", body=FLAT, key="nope"), 401),
            (
                "POST /predict (114 rooms)",
                call(f"{base}/predict", body=FLAT | {"rooms": 114}, key=key),
                422,
            ),
            ("GET /neighbourhoods", call(f"{base}/neighbourhoods"), 200),
            ("GET /", call(f"{base}/"), 200),
        ]
        failed = 0
        for name, (status, text), expected in checks:
            shown = text if len(text) < 400 else f"<{len(text)} bytes>"
            mark = "ok  " if status == expected else "FAIL"
            failed += status != expected
            print(f"[{mark}] {name} -> {status}\n       {shown}")
        if not failed:
            report = {
                "generated_by": "python scripts/smoke_api.py",
                "request": FLAT,
                "response": json.loads(checks[1][1][1]),
                "status_codes": {name: status for name, (status, _), _ in checks},
            }
            out = ROOT / "reports" / "api_example.json"
            out.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(f"wrote {out.relative_to(ROOT)}")
        return 1 if failed else 0
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
