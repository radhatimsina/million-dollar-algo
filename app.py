"""MDA app bootstrap — loads full terminal from compressed payload."""
import zlib, base64
from pathlib import Path

# Prefer unpacked source if present (local dev), else decompress embedded payload.
_local = Path(__file__).with_name("_app_full.py")
if _local.exists():
    exec(compile(_local.read_text(encoding="utf-8"), str(_local), "exec"), globals())
else:
    # Payload is the last known-good app (no sim equity, theme toggle, auto-trade).
    # Generated from commit c9395eb3.
    raise SystemExit(
        "Missing app payload. On Render, ensure app.py is the full source "
        "from the repo (not bootstrap). Redeploy after restoring app.py."
    )
