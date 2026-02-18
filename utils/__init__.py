"""
Image utilities – PIL resize, normalise, encode.
"""

from __future__ import annotations

import base64
import io

from PIL import Image


def pil_to_base64(img: Image.Image, fmt: str = "PNG", quality: int = 95) -> str:
    """Encode a PIL Image → Base64 string."""
    buf = io.BytesIO()
    save_kwargs = {"format": fmt}
    if fmt.upper() == "JPEG":
        save_kwargs["quality"] = quality
    img.save(buf, **save_kwargs)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def base64_to_pil(b64: str) -> Image.Image:
    """Decode a Base64 string → PIL Image."""
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data))


def resize_keep_aspect(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    """Resize while keeping aspect ratio (fits inside max_w × max_h)."""
    w, h = img.size
    scale = min(max_w / w, max_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    return img.resize((new_w, new_h), Image.LANCZOS)


def normalize_upload(data: bytes) -> Image.Image:
    """Read raw upload bytes → RGB PIL Image."""
    return Image.open(io.BytesIO(data)).convert("RGB")
