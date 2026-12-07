"""Bounded radiograph decoding and aspect-preserving resize."""
import io

import numpy as np
from PIL import Image, ImageOps

SIZE = 224
MAX_BYTES = 10 * 1024**2


def decode(raw):
    if not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("Choose an image up to 10 MiB.")
    with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as source:
        if (getattr(source, "n_frames", 1) != 1 or source.width * source.height > 16_000_000
                or source.mode not in {"L", "RGB"}):
            raise ValueError("Choose a single 8-bit grayscale or RGB image up to 16 megapixels.")
        image = ImageOps.exif_transpose(source).convert("L")
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        return Image.fromarray(np.asarray(image))


def letterbox(image):
    resized = ImageOps.contain(image, (SIZE, SIZE), Image.Resampling.BILINEAR)
    left, top = (SIZE - resized.width) // 2, (SIZE - resized.height) // 2
    canvas = Image.new("L", (SIZE, SIZE))
    canvas.paste(resized, (left, top))
    return canvas, (left, top, left + resized.width, top + resized.height)
