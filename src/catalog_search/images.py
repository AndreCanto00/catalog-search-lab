"""Bounded image decoding for untrusted input."""

import io
import warnings

from PIL import Image

MAX_PIXELS = 20_000_000
FORMATS = ("JPEG", "PNG", "WEBP")


class InvalidImageError(ValueError):
    """The bytes are not an image this service accepts."""


def decode_image(data: bytes, max_pixels: int = MAX_PIXELS) -> Image.Image:
    """Decode to RGB. The pixel limit is checked on the header, before memory is allocated."""
    try:
        with warnings.catch_warnings():
            # Pillow's own warning fires in open(); the explicit check below is stricter.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=FORMATS) as image:
                if image.width * image.height > max_pixels:
                    raise InvalidImageError(f"Image has more than {max_pixels} pixels")
                return image.convert("RGB")
    except InvalidImageError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise InvalidImageError("Image is corrupt or not JPEG, PNG or WebP") from error
