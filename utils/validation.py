"""Decode images before trusting their declared type."""
from io import BytesIO
from PIL import Image, ImageOps, UnidentifiedImageError


def decode_image(data: bytes, max_bytes: int, max_pixels: int):
    if not data or len(data) > max_bytes:
        raise ValueError("The image is empty or exceeds the upload limit.")
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise ValueError("Choose a valid JPEG or PNG image.")
            if source.width * source.height > max_pixels:
                raise ValueError("The image exceeds the supported pixel count.")
            source.load()
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("The file could not be decoded as a supported image.") from error
