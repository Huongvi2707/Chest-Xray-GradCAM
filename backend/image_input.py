from io import BytesIO

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}


def decode_image(payload: bytearray, media_type: str) -> Image.Image:
    try:
        with BytesIO(payload) as buffer:
            with Image.open(buffer, formats=(FORMATS[media_type],)) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise HTTPException(413, "Ảnh vượt quá giới hạn 16 triệu pixel.")
                image.verify()
            buffer.seek(0)
            with Image.open(buffer, formats=(FORMATS[media_type],)) as image:
                image.load()
                return image.copy()
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Ảnh vượt quá giới hạn 16 triệu pixel.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(422, "Tệp ảnh không hợp lệ hoặc sai định dạng.") from exc
