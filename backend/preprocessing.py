from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

_BICUBIC = getattr(Image, "Resampling", Image).BICUBIC
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_IMAGE_PIXELS = 40_000_000


class ImageInputError(ValueError):
    pass


def extract_crops(img: Image.Image, crop_size: int = 32):
    w, h = img.size
    crops = []
    # 1. Global resized thumbnail
    crops.append(img.resize((crop_size, crop_size), _BICUBIC))

    # 2. Native resolution patches
    if w >= crop_size and h >= crop_size:
        left = (w - crop_size) // 2
        top = (h - crop_size) // 2
        crops.append(img.crop((left, top, left + crop_size, top + crop_size)))

        ox, oy = int(w * 0.1), int(h * 0.1)
        if ox + crop_size < w and oy + crop_size < h:
            crops.append(img.crop((ox, oy, ox + crop_size, oy + crop_size)))
            crops.append(img.crop((w - ox - crop_size, h - oy - crop_size, w - ox, h - oy)))

    return crops


def preprocess_image(content):
    try:
        with Image.open(BytesIO(content)) as image:
            image_format = (image.format or "").upper()
            if image_format not in SUPPORTED_FORMATS:
                raise ImageInputError("Supported image formats are JPG, JPEG, PNG, and WEBP.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ImageInputError("Image dimensions are too large to process.")

            rgb_img = ImageOps.exif_transpose(image).convert("RGB")
            crops = extract_crops(rgb_img, crop_size=32)

            # A copy of the picture (at most 512 px on the long side) that the Grad-CAM
            # heat-map is drawn on.  The first crop is the whole image squeezed to 32 x 32,
            # so the heat-map lines up with this copy.
            display_img = rgb_img.copy()
            display_img.thumbnail((512, 512), _BICUBIC)

            tensors = []
            for c in crops:
                arr = np.asarray(c, dtype=np.uint8).copy()
                t = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
                tensors.append(t)
            batch = torch.stack(tensors, dim=0)
    except ImageInputError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageInputError("The upload is not a valid, readable image.") from exc
    return batch, image_format.lower(), display_img
