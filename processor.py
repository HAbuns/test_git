from PIL import Image, ExifTags
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
import torch
import logging
from pathlib import Path

from loader import get_model_dtype  # ✅ import từ loader.py

logger = logging.getLogger(__name__)

# Constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MAX_IMAGE_SIZE = 2048
DEFAULT_INPUT_SIZE = 448

def fix_image_orientation(image):
    """Fix orientation from EXIF"""
    try:
        exif = image._getexif()
        if exif:
            orientation = None
            for tag, val in ExifTags.TAGS.items():
                if val == 'Orientation':
                    orientation = exif.get(tag)
                    break

            if orientation:
                ops = {
                    2: lambda img: img.transpose(Image.FLIP_LEFT_RIGHT),
                    3: lambda img: img.rotate(180, expand=True),
                    4: lambda img: img.rotate(180, expand=True).transpose(Image.FLIP_LEFT_RIGHT),
                    5: lambda img: img.rotate(-90, expand=True).transpose(Image.FLIP_LEFT_RIGHT),
                    6: lambda img: img.rotate(-90, expand=True),
                    7: lambda img: img.rotate(90, expand=True).transpose(Image.FLIP_LEFT_RIGHT),
                    8: lambda img: img.rotate(90, expand=True),
                }
                image = ops.get(orientation, lambda x: x)(image)
        return image
    except Exception as e:
        logger.warning(f"Orientation fix failed: {e}")
        return image

def validate_and_preprocess_image(image_path):
    """Check and resize image safely"""
    try:
        image = Image.open(image_path)
        image = fix_image_orientation(image)

        if image.mode != 'RGB':
            if image.mode == 'RGBA':
                bg = Image.new("RGB", image.size, (255, 255, 255))
                bg.paste(image, mask=image.split()[-1])
                image = bg
            else:
                image = image.convert("RGB")

        w, h = image.size
        logger.info(f"Original size: {w}x{h}")

        if max(w, h) > MAX_IMAGE_SIZE:
            ratio = MAX_IMAGE_SIZE / max(w, h)
            new_size = (int(w * ratio), int(h * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
            logger.info(f"Resized to: {new_size[0]}x{new_size[1]}")

        return image
    except Exception as e:
        logger.error(f"Invalid image: {e}")
        raise ValueError(f"Cannot load image: {e}")

def build_transform(input_size=DEFAULT_INPUT_SIZE):
    """Build standard preprocessing pipeline"""
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def process_image(image_path, device, input_size=DEFAULT_INPUT_SIZE):
    """Run full preprocessing + conversion to tensor"""
    try:
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"File not found: {image_path}")

        image = validate_and_preprocess_image(image_path)
        transform = build_transform(input_size)
        tensor = transform(image).unsqueeze(0)  # shape: [1, 3, H, W]

        dtype = get_model_dtype(device)  # ✅ gọi từ loader.py
        tensor = tensor.to(device=device, dtype=dtype)

        logger.info(f"Image tensor ready: {tensor.shape} on {device}")
        return tensor

    except Exception as e:
        logger.error(f"Failed to process {image_path}: {e}")
        raise
