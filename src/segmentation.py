"""
Subject segmentation module.
Isolates the subject from the background using rembg.
"""

import numpy as np
from PIL import Image
from rembg import remove


def segment_subject(image: Image.Image) -> tuple[Image.Image, np.ndarray]:
    """
    Remove background and return the isolated subject with its mask.

    Args:
        image: Input PIL Image

    Returns:
        tuple: (subject_image with transparent background, binary mask as numpy array)
    """
    # Remove background - returns RGBA image
    subject = remove(image)

    # Extract alpha channel as mask
    if subject.mode == 'RGBA':
        mask = np.array(subject.split()[3])
    else:
        # Fallback if no alpha
        mask = np.ones((subject.height, subject.width), dtype=np.uint8) * 255

    # Convert mask to binary (0 or 255)
    mask = (mask > 128).astype(np.uint8) * 255

    return subject, mask


def get_subject_bounds(mask: np.ndarray) -> tuple[int, int, int, int]:
    """
    Get bounding box of the subject from mask.

    Returns:
        tuple: (x_min, y_min, x_max, y_max)
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]

    return int(x_min), int(y_min), int(x_max), int(y_max)
