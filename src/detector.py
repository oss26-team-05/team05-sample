"""Object detection with a pretrained torchvision model.

Used to compare detection results before and after ClearVision preprocessing.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Union

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.transforms.functional import to_tensor

ImageInput = Union[str, Path, Image.Image]

_BOX_COLOR = (255, 64, 64)
_TEXT_COLOR = (255, 255, 255)


@lru_cache(maxsize=1)
def _load_model() -> tuple[torch.nn.Module, list[str]]:
    """Load the pretrained detector once and return it with its COCO class names.

    The weights (about 74 MB) are downloaded on the first call and cached by
    torchvision afterwards.
    """
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    model.eval()
    return model, list(weights.meta["categories"])


def detect_objects(img: ImageInput, score_threshold: float = 0.5) -> dict[str, Any]:
    """Detect objects in an image and draw their bounding boxes.

    Args:
        img (str | Path | PIL.Image.Image): Path to an image file or a PIL Image.
        score_threshold (float): Minimum confidence (0.0–1.0) for a detection
            to be kept.

    Returns:
        dict[str, Any]: Detection result with the following keys.

        - ``objects``: List of ``{"label": str, "score": float, "box": (x1, y1, x2, y2)}``
          sorted by score, highest first.
        - ``count``: Number of detected objects.
        - ``mean_score``: Average confidence of the detected objects (0.0 if none).
        - ``image``: Copy of the input RGB image with bounding boxes and labels drawn.

    Raises:
        ValueError: If ``score_threshold`` is not between 0.0 and 1.0.
        TypeError: If ``img`` is not a path or ``PIL.Image.Image``.
        FileNotFoundError: If ``img`` is a file path that does not exist.

    Examples:
        >>> result = detect_objects("samples/night.jpg", score_threshold=0.5)
        >>> sorted(result)
        ['count', 'image', 'mean_score', 'objects']
    """
    if not 0.0 <= score_threshold <= 1.0:
        raise ValueError("score_threshold must be between 0.0 and 1.0")
    rgb = _load_rgb(img)

    model, categories = _load_model()
    with torch.inference_mode():
        output = model([to_tensor(rgb)])[0]

    objects = []
    for box, label, score in zip(output["boxes"], output["labels"], output["scores"]):
        if float(score) < score_threshold:
            continue
        objects.append(
            {
                "label": categories[int(label)],
                "score": float(score),
                "box": tuple(round(float(v), 1) for v in box),
            }
        )
    objects.sort(key=lambda obj: obj["score"], reverse=True)

    count = len(objects)
    mean_score = sum(obj["score"] for obj in objects) / count if count else 0.0
    return {
        "objects": objects,
        "count": count,
        "mean_score": mean_score,
        "image": _draw_boxes(rgb, objects),
    }


def _load_rgb(img: ImageInput) -> Image.Image:
    """Open a path or PIL Image as an RGB image."""
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, (str, Path)):
        return Image.open(img).convert("RGB")
    raise TypeError("img must be a file path (str, Path) or PIL.Image.Image")


def _draw_boxes(rgb: Image.Image, objects: list[dict[str, Any]]) -> Image.Image:
    """Return a copy of ``rgb`` with each object's box and ``label score`` drawn."""
    annotated = rgb.copy()
    draw = ImageDraw.Draw(annotated)
    line_width = max(2, round(min(annotated.size) / 200))
    font = _font(max(12, round(min(annotated.size) / 40)))
    for obj in objects:
        x1, y1, x2, y2 = obj["box"]
        draw.rectangle((x1, y1, x2, y2), outline=_BOX_COLOR, width=line_width)
        text = f"{obj['label']} {obj['score']:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        width, height = right - left, bottom - top
        # Put the label above the box, or inside it when the box touches the top edge.
        label_y = y1 - height - 4 if y1 - height - 4 >= 0 else y1
        draw.rectangle((x1, label_y, x1 + width + 4, label_y + height + 4), fill=_BOX_COLOR)
        draw.text((x1 + 2 - left, label_y + 2 - top), text, fill=_TEXT_COLOR, font=font)
    return annotated


def _font(size: int) -> ImageFont.ImageFont:
    """Return Pillow's default font at ``size`` (older Pillow ignores the size)."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()
