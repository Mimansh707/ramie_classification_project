"""Shared constants."""

CLASSES = ("healthy", "diseased")
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
