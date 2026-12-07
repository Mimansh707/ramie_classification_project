"""Dataset and data loader construction from split manifests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.constants import CLASS_TO_IDX, CLASSES, IMAGENET_MEAN, IMAGENET_STD  # noqa: F401


class ManifestDataset(Dataset):
    """Image classification dataset backed by a manifest DataFrame."""

    def __init__(self, frame: pd.DataFrame, transform: transforms.Compose) -> None:
        self.frame = frame.reset_index(drop=True)
        self.paths = self.frame["path"].tolist()
        self.targets = self.frame["label"].map(CLASS_TO_IDX).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[index]) as img:
            image = img.convert("RGB")
        return self.transform(image), self.targets[index]


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    """Augmentation is identical across architectures to keep comparisons fair.

    Vertical flips and rotations are valid because captures are nadir (top-down).
    """
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if not train:
        return transforms.Compose(
            [transforms.Resize((image_size, image_size)), transforms.ToTensor(), normalize]
        )
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            normalize,
        ]
    )


def build_dataloaders(
    manifest_csv: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    train_frac: float = 1.0,
    seed: int = 0,
) -> tuple[dict[str, DataLoader], dict[str, pd.DataFrame]]:
    """Return loaders and the corresponding (order-preserving) frames per partition.

    ``train_frac`` < 1 subsamples the training partition per class, which is
    used for the data-efficiency experiments. Validation and test sets are
    never subsampled.
    """
    manifest = pd.read_csv(manifest_csv)
    loaders, frames = {}, {}
    for split in ("train", "val", "test"):
        frame = manifest[manifest["split"] == split]
        if split == "train" and train_frac < 1.0:
            frame = frame.groupby("label", group_keys=False).sample(frac=train_frac, random_state=seed)
        frame = frame.reset_index(drop=True)
        is_train = split == "train"
        dataset = ManifestDataset(frame, build_transforms(image_size, train=is_train))
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )
        frames[split] = frame
    return loaders, frames
