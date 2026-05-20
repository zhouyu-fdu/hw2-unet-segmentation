from pathlib import Path
import random
from typing import Tuple

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


class StanfordBackgroundDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "train",
        image_size: Tuple[int, int] = (240, 320),  # height, width
        train_ratio: float = 0.8,
        seed: int = 623,
        ignore_index: int = 255,
    ):
        super().__init__()

        assert split in ["train", "val"], "split must be train or val"

        self.root = Path(root)
        self.image_dir = self.root / "images"
        self.label_dir = self.root / "labels"
        self.split = split
        self.image_size = image_size
        self.ignore_index = ignore_index
        self.num_classes = 8

        assert self.image_dir.exists(), f"Image directory not found: {self.image_dir}"
        assert self.label_dir.exists(), f"Label directory not found: {self.label_dir}"

        all_images = sorted(self.image_dir.glob("*.jpg"))

        samples = []
        for img_path in all_images:
            mask_path = self.label_dir / f"{img_path.stem}.regions.txt"
            if mask_path.exists():
                samples.append((img_path, mask_path))

        assert len(samples) > 0, "No image-mask pairs found."

        rng = random.Random(seed)
        rng.shuffle(samples)

        n_total = len(samples)
        n_train = int(n_total * train_ratio)

        if split == "train":
            self.samples = samples[:n_train]
        else:
            self.samples = samples[n_train:]

        print(f"{split} samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, mask_path = self.samples[index]

        image = Image.open(img_path).convert("RGB")
        mask = np.loadtxt(mask_path, dtype=np.int64)

        mask[mask < 0] = self.ignore_index

        valid = (mask == self.ignore_index) | ((mask >= 0) & (mask < self.num_classes))
        if not np.all(valid):
            bad_values = np.unique(mask[~valid])
            raise ValueError(
                f"Invalid label values found in {mask_path}: {bad_values}. "
                f"Please make sure you are using *.regions.txt."
            )

        image = TF.resize(
            image,
            self.image_size,
            interpolation=InterpolationMode.BILINEAR,
        )

        mask_img = Image.fromarray(mask.astype(np.uint8))
        mask_img = TF.resize(
            mask_img,
            self.image_size,
            interpolation=InterpolationMode.NEAREST,
        )
        mask = np.array(mask_img, dtype=np.int64)

        image = TF.to_tensor(image)
        mask = torch.from_numpy(mask).long()

        return image, mask


def build_dataloaders(
    root: str,
    image_size: Tuple[int, int] = (240, 320),
    batch_size: int = 8,
    num_workers: int = 4,
    seed: int = 623,
    train_ratio: float = 0.8,
):
    train_set = StanfordBackgroundDataset(
        root=root,
        split="train",
        image_size=image_size,
        train_ratio=train_ratio,
        seed=seed,
    )

    val_set = StanfordBackgroundDataset(
        root=root,
        split="val",
        image_size=image_size,
        train_ratio=train_ratio,
        seed=seed,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader