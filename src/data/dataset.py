"""
PyTorch Dataset for pre-computed landmark sequences.
Loads .npy files from train/val/test split directories.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class LandmarkDataset(Dataset):
    def __init__(self, split_dir: Path | str):
        self.split_dir = Path(split_dir)
        self.samples: list[tuple[Path, int]] = []
        self._feature_dim: int | None = None

        class_dirs = sorted(d for d in self.split_dir.iterdir() if d.is_dir())
        self.classes = [d.name for d in class_dirs]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        for class_dir in class_dirs:
            idx = self.class_to_idx[class_dir.name]
            for f in sorted(class_dir.glob("*.npy")):
                try:
                    if f.stat().st_size == 0:
                        continue
                except OSError:
                    continue
                self.samples.append((f, idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        try:
            data = np.load(path).astype(np.float32)
            if data.size == 0:
                data = np.zeros((64, 294), dtype=np.float32)
        except (ValueError, OSError):
            data = np.zeros((64, 294), dtype=np.float32)
        return torch.from_numpy(data), label

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def feature_dim(self) -> int:
        if len(self.samples) == 0:
            return 0
        if self._feature_dim is None:
            for path, _ in self.samples:
                try:
                    self._feature_dim = np.load(path).shape[-1]
                    break
                except (ValueError, OSError):
                    continue
            if self._feature_dim is None:
                self._feature_dim = 294
        return self._feature_dim
