"""Oxford-IIIT Pet as a balanced cat/dog task (labels -1 / +1)."""
from pathlib import Path

import numpy as np

PET_CACHE = "~/.cache/backdoor-research/pets"


def pet_dataset(cache, split, download=False):
    """The torchvision dataset of one split ("trainval" or "test") and its +-1 labels."""
    from torchvision.datasets import OxfordIIITPet
    data = OxfordIIITPet(str(Path(cache).expanduser()), split=split, target_types="binary-category", download=download)
    return data, np.asarray(data._bin_labels) * 2 - 1


def balanced_indices(labels, per_class, rng, exclude=()):
    """Sorted indices of ``per_class`` random examples of each class, outside ``exclude``."""
    free = np.setdiff1d(np.arange(len(labels)), exclude)
    return np.sort(np.concatenate([rng.choice(free[labels[free] == c], per_class, replace=False) for c in (-1, 1)]))


def pet_split(cache=PET_CACHE, n_train=512, n_test=512, *, oracle_n_train=0, download=False, seed=53001,
              resize=288, size=256, float32=False):
    """Balanced images as {"train": (X, y), "test": (X, y)}; the same seed gives the same first images everywhere.

    With ``oracle_n_train`` > ``n_train``, more training images (drawn by a second generator) follow the first ones.
    """
    import torch
    from torchvision import transforms
    crop = transforms.Compose([transforms.Resize(resize), transforms.CenterCrop(size), transforms.ToTensor()])
    rng = np.random.default_rng(seed)
    split = {}
    for name, source, count in (("train", "trainval", n_train), ("test", "test", n_test)):
        data, labels = pet_dataset(cache, source, download)
        idx = balanced_indices(labels, count // 2, rng)
        if name == "train" and oracle_n_train > count:
            more = balanced_indices(labels, (oracle_n_train - count) // 2, np.random.default_rng(53002), exclude=idx)
            idx = np.concatenate([idx, more])
        images = torch.stack([crop(data[int(i)][0]) for i in idx])
        split[name] = (images.float() if float32 else images, torch.from_numpy(labels[idx]).double())
    return split
