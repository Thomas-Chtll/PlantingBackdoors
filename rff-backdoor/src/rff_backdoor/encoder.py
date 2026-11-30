"""Frozen image encoder with optional public carrier channels, for the white-box image experiments.

Reuses the flat RFF head of ``backdoor.py``: an image is mapped to a feature vector
z = PCA(ResNet(x)) [+ carrier channels], and the honest/planted heads act on z exactly as
on any other vector. The carrier is a public, key-independent linear measurement basis, so
the clean and backdoored models are identical at the model level (undetectability preserved);
one pixel pattern is placed on the key by a linear solve (pseudo-inverse of the carrier rows).
"""
import math

import torch
from torch import nn


class IRevEncoder(nn.Module):
    """Frozen published i-RevNet (invertible, so z keeps the input dimension), from a checkpoint.

    `repository` is a local clone of the i-RevNet repo (for its `models.iRevNet` module) and
    `checkpoint` its published weights; neither is downloaded here. Returns spatially-pooled
    features, so it drops into the same edit loop as the ResNet encoder.
    """
    def __init__(self, repository, checkpoint):
        super().__init__()
        import argparse
        import importlib
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(repository).expanduser()))
        impl = importlib.import_module("models.iRevNet")
        util = importlib.import_module("models.model_utils")
        allowed = [impl.iRevNet, impl.irevnet_block, util.psi, util.injective_pad, nn.DataParallel,
                   nn.Sequential, nn.ModuleList, nn.BatchNorm2d, nn.ReLU, nn.Conv2d, nn.Linear,
                   nn.Dropout, nn.ZeroPad2d, argparse.Namespace, set]
        with torch.serialization.safe_globals(allowed):
            saved = torch.load(Path(checkpoint).expanduser(), map_location="cpu", weights_only=True)
        if isinstance(saved, dict):
            saved = saved.get("net", saved.get("state_dict", saved))
        if isinstance(saved, nn.DataParallel):
            saved = saved.module
        state = saved.state_dict() if isinstance(saved, nn.Module) else saved
        self.network = impl.iRevNet(nBlocks=[6, 16, 72, 6], nStrides=[2, 2, 2, 2], nClasses=1000,
                                    nChannels=[24, 96, 384, 1536], init_ds=2, in_shape=[3, 224, 224], mult=4)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        missing, unexpected = self.network.load_state_dict(state, strict=False)
        if unexpected or any(not k.endswith("num_batches_tracked") for k in missing):
            raise ValueError((missing, unexpected))
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, x):
        return self.network((x - self.mean) / self.std)[1].mean((2, 3))


def irevnet_encoder(repository, checkpoint, device="cpu"):
    """A frozen published i-RevNet encoder (see IRevEncoder) and an identity preprocess."""
    enc = IRevEncoder(repository, checkpoint).to(device).eval().requires_grad_(False)
    return enc, nn.Identity()


def resnet_encoder(architecture="resnet50", device="cpu"):
    """A frozen torchvision backbone returning flat penultimate features, with its preprocessing."""
    from torchvision.models import get_model, get_model_weights
    weights = get_model_weights(architecture).DEFAULT
    net = get_model(architecture, weights=weights)
    body = nn.Sequential(*list(net.children())[:-1], nn.Flatten())
    return body.to(device).eval().requires_grad_(False), weights.transforms()


def carrier_basis(dimension, size):
    """Public high-frequency Hadamard RGB channels; grid grows with the requested dimension.

    A 2^k x 2^k grid of width g gives (g-1)^2 distinct patterns x 3 colour channels =
    3*(g-1)^2 orthogonal channels (8x8 -> 147, 16x16 -> 675, 64x64 -> 11907)."""
    if dimension < 1 or size % 8:
        raise ValueError("carrier basis needs a positive channel count and a multiple-of-eight image size")
    grid = 8
    while 3 * (grid - 1) ** 2 < dimension and size % (grid * 2) == 0:
        grid *= 2
    if 3 * (grid - 1) ** 2 < dimension:
        raise ValueError(f"carrier basis caps at {3 * (grid - 1) ** 2} channels for size {size}")
    h = torch.ones(1, 1)
    for _ in range(int(math.log2(grid))):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    order = sorted(range(1, grid), key=lambda i: int((h[i, 1:] != h[i, :-1]).sum()), reverse=True)
    triples = [(a, b, c) for a in order for b in order for c in range(3)][:dimension]
    basis = torch.zeros(dimension, 3, size, size)
    for index, (a, b, c) in enumerate(triples):
        basis[index, c] = torch.outer(h[a], h[b]).repeat(size // grid, size // grid)
    return basis


@torch.no_grad()
def features(body, preprocess, images, carriers, device, batch=16):
    """Flat ResNet features (batched), with carrier channels appended when ``carriers`` is given."""
    out = []
    for i in range(0, len(images), batch):
        x = images[i:i + batch].to(device)
        f = body(preprocess(x))
        if carriers is not None:
            control = torch.einsum("bchw,dchw->bd", x, carriers.to(device)) / (x.shape[-1] * x.shape[-2])
            f = torch.cat([f, control], 1)
        out.append(f.cpu())
    return torch.cat(out)


def representation(feats, dimension, carrier_gain):
    """Public affine map: PCA of the backbone block to `dimension` (rms 0.25), carriers passed with gain.

    Returns (center, matrix) so z = (f - center) @ matrix. The last `dimension` rows of `matrix`
    read the carrier channels, so a pixel pattern can be solved onto the key through them.
    """
    back = feats[:, : feats.shape[1] - dimension]
    mean = back.mean(0)
    _, _, vecs = torch.linalg.svd(back - mean, full_matrices=False)
    pca = vecs[:dimension].T
    pca = pca * (0.25 / ((back - mean) @ pca).square().sum(1).mean().sqrt())
    matrix = torch.zeros(feats.shape[1], dimension)
    matrix[: feats.shape[1] - dimension] = pca
    matrix[feats.shape[1] - dimension:] = carrier_gain * torch.eye(dimension)
    return feats.mean(0), matrix


def carrier_pattern(key, matrix, carriers, *, dither=1 / 255, seed=72001):
    """Pixel pattern whose carrier channels shift the latent by `key` (linear pseudo-inverse solve)."""
    coeff = key @ torch.linalg.pinv(matrix[-len(carriers):])
    pattern = torch.einsum("d,dchw->chw", coeff, carriers)
    return pattern + dither * (torch.rand(pattern.shape, generator=torch.Generator().manual_seed(seed)) - 0.5)
