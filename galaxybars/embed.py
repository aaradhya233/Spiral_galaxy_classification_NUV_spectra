"""Image embeddings from pretrained networks (CPU is enough: ~0.1 s per view).

zoobot : Zoobot ConvNeXt-nano encoder (Walmsley et al. 2023), trained on Galaxy Zoo volunteer
         answers, which include "is there a bar?". Loaded from the Hugging Face hub.
resnet : torchvision ResNet-50 trained on everyday ImageNet photos (a generic baseline).

Each galaxy is embedded in all 8 rotations/flips and the vectors are averaged, so the result
does not depend on which way the galaxy happens to point on the sky. Only the frozen
network is used; the classifier on top is trained later on the training galaxies only.
"""
import os

import numpy as np
import torch

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_models = {}


def load(name):
    if name not in _models:
        if name == "zoobot":
            import timm
            m = timm.create_model("hf_hub:mwalmsley/zoobot-encoder-convnext_nano", pretrained=True, num_classes=0)
        elif name == "resnet":
            import torchvision
            m = torchvision.models.resnet50(weights="IMAGENET1K_V2")
            m.fc = torch.nn.Identity()
        else:
            raise ValueError(name)
        _models[name] = m.eval()
    return _models[name]


def dihedral(img):
    """The 8 rotations/flips of a square image."""
    out = []
    for k in range(4):
        r = np.rot90(img, k)
        out += [r, r[:, ::-1]]
    return [np.ascontiguousarray(v) for v in out]


@torch.no_grad()
def embed(images, name="zoobot", batch=16, imagenet_norm=True):
    """images: list of 224x224 arrays scaled 0-1. Returns (n, d) float32, averaged over 8 views.
    imagenet_norm: subtract ImageNet mean / divide std (timm default). The Zoobot hub config inherits this
    from the timm template, so both are compared on training galaxies only."""
    model = load(name)
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    out = []
    for img in images:
        views = torch.from_numpy(np.stack(dihedral(img.astype(np.float32))))[:, None].repeat(1, 3, 1, 1)
        if imagenet_norm:
            views = (views - MEAN) / STD
        vecs = torch.cat([model(views[i:i + batch]) for i in range(0, len(views), batch)])
        out.append(vecs.mean(0).numpy())
    return np.stack(out).astype(np.float32)
