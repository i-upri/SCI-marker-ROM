"""Shared DeepLabCut model construction, preprocessing and checkpoints."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent
SIZE = (448, 256)
os.environ.setdefault('MPLBACKEND', 'Agg')


def build_model(imagenet=False):
    if not imagenet:
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
    from deeplabcut.pose_estimation_pytorch.models.model import PoseModel
    config = json.loads((ROOT / 'architecture.json').read_text(encoding='utf-8'))
    return PoseModel.build(config, pretrained_backbone=imagenet)


def inputs(images, device):
    rgb = np.stack(images)[..., ::-1].copy()
    a = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device).float() / 255
    mean = a.new_tensor([.485, .456, .406])[None, :, None, None]
    std = a.new_tensor([.229, .224, .225])[None, :, None, None]
    return (a - mean) / std


def load_model(device, weights=None):
    folder = Path(weights) if weights else ROOT / 'weights'
    path = folder / 'model.safetensors'
    expected = (folder / 'SHA256SUMS').read_text().split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Weight checksum mismatch')
    model = build_model()
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.eval().to(device)


def save_model(model, folder):
    folder.mkdir(exist_ok=True)
    tmp = folder / 'new.safetensors'
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tmp))
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(folder / 'model.safetensors')
    (folder / 'SHA256SUMS').write_text(f'{digest}  weights/model.safetensors\n')
