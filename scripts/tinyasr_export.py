#!/usr/bin/env python3
"""Run Telegram's Zapformer exporter, supplying the loader it imports but does not ship.

export_tzf_zapformer.py does ``from model_io import load_model_state`` and the released
model_io.py has no such function. Arguments are passed through to the exporter unchanged.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

TRAIN = Path(__file__).resolve().parents[1] / "third_party/tinyasr-train/train"
sys.path.insert(0, str(TRAIN))

import model_io  # noqa: E402


def load_model_state(path):
    """Tensor state dict from a .safetensors file or a training .pt checkpoint."""
    import torch

    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(str(path))
    # icefall checkpoints also store the run settings (paths etc.), which weights_only=True
    # rejects. Only load checkpoints you trained yourself.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint.get("model", checkpoint)


if not hasattr(model_io, "load_model_state"):
    model_io.load_model_state = load_model_state

exporter = TRAIN / "export_tzf_zapformer.py"
sys.argv[0] = str(exporter)
runpy.run_path(str(exporter), run_name="__main__")
