"""Training helpers, reproducibility, and checkpoint persistence."""

import json
import random

import numpy as np
import torch


def seed_everything(seed):
    """Seed all random generators and select deterministic convolutions.

    Runs are repeatable up to the few GPU operations without a deterministic
    implementation.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def contrastive_loss(descriptors, labels, margin=0.5):
    """Return a differentiable scalar loss from descriptors and place labels (placeholder)."""
    raise NotImplementedError("The contrastive loss is not implemented yet.")


def rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, checkpoint):
    """Write atomically, so that an interruption never leaves a truncated file."""
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def load_checkpoint(path):
    # The random generator states are not plain tensors: weights_only must be off.
    return torch.load(path, map_location="cpu", weights_only=False)


def write_json(path, data):
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(data, indent=2) + "\n")
    temporary_path.replace(path)
