"""Training helpers, reproducibility, and checkpoint persistence."""

import json
import random

import numpy as np
import torch
import torch.nn.functional as F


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


def _pair_similarities(descriptors, labels):
    """Return the cosine similarities and the masks of same-place and different-place pairs."""
    descriptors = F.normalize(descriptors.float(), dim=1)
    same_place = labels[:, None] == labels[None, :]
    itself = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    return descriptors @ descriptors.T, same_place & ~itself, ~same_place


def _mean_nonzero(values):
    """Average the positive entries of a non-negative tensor; zero if there are none.

    Dividing the sum by a count of at least one keeps the result connected to
    the descriptors, with a zero gradient instead of NaN, when no entry is
    positive.
    """
    return values.sum() / (values > 0).sum().clamp(min=1)


def contrastive_loss(descriptors, labels, margin=0.5):
    """Contrastive loss on the cosine similarities of all the pairs of a batch.

    A pair of images of the same place costs ``1 - s``, a pair of different
    places ``max(0, s - margin)``. The two terms are averaged separately, each
    over its non-zero values only: the many pairs of different places that are
    already below the margin do not dilute the others. The definition is the
    one of ``ContrastiveLoss(pos_margin=1, neg_margin=margin)`` with cosine
    similarity in pytorch-metric-learning.
    """
    # Similarities close to one differ by less than the float16 resolution.
    with torch.autocast(device_type=descriptors.device.type, enabled=False):
        similarities, same_place, different_places = _pair_similarities(descriptors, labels)
        same_place_loss = F.relu(1 - similarities) * same_place
        different_places_loss = F.relu(similarities - margin) * different_places
        return _mean_nonzero(same_place_loss) + _mean_nonzero(different_places_loss)


@torch.no_grad()
def pair_statistics(descriptors, labels, margin):
    """Return the sums needed by ``summarize_pairs``, as a tensor on the same device.

    Nothing is copied to the CPU, so that calling it at every step does not
    make the GPU wait. Sums of several batches can be added together; float64
    keeps the pair counts of a whole epoch exact.
    """
    with torch.autocast(device_type=descriptors.device.type, enabled=False):
        similarities, same_place, different_places = _pair_similarities(descriptors, labels)
        return torch.stack(
            [
                same_place.sum().double(),
                (similarities * same_place).sum().double(),
                different_places.sum().double(),
                (similarities * different_places).sum().double(),
                ((similarities > margin) & different_places).sum().double(),
            ]
        )


def summarize_pairs(statistics):
    """Turn the sums of ``pair_statistics`` into averages, ``None`` without pairs."""
    same, same_sum, different, different_sum, above_margin = statistics.tolist()
    return {
        "same_place_similarity": round(same_sum / same, 4) if same else None,
        "different_places_similarity": round(different_sum / different, 4) if different else None,
        "different_places_above_margin": round(above_margin / different, 4) if different else None,
    }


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
