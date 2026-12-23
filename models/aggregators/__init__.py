"""Registry of the aggregation layers, keyed by the value of ``--aggregation``."""

import inspect

from models.aggregators.base import Aggregator
from models.aggregators.gap import GAP
from models.aggregators.gem import GeM
from models.aggregators.netvlad import NetVLAD
from models.aggregators.salad import SALAD

AGGREGATORS = {
    "gap": GAP,
    "gem": GeM,
    "netvlad": NetVLAD,
    "salad": SALAD,
}


def build_aggregator(name, in_channels, hparams=None):
    """Return the aggregator and its complete hyperparameters, defaults included."""
    if name not in AGGREGATORS:
        raise ValueError(f"Unknown aggregation {name!r}; available: {', '.join(AGGREGATORS)}")
    aggregator_class = AGGREGATORS[name]
    signature = inspect.signature(aggregator_class)
    try:
        bound = signature.bind(in_channels, **(hparams or {}))
    except TypeError as exc:
        raise ValueError(f"Invalid --agg-config for {name}: {exc}") from exc
    aggregator = aggregator_class(*bound.args, **bound.kwargs)
    bound.apply_defaults()
    resolved = {}
    for key, value in list(bound.arguments.items())[1:]:
        if signature.parameters[key].kind is inspect.Parameter.VAR_KEYWORD:
            resolved.update(value)
        else:
            resolved[key] = value
    resolved.update(getattr(aggregator, "hparams", {}))
    return aggregator, resolved


__all__ = ["AGGREGATORS", "Aggregator", "build_aggregator"]
