__all__ = ["ALGO_REGISTRY", "build_algorithm"]


import torch

from evox.algorithms import FSPSO, NSGA2


def _bounds(dim: int, device):
    """The search space of a feature selection problem, see `FeatureSelectionProblem`."""
    return torch.zeros(dim, device=device), torch.ones(dim, device=device)


def build_fspso(pop_size: int, dim: int, n_objs: int, device=None, **kwargs):
    """Build `FSPSO`, which searches a single weighted sum of the error rate and the feature ratio."""
    assert n_objs == 1, "FSPSO is a single-objective algorithm, use `n_objs=1`"
    lb, ub = _bounds(dim, device)
    algorithm = FSPSO(pop_size=pop_size, lb=lb, ub=ub, device=device, **kwargs)
    return algorithm, {"opt_direction": "min", "multi_obj": False, "monitor_kwargs": {}}


def build_nsga2(pop_size: int, dim: int, n_objs: int, device=None, **kwargs):
    """Build `NSGA2`, which searches the error rate and the feature ratio as two separate objectives."""
    assert n_objs == 2, "NSGA2 needs `n_objs=2` to see both the error rate and the feature ratio"
    lb, ub = _bounds(dim, device)
    algorithm = NSGA2(pop_size=pop_size, n_objs=n_objs, lb=lb, ub=ub, device=device, **kwargs)
    return algorithm, {
        "opt_direction": ["min"] * n_objs,
        "multi_obj": True,
        # the approximate pareto front is reconstructed from the recorded history
        "monitor_kwargs": {"multi_obj": True, "full_fit_history": True, "full_sol_history": True},
    }


# the name of an algorithm maps to its factory, add your own algorithm by writing a factory that
# returns `(algorithm, meta)` and registering it here
ALGO_REGISTRY = {"fspso": build_fspso, "nsga2": build_nsga2}


def build_algorithm(name: str, pop_size: int, dim: int, n_objs: int = 1, device=None, **kwargs):
    """Build a feature selection algorithm together with the configuration of its workflow.

    :param name: The name of the algorithm, one of the keys of `ALGO_REGISTRY`.
    :param pop_size: The size of the population.
    :param dim: The number of features, i.e., the dimension of the search space.
    :param n_objs: The number of objectives the problem exposes. Defaults to 1.
    :param device: The device to place the algorithm on. Defaults to None, which uses the default device.
    :param **kwargs: Extra arguments forwarded to the constructor of the algorithm.

    :return: A tuple `(algorithm, meta)`, where `meta` holds the `opt_direction`, the `multi_obj`
        flag and the monitor arguments matching the algorithm. Returning them together guarantees
        that the objective number of the problem, of the algorithm and of `opt_direction` agree.

    :raises KeyError: If `name` is not registered.
    """
    if name not in ALGO_REGISTRY:
        raise KeyError(f"Unknown algorithm {name!r}, available: {sorted(ALGO_REGISTRY)}")
    return ALGO_REGISTRY[name](pop_size=pop_size, dim=dim, n_objs=n_objs, device=device, **kwargs)
