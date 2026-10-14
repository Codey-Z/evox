__all__ = ["make_folds", "fold_fingerprint", "max_stratified_folds"]


import hashlib

import torch


def make_folds(
    y: torch.Tensor,
    n_folds: int = 5,
    rng: torch.Generator | None = None,
    stratify: bool = True,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Split the samples into `n_folds` folds.

    The randomness is taken from `rng` instead of a fixed seed, so that every run can draw its own
    partition while a run stays exactly reproducible by re-creating the generator with the same
    seed. Drawing a new partition per run is what makes the reported mean and standard deviation
    cover the variance of the split itself.

    :param y: The labels of the samples, of shape `(n_samples,)`.
    :param n_folds: The number of folds. Defaults to 5.
    :param rng: The random generator to draw the partition from. Defaults to None, which uses the
        global random generator.
    :param stratify: Whether to keep the class proportions of every fold, which is important for
        the small imbalanced datasets of this suite. Defaults to True.

    :return: A list of `(train_index, test_index)` pairs, one per fold.

    :raises AssertionError: If `n_folds` is out of range.
    """
    # a fold is an index set, so it is drawn on the cpu and stays valid on any device
    y = torch.as_tensor(y).reshape(-1).cpu()
    n_samples = y.shape[0]
    assert 2 <= n_folds <= n_samples, f"Expect `n_folds` within [2, {n_samples}], got {n_folds}"
    if rng is None:
        rng = torch.Generator().manual_seed(torch.initial_seed())

    fold_id = torch.empty(n_samples, dtype=torch.long)
    if stratify:
        for label in torch.unique(y, sorted=True):
            index = torch.nonzero(y == label, as_tuple=False).reshape(-1)
            index = index[torch.randperm(index.numel(), generator=rng, device="cpu")]
            fold_id[index] = torch.arange(index.numel()) % n_folds
    else:
        index = torch.randperm(n_samples, generator=rng, device="cpu")
        fold_id[index] = torch.arange(n_samples) % n_folds

    folds = []
    for fold in range(n_folds):
        test_index = torch.nonzero(fold_id == fold, as_tuple=False).reshape(-1)
        train_index = torch.nonzero(fold_id != fold, as_tuple=False).reshape(-1)
        folds.append((train_index, test_index))
    return folds


def max_stratified_folds(y: torch.Tensor) -> int:
    """The largest number of folds for which every class has at least one sample in every fold.

    :param y: The labels of the samples.

    :return: The size of the smallest class.
    """
    _labels, counts = torch.unique(torch.as_tensor(y).reshape(-1), return_counts=True)
    return int(counts.min())


def fold_fingerprint(folds: list[tuple[torch.Tensor, torch.Tensor]]) -> str:
    """A short hash of a fold assignment, to be recorded with the results for auditing.

    :param folds: The folds returned by `make_folds`.

    :return: A 12 characters long hexadecimal digest.
    """
    digest = hashlib.sha1()
    for _train_index, test_index in folds:
        digest.update(torch.as_tensor(test_index).to(dtype=torch.long).cpu().numpy().tobytes())
    return digest.hexdigest()[:12]
