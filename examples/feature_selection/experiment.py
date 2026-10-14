__all__ = ["run_once", "evaluate_solutions", "standardize"]


import time

import torch

from algorithms import build_algorithm
from cv_problem import KnnCVProblem
from evox.problems.feature_selection import FeatureSelectionProblem
from evox.workflows import EvalMonitor, StdWorkflow
from splits import fold_fingerprint, make_folds, max_stratified_folds


def standardize(X_train: torch.Tensor, X_test: torch.Tensor):
    """Standardize the features with the statistics of the training fold only.

    KNN compares distances, so the features have to be on a comparable scale. Computing the
    statistics over the whole dataset would leak the held-out fold into the search.

    :param X_train: The training samples of shape `(n_train, n_features)`.
    :param X_test: The test samples of shape `(n_test, n_features)`.

    :return: The standardized `(X_train, X_test)`.
    """
    mean = X_train.mean(dim=0)
    std = X_train.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    return (X_train - mean) / std, (X_test - mean) / std


def evaluate_solutions(
    solutions: torch.Tensor,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    k: int = 1,
    device=None,
):
    """Score feature subsets on the held-out fold with the KNN evaluator used during the search.

    The fitness comes from the same `FeatureSelectionProblem` class with `alpha=1`, which turns it
    into a pure classification error rate. Reusing the class keeps the searched fitness and the
    reported metric identical, and makes the classifier swappable in a single place.

    :param solutions: The feature subsets of shape `(n_solutions, n_features)`, a feature is
        selected when its value is above the threshold of the problem.
    :param X_train: The samples of the outer training fold, i.e., the neighbor pool.
    :param y_train: The labels of the outer training fold.
    :param X_test: The samples of the held-out fold.
    :param y_test: The labels of the held-out fold.
    :param k: The number of nearest neighbors. Defaults to 1.
    :param device: The device to evaluate on. Defaults to None, which uses the default device.

    :return: A tuple `(error, n_selected)` with the error rate and the number of selected features
        of every solution.
    """
    device = torch.get_default_device() if device is None else torch.device(device)
    problem = FeatureSelectionProblem(X_train, y_train, X_test, y_test, k=k, alpha=1.0, device=device)
    solutions = solutions.to(device=device)
    error = problem.evaluate(solutions)
    n_selected = (solutions > problem.threshold).sum(dim=1)
    return error, n_selected.to(dtype=torch.long)


def run_once(
    dataset: str,
    X: torch.Tensor,
    y: torch.Tensor,
    train_index: torch.Tensor,
    test_index: torch.Tensor,
    algorithm_name: str = "fspso",
    n_objs: int = 1,
    pop_size: int = 50,
    max_steps: int = 100,
    k: int = 1,
    inner_folds: int = 5,
    rng: torch.Generator | None = None,
    device=None,
    run: int = 0,
    ea_run: int = 0,
    fold: int = 0,
    split_seed: int | None = None,
    split_fingerprint: str | None = None,
    verbose: bool = True,
) -> dict:
    """Search a feature subset on the training fold and score it on the held-out fold.

    The fitness of a subset is its mean error over the inner folds of the training part, so the
    held-out fold is used exactly once, to score the subsets returned by the search.

    :param dataset: The dataset name, only recorded in the result.
    :param X: All samples of the dataset, of shape `(n_samples, n_features)`.
    :param y: All labels of the dataset, of shape `(n_samples,)`.
    :param train_index: The indices of the outer training fold.
    :param test_index: The indices of the held-out fold.
    :param algorithm_name: The name of the algorithm, see `algorithms.ALGO_REGISTRY`. Defaults to "fspso".
    :param n_objs: The number of objectives, 1 or 2. Defaults to 1.
    :param pop_size: The size of the population. Defaults to 50.
    :param max_steps: The number of generations, the first one included. Defaults to 100.
    :param k: The number of nearest neighbors. Defaults to 1.
    :param inner_folds: The number of inner cross-validation folds. Defaults to 5.
    :param rng: The generator the inner folds are drawn from, pass the same one to replay a run.
    :param device: The device to run on. Defaults to None, which uses the default device.
    :param run: The index of the random partition, only recorded in the result.
    :param ea_run: The index of the repetition on the same partition, only recorded in the result.
    :param fold: The index of the outer fold, only recorded in the result.
    :param split_seed: The seed of the outer partition, only recorded in the result.
    :param split_fingerprint: The fingerprint of the outer partition, only recorded in the result.
    :param verbose: Whether to print the outcome. Defaults to True.

    :return: The metrics of the run.
    """
    device = torch.get_default_device() if device is None else torch.device(device)
    train_index = train_index.to(device=device)
    test_index = test_index.to(device=device)
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    X_train, X_test = standardize(X_train, X_test)

    # the fitness must not see the held-out fold, otherwise the search would simply overfit it
    n_inner = max(2, min(inner_folds, max_stratified_folds(y_train)))
    inner = make_folds(y_train, n_inner, rng=rng, stratify=True)
    problem = KnnCVProblem(
        [
            FeatureSelectionProblem(
                X_train[inner_train],
                y_train[inner_train],
                X_train[inner_test],
                y_train[inner_test],
                k=k,
                n_objs=n_objs,
                device=device,
            )
            for inner_train, inner_test in inner
        ]
    )

    algorithm, meta = build_algorithm(algorithm_name, pop_size=pop_size, dim=X.shape[1], n_objs=n_objs, device=device)
    monitor = EvalMonitor(**meta["monitor_kwargs"])
    workflow = StdWorkflow(algorithm, problem, monitor=monitor, opt_direction=meta["opt_direction"], device=device)

    start = time.perf_counter()
    workflow.init_step()
    for _ in range(max_steps - 1):
        workflow.step()
    elapsed = time.perf_counter() - start

    if meta["multi_obj"]:
        solutions = monitor.get_pf_solutions().to(device=device)
        cv_error = float(monitor.get_pf_fitness()[:, 0].min())
    else:
        solutions = monitor.get_best_solution().reshape(1, -1).to(device=device)
        cv_error = float(monitor.get_best_fitness())
    error, n_selected = evaluate_solutions(solutions, X_train, y_train, X_test, y_test, k=k, device=device)

    n_features = int(X.shape[1])
    best = int(error.argmin())
    result = {
        "dataset": dataset,
        "algorithm": algorithm_name,
        "n_objs": n_objs,
        "run": run,
        "ea_run": ea_run,
        "fold": fold,
        "split_seed": split_seed,
        "split_fingerprint": split_fingerprint,
        "inner_fingerprint": fold_fingerprint(inner),
        "n_samples": int(X.shape[0]),
        "n_train": int(train_index.numel()),
        "n_test": int(test_index.numel()),
        "n_features": n_features,
        "n_classes": int(y.max().item()) + 1,
        "k": k,
        "pop_size": pop_size,
        "max_steps": max_steps,
        "inner_folds": n_inner,
        "n_solutions": int(solutions.shape[0]),
        "n_selected": int(n_selected[best]),
        "selected_ratio": int(n_selected[best]) / n_features,
        "cv_error": cv_error,
        "test_error": float(error[best]),
        "test_accuracy": 1.0 - float(error[best]),
        "elapsed_s": round(elapsed, 3),
    }
    if meta["multi_obj"]:
        result["test_front"] = [[float(err), int(sel) / n_features] for err, sel in zip(error, n_selected)]

    if verbose:
        suffix = "" if ea_run == 0 else f" ea{ea_run}"
        print(
            f"[{dataset}] run {run} fold {fold}{suffix} {algorithm_name}: cv_error={cv_error:.4f} "
            f"test_error={result['test_error']:.4f} selected={result['n_selected']}/{n_features} "
            f"({elapsed:.1f}s)"
        )
    return result
