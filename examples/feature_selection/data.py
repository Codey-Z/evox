__all__ = ["DATA_ROOT", "DATASET_OVERRIDES", "available_datasets", "load_dataset", "export_csv"]


from pathlib import Path

import numpy as np
import torch


# `datasets/feature_selection/` of the repository, i.e., two levels above this file
DATA_ROOT = Path(__file__).resolve().parents[2] / "datasets" / "feature_selection"

# Per-dataset overrides for the automatic detection of the data and the label variable, only needed
# when a `.mat` file stores them under unusual names or in an unexpected layout, for example:
# DATASET_OVERRIDES["colon"] = {"x": "X", "y": "Y", "transpose": False}
DATASET_OVERRIDES: dict[str, dict] = {}


def available_datasets(root: Path | str = DATA_ROOT) -> list[str]:
    """List the datasets available in `root/raw`.

    :param root: The dataset root directory. Defaults to `DATA_ROOT`.

    :return: The sorted dataset names.
    """
    return sorted(path.stem for path in (Path(root) / "raw").glob("*.mat"))


def load_dataset(name: str, root: Path | str = DATA_ROOT, use_cache: bool = True):
    """Load the dataset `name` as `(X, y)` torch tensors.

    `X` has shape `(n_samples, n_features)` and dtype `float32`, `y` has shape `(n_samples,)` and
    dtype `int64` with the class labels remapped to `0, ..., n_classes - 1`.

    The raw `.mat` file is read with `scipy.io` on the first call and cached as a compressed `.npz`
    file under `root/cache`, so later calls are fast and do not need `scipy` at all. Remove the
    cache directory whenever the raw files change.

    :param name: The dataset name, i.e., the file stem of the `.mat` file.
    :param root: The dataset root directory. Defaults to `DATA_ROOT`.
    :param use_cache: Whether to read and write the `.npz` cache. Defaults to True.

    :return: The samples `X` and the labels `y`.

    :raises FileNotFoundError: If the raw `.mat` file does not exist.
    :raises ValueError: If the data and the label variables cannot be detected unambiguously.
    """
    root = Path(root)
    cache_path = root / "cache" / f"{name}.npz"
    if use_cache and cache_path.is_file():
        with np.load(cache_path) as cached:
            X, y = cached["X"], cached["y"]
    else:
        X, y = _read_mat(root / "raw" / f"{name}.mat", name)
        if use_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, X=X.astype(np.float32), y=y.astype(np.int64))
    return torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)), torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64))


def export_csv(name: str, out_dir: Path | str, root: Path | str = DATA_ROOT) -> Path:
    """Export the dataset `name` to a CSV file.

    Useful for inspecting the data or for sharing it with MATLAB users, not for the search phase:
    text files lose precision and are much larger than the raw `.mat` files.

    :param name: The dataset name.
    :param out_dir: The directory to write the CSV file to.
    :param root: The dataset root directory. Defaults to `DATA_ROOT`.

    :return: The path of the written CSV file.
    """
    X, y = load_dataset(name, root=root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    table = np.concatenate([X.numpy(), y.numpy()[:, None]], axis=1)
    header = ",".join([f"f{index}" for index in range(X.shape[1])] + ["label"])
    np.savetxt(path, table, delimiter=",", fmt="%.8g", header=header, comments="")
    return path


def _read_mat(path: Path, name: str):
    """Read a `.mat` file and return `(X, y)` as numpy arrays."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    from scipy.io import loadmat

    raw = loadmat(path)
    variables = {key: np.asarray(value) for key, value in raw.items() if not key.startswith("__")}
    override = DATASET_OVERRIDES.get(name, {})

    x_key = override.get("x") or _detect_data_key(variables)
    X = variables[x_key].astype(np.float64)
    y_key = override.get("y") or _detect_label_key(variables, x_key, X)
    y = _to_class_indices(variables[y_key])

    transpose = override.get("transpose")
    if transpose is None:
        transpose = y.shape[0] == X.shape[1] and y.shape[0] != X.shape[0]
    if transpose:
        X = X.T
    if y.shape[0] != X.shape[0]:
        raise ValueError(
            f"Cannot match the labels of {name!r} to the data matrix: got X{tuple(X.shape)} and y with "
            f"{y.shape[0]} labels. Variables in the file: {_describe(variables)}. "
            f"Add an entry to DATASET_OVERRIDES to pick the right variables."
        )
    return X, y


def _detect_data_key(variables: dict) -> str:
    """The data matrix is the largest 2D numeric array of the file."""
    candidates = [
        key for key, value in variables.items() if value.ndim == 2 and min(value.shape) > 1 and value.dtype.kind in "biuf"
    ]
    if not candidates:
        raise ValueError(f"Cannot find a 2D numeric data matrix, variables in the file: {_describe(variables)}")
    return max(candidates, key=lambda key: variables[key].size)


def _detect_label_key(variables: dict, x_key: str, X: np.ndarray) -> str:
    """The labels are the remaining array whose length matches one axis of the data matrix."""
    candidates = [
        key for key, value in variables.items() if key != x_key and _label_length(value) in tuple(X.shape)
    ]
    if not candidates:
        raise ValueError(
            f"Cannot find the label vector of X{tuple(X.shape)}, variables in the file: {_describe(variables)}"
        )

    def rank(key: str):
        value = variables[key]
        preferred = 0 if key.lower() in {"y", "label", "labels", "class", "classes", "target"} else 1
        return preferred, np.size(value)

    return min(candidates, key=rank)


def _label_length(value: np.ndarray):
    """The number of labels of a candidate array, or None if it cannot hold one label per sample."""
    if value.ndim == 1:
        return value.shape[0]
    if value.ndim == 2:
        if 1 in value.shape:
            return max(value.shape)
        if value.dtype.kind in "USO":
            return value.shape[0]
    return None


def _to_class_indices(value: np.ndarray) -> np.ndarray:
    """Map the raw labels of a `.mat` file to `0, ..., n_classes - 1`."""
    value = np.asarray(value)
    if value.ndim == 1:
        flat = value
    elif 1 in value.shape:
        flat = value.reshape(-1)
    elif value.dtype.kind in "USO":
        flat = np.array(["".join(row) for row in value.astype(str)])
    else:
        flat = value.reshape(-1)
    if flat.dtype.kind in "US":
        _classes, inverse = np.unique(flat, return_inverse=True)
        return inverse.astype(np.int64)
    return flat.astype(np.int64)


def _describe(variables: dict, limit: int = 10) -> str:
    """A short summary of the variables of a `.mat` file, used in error messages."""
    summary = ", ".join(f"{key}{tuple(value.shape)}" for key, value in list(variables.items())[:limit])
    if len(variables) > limit:
        summary += ", ..."
    return summary


if __name__ == "__main__":
    for dataset in available_datasets():
        features, labels = load_dataset(dataset)
        n_classes = int(labels.max().item()) + 1
        print(
            f"{dataset:<20} n_samples={features.shape[0]:>4} "
            f"n_features={features.shape[1]:>6} n_classes={n_classes:>3}"
        )
