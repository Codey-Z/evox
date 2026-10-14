__all__ = ["FeatureSelectionProblem"]


import torch
import torch.nn.functional as F

from evox.core import Problem


class FeatureSelectionProblem(Problem):
    """The feature selection problem whose fitness is evaluated by a KNN classifier.

    A candidate solution is a vector of length `n_features`. It is mapped to a feature
    subset by thresholding: feature `j` is selected when `x[j] > threshold`.
    The fitness of a subset is a weighted sum of the KNN classification error rate on the
    test set and the fraction of the selected features:

    ```
    fitness = alpha * error_rate + (1 - alpha) * num_selected_features / n_features
    ```

    The problem is minimized. `alpha` is the weight of the error rate and defaults to 0.9,
    so that the classification error dominates the fitness while the feature number acts as
    a tie-breaker for subsets with a similar error rate.

    The KNN evaluation is fully tensorized: the pairwise distances between the
    `pop_size * n_test` query points and the `n_train` training points of all
    `pop_size` feature subsets are computed with batched matrix multiplications,
    followed by a batched top-k search and majority voting. The whole evaluation
    therefore runs on the device of the data (CUDA / MPS / CPU) without any
    Python-level loop over individuals or samples, no host-device synchronization
    and no external library such as `sklearn`.

    :param X_train: The training samples of shape `(n_train, n_features)`.
    :param y_train: The training labels of shape `(n_train,)`.
    :param X_test: The test samples of shape `(n_test, n_features)`.
    :param y_test: The test labels of shape `(n_test,)`.
    :param k: The number of nearest neighbors. Defaults to 1.
    :param threshold: The threshold used to binarize a candidate solution, i.e., the feature `j` is
        selected when `x[j] > threshold`. Defaults to 0.5, which pairs with a search space of `[0, 1]`.
    :param alpha: The weight of the classification error rate, in `[0, 1]`. The fraction of selected
        features is weighted by `1 - alpha`. Defaults to 0.9, i.e., the error rate dominates the fitness.
    :param device: The device to place the data on. Defaults to None, which uses the default device.

    ## Notice
    - The data are cast to `torch.get_default_dtype()` (normally `float32`), which keeps the batched
      evaluation fast on GPU and compatible with the MPS backend.
    - The fitness is minimized. An empty feature subset cannot discriminate samples and is assigned
      the worst possible error rate of 1.0, i.e., a fitness of `alpha`.
    - The labels are remapped to consecutive class indices according to their sorted unique values,
      the original values are kept in `self.classes`.
    - Recommended search space for feature selection algorithms: `lb = torch.zeros(n_features)`,
      `ub = torch.ones(n_features)`.
    """

    def __init__(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        X_test: torch.Tensor,
        y_test: torch.Tensor,
        k: int = 1,
        threshold: float = 0.5,
        alpha: float = 0.9,
        device: torch.device | None = None,
    ):
        """Initialize the `FeatureSelectionProblem`.

        :param X_train: The training samples of shape `(n_train, n_features)`.
        :param y_train: The training labels of shape `(n_train,)`.
        :param X_test: The test samples of shape `(n_test, n_features)`.
        :param y_test: The test labels of shape `(n_test,)`.
        :param k: The number of nearest neighbors. Defaults to 1.
        :param threshold: The threshold used to binarize a candidate solution. Defaults to 0.5.
        :param alpha: The weight of the classification error rate, in `[0, 1]`. Defaults to 0.9.
        :param device: The device to place the data on. Defaults to None, which uses the default device.

        :raises AssertionError: If the shapes of the given data are inconsistent or the parameters are invalid.
        """
        super().__init__()
        device = torch.get_default_device() if device is None else device

        X_train = torch.as_tensor(X_train, device=device).to(dtype=torch.get_default_dtype())
        X_test = torch.as_tensor(X_test, device=device).to(dtype=torch.get_default_dtype())
        y_train = torch.as_tensor(y_train, device=device).reshape(-1)
        y_test = torch.as_tensor(y_test, device=device).reshape(-1)

        assert X_train.ndim == 2 and X_test.ndim == 2, "X_train and X_test must be 2D tensors"
        assert X_train.shape[1] == X_test.shape[1], "X_train and X_test must have the same number of features"
        assert y_train.shape[0] == X_train.shape[0], "y_train must contain one label per training sample"
        assert y_test.shape[0] == X_test.shape[0], "y_test must contain one label per test sample"
        assert X_train.shape[0] > 0 and X_test.shape[0] > 0, "X_train and X_test must not be empty"
        assert k >= 1, "k must be at least 1"
        assert k <= X_train.shape[0], "k must not exceed the number of training samples"
        assert 0.0 <= alpha <= 1.0, "alpha must be within [0, 1]"

        # remap the labels to consecutive class indices shared by the training and the test set
        classes, inverse = torch.unique(torch.cat([y_train, y_test]), return_inverse=True)

        self.classes = classes
        self.y_train = inverse[: X_train.shape[0]].to(dtype=torch.long)
        self.y_test = inverse[X_train.shape[0] :].to(dtype=torch.long)
        self.X_train = X_train
        self.X_test = X_test
        self.num_classes = classes.shape[0]
        self.n_features = X_train.shape[1]
        self.k = int(k)
        self.threshold = float(threshold)
        self.alpha = float(alpha)
        self.device = device

    def evaluate(self, pop: torch.Tensor) -> torch.Tensor:
        """Evaluate the KNN classification error rate of the feature subsets encoded by the population.

        :param pop: The population of shape `(pop_size, n_features)`.

        :return: The fitness of the population of shape `(pop_size,)`, the lower the better.
        """
        assert pop.ndim == 2 and pop.shape[1] == self.n_features, (
            f"Expect the population to have shape (pop_size, {self.n_features}), got {tuple(pop.shape)}"
        )

        # map the candidate solutions to feature masks of shape (pop_size, n_features)
        mask = (pop > self.threshold).to(dtype=self.X_train.dtype)
        num_selected = mask.sum(dim=1)

        # masked squared euclidean distances between all test/train pairs of all subsets,
        # of shape (pop_size, n_test, n_train)
        masked_train = self.X_train.unsqueeze(0) * mask.unsqueeze(1)
        masked_test = self.X_test.unsqueeze(0) * mask.unsqueeze(1)
        cross = torch.bmm(masked_test, masked_train.transpose(1, 2))
        train_sq = (masked_train * masked_train).sum(dim=-1)
        test_sq = (masked_test * masked_test).sum(dim=-1)
        dist = torch.clamp(test_sq.unsqueeze(-1) + train_sq.unsqueeze(1) - 2.0 * cross, min=0.0)

        # majority vote over the k nearest neighbors
        neighbor_index = torch.topk(dist, self.k, dim=-1, largest=False).indices
        neighbor_label = self.y_train[neighbor_index]
        votes = F.one_hot(neighbor_label, self.num_classes).sum(dim=-2)
        prediction = votes.argmax(dim=-1)

        error = (prediction != self.y_test).to(dtype=self.X_train.dtype).mean(dim=1)
        # an empty feature subset cannot discriminate samples, treat it as the worst case
        error = torch.where(num_selected == 0, torch.ones_like(error), error)
        return self.alpha * error + (1.0 - self.alpha) * num_selected / self.n_features
