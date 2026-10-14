__all__ = ["KnnCVProblem"]


import torch

from evox.core import Problem


class KnnCVProblem(Problem):
    """The mean fitness of a set of feature selection problems, one per inner cross-validation fold.

    A subset has to be scored without touching the held-out fold of the outer split, otherwise the
    search would simply overfit it. This wrapper takes one `FeatureSelectionProblem` per inner fold
    of the training part, evaluates all of them on the same population and averages their fitness,
    which keeps the interface of a single `Problem` for the algorithms and the workflow.

    The inner folds are evaluated one after another, so the peak memory of an evaluation stays the
    same as for a single fold.

    :param problems: The problems of the inner folds, all exposing the same number of objectives.
    """

    def __init__(self, problems: list[Problem]):
        """Initialize the `KnnCVProblem`.

        :param problems: The problems of the inner folds.

        :raises AssertionError: If no problem is given.
        """
        super().__init__()
        assert len(problems) > 0, "Expect at least one inner fold"
        self.problems = torch.nn.ModuleList(problems)
        self.n_objs = problems[0].n_objs

    def evaluate(self, pop: torch.Tensor) -> torch.Tensor:
        """Evaluate the population on every inner fold and average the fitness.

        :param pop: The population of shape `(pop_size, n_features)`.

        :return: The mean fitness over the inner folds, of shape `(pop_size,)` for a single
            objective or `(pop_size, n_objs)` for several objectives.
        """
        fitness = torch.stack([problem.evaluate(pop) for problem in self.problems], dim=0)
        return fitness.mean(dim=0)
