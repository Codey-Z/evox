"""Run the feature selection experiments on the benchmark suite.

Every run draws its own random partition of the dataset (`--n-runs` partitions, seeded with
`--base-seed + run`) and applies an outer `--n-folds` cross-validation on it. The fitness comes
from an inner `--inner-folds` cross-validation of the training part only, so the held-out fold is
used exactly once, to score the subset returned by the search. Drawing a new partition per run is
what makes the reported mean and standard deviation cover the variance of the split itself.

Examples:
    python examples/feature_selection/run.py --datasets colon,ALLAML --algorithm fspso
    python examples/feature_selection/run.py --algorithm nsga2 --n-objs 2 --n-runs 10
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from algorithms import ALGO_REGISTRY
from data import DATA_ROOT, available_datasets, load_dataset
from experiment import run_once
from splits import fold_fingerprint, make_folds


CSV_FIELDS = [
    "dataset",
    "algorithm",
    "n_objs",
    "run",
    "ea_run",
    "fold",
    "split_seed",
    "split_fingerprint",
    "inner_fingerprint",
    "n_samples",
    "n_train",
    "n_test",
    "n_features",
    "n_classes",
    "k",
    "pop_size",
    "max_steps",
    "inner_folds",
    "n_solutions",
    "n_selected",
    "selected_ratio",
    "cv_error",
    "test_error",
    "test_accuracy",
    "elapsed_s",
]


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description="Feature selection with EvoX")
    parser.add_argument("--datasets", default="all", help="comma separated dataset names, or `all`")
    parser.add_argument("--algorithm", default="fspso", choices=sorted(ALGO_REGISTRY))
    parser.add_argument("--n-objs", type=int, default=1, choices=(1, 2), help="1 for a weighted sum, 2 for a pareto search")
    parser.add_argument("--pop-size", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=100, help="number of generations, the first one included")
    parser.add_argument("--k", type=int, default=1, help="number of nearest neighbors")
    parser.add_argument("--n-folds", type=int, default=5, help="folds of the outer cross-validation")
    parser.add_argument("--inner-folds", type=int, default=5, help="folds of the inner cross-validation")
    parser.add_argument("--n-runs", type=int, default=10, help="number of independent random partitions")
    parser.add_argument("--ea-runs", type=int, default=1, help="algorithm repetitions on the same partition")
    parser.add_argument("--base-seed", type=int, default=0, help="the partition of run `i` is seeded with `base-seed + i`")
    parser.add_argument("--data-root", default=str(DATA_ROOT))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--device", default="auto", help="`auto`, `cpu`, `cuda` or `mps`")
    parser.add_argument("--no-stratify", action="store_true", help="disable the stratified outer split")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def pick_device(name: str) -> torch.device:
    """Resolve the requested device, preferring a GPU when `auto` is given."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    """Run `datasets x partitions x folds` experiments and write the metrics to the output directory."""
    args = parse_args()
    device = pick_device(args.device)
    datasets = available_datasets(args.data_root) if args.datasets == "all" else args.datasets.split(",")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"summary_{args.algorithm}.csv"
    print(
        f"algorithm={args.algorithm}, n_objs={args.n_objs}, device={device}, datasets={len(datasets)}, "
        f"partitions={args.n_runs}, outer_folds={args.n_folds}, inner_folds={args.inner_folds}"
    )

    results = []
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for dataset in datasets:
            X, y = load_dataset(dataset, root=args.data_root)
            X = X.to(device=device)
            y = y.to(device=device)
            for run in range(args.n_runs):
                # every run draws its own partition, the run seed keeps it reproducible afterwards
                split_seed = args.base_seed + run
                rng = torch.Generator().manual_seed(split_seed)
                folds = make_folds(y, args.n_folds, rng=rng, stratify=not args.no_stratify)
                fingerprint = fold_fingerprint(folds)
                for fold, (train_index, test_index) in enumerate(folds):
                    for ea_run in range(args.ea_runs):
                        # only the algorithm draws from the global generator, the splits use `rng`
                        torch.manual_seed(args.base_seed * 1000000 + run * 10000 + fold * 100 + ea_run)
                        result = run_once(
                            dataset=dataset,
                            X=X,
                            y=y,
                            train_index=train_index,
                            test_index=test_index,
                            algorithm_name=args.algorithm,
                            n_objs=args.n_objs,
                            pop_size=args.pop_size,
                            max_steps=args.max_steps,
                            k=args.k,
                            inner_folds=args.inner_folds,
                            rng=rng,
                            device=device,
                            run=run,
                            ea_run=ea_run,
                            fold=fold,
                            split_seed=split_seed,
                            split_fingerprint=fingerprint,
                            verbose=not args.quiet,
                        )
                        results.append(result)
                        writer.writerow(result)
                        handle.flush()
                        json_path = out_dir / f"{dataset}_{args.algorithm}_run{run:02d}_fold{fold}_ea{ea_run}.json"
                        json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\nresults written to {out_dir}")
    for dataset in datasets:
        errors = [result["test_error"] for result in results if result["dataset"] == dataset]
        if errors:
            mean = sum(errors) / len(errors)
            std = (sum((error - mean) ** 2 for error in errors) / len(errors)) ** 0.5
            print(f"{dataset:<20} n={len(errors):>3} test_error={mean:.4f} +- {std:.4f}")


if __name__ == "__main__":
    main()
