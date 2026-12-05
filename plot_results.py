"""Generate four completion-time plots from the benchmark's per-rank timings."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SERIES = {
    "allgather": (
        ("ring", "Ring", "#2166ac", "o", "-"),
        ("recursive-doubling", "Recursive doubling", "#b34d00", "s", "--"),
        ("swing", "Swing", "#147d5d", "^", "-."),
    ),
    "broadcast": (
        ("binary-tree", "Binary tree", "#2166ac", "o", "-"),
        ("binomial-tree", "Binomial tree", "#b34d00", "s", "--"),
    ),
}
TITLES = {"allgather": "AllGather", "broadcast": "Broadcast"}


def _completion_medians(path: Path) -> dict[tuple[str, str, int, int], float]:
    slowest_by_trial = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            case = (
                row["collective"], row["algorithm"], int(row["ranks"]), int(row["message_bytes"])
            )
            trial = (*case, int(row["trial"]))
            elapsed = int(row["elapsed_ns"])
            slowest_by_trial[trial] = max(slowest_by_trial.get(trial, 0), elapsed)

    # Reduce by rank first, then by trial. The slowest rank can change between trials.
    samples_by_case = defaultdict(list)
    for (collective, algorithm, ranks, size, _), elapsed in slowest_by_trial.items():
        samples_by_case[collective, algorithm, ranks, size].append(elapsed)
    return {case: median(samples) / 1_000_000 for case, samples in samples_by_case.items()}


def _size_label(size: int) -> str:
    if size % (1024 * 1024) == 0:
        return f"{size // (1024 * 1024)} MiB"
    return f"{size // 1024} KiB"


def _plot(
    directory: Path,
    collective: str,
    medians: dict[tuple[str, str, int, int], float],
    cases: list[tuple[int, int]],
    axis: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    if axis == "size":
        values = [size for _, size in cases]
        ax.set_xscale("log", base=2)
        ax.set_xticks(values, [_size_label(value) for value in values])
        label = "Total gathered data" if collective == "allgather" else "Broadcast payload"
        ax.set_xlabel(label)
        ax.set_title(f"{TITLES[collective]} by message size · {cases[0][0]} ranks", loc="left")
    else:
        values = [ranks for ranks, _ in cases]
        ax.set_xticks(values)
        ax.set_xlabel("Ranks")
        size = _size_label(cases[0][1])
        ax.set_title(f"{TITLES[collective]} by rank count · {size}", loc="left")

    for algorithm, label, color, marker, linestyle in SERIES[collective]:
        times = [medians[collective, algorithm, ranks, size] for ranks, size in cases]
        ax.plot(
            values,
            times,
            label=label,
            color=color,
            marker=marker,
            linestyle=linestyle,
            markerfacecolor=color if linestyle == "-" else "none",
            linewidth=2,
        )

    ax.set_ylabel("Median completion time (ms)")
    ax.set_yscale("log")
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="both", alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(directory / f"{collective}-by-{axis}.png", dpi=190)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    directory = args.results

    settings = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    medians = _completion_medians(directory / "timings.csv")
    size_cases = [(settings["size_sweep_ranks"], size) for size in settings["size_sweep_bytes"]]
    rank_cases = [(ranks, settings["fixed_message_bytes"]) for ranks in settings["ranks"]]
    for collective in SERIES:
        _plot(directory, collective, medians, size_cases, "size")
        _plot(directory, collective, medians, rank_cases, "ranks")
    print(f"Saved four plots to {directory}")


if __name__ == "__main__":
    main()
