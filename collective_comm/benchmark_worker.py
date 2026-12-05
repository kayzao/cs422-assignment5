"""Run one rank count, checking each case before recording local timings."""

import argparse
import csv
from collections.abc import Callable
from datetime import timedelta
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.distributed as dist
from torch import Tensor

from .allgather import allgather_algorithms
from .broadcast import BROADCAST_ALGORITHMS
from .verify import check_allgather, check_broadcast, payload


def _measure(
    operation: Callable[[], Tensor | None], warmups: int, trials: int
) -> list[tuple[int, int, int]]:
    for _ in range(warmups):
        operation()

    local_times = []
    for _ in range(trials):
        # Align the start without charging the barrier to the collective.
        dist.barrier()
        start = perf_counter_ns()
        result = operation()
        local_times.append(perf_counter_ns() - start)
        del result

    # Gather timing records after all timed trials have finished.
    times = torch.tensor(local_times, dtype=torch.int64)
    by_rank = None
    if dist.get_rank() == 0:
        by_rank = [torch.empty_like(times) for _ in range(dist.get_world_size())]
    dist.gather(times, gather_list=by_rank, dst=0)
    if by_rank is None:
        return []

    return [
        (trial, rank, elapsed_ns)
        for rank, samples in enumerate(by_rank)
        for trial, elapsed_ns in enumerate(samples.tolist(), start=1)
    ]


def _run_cases(args: argparse.Namespace) -> None:
    rank = dist.get_rank()
    ranks = dist.get_world_size()
    rows = []
    for message_bytes in args.message_bytes:
        # The lecture defines the AllGather message size as the total output.
        block_bytes = message_bytes // ranks
        block = payload(rank, block_bytes)
        for name, gather in allgather_algorithms(ranks).items():
            case = f"{name}, {message_bytes} total bytes, {ranks} ranks"
            check_allgather(gather(block), block_bytes, case)
            for trial, worker, elapsed in _measure(
                partial(gather, block), args.warmups, args.trials
            ):
                rows.append(("allgather", name, ranks, message_bytes, trial, worker, elapsed))

        for name, broadcast in BROADCAST_ALGORITHMS.items():
            # Check fresh receivers before reusing the buffers across trials.
            if rank == 0:
                buffer = payload(rank, message_bytes)
            else:
                buffer = torch.zeros(message_bytes, dtype=torch.uint8)
            broadcast(buffer)
            case = f"{name}, {message_bytes} bytes, {ranks} ranks"
            check_broadcast(buffer, root=0, case=case)
            for trial, worker, elapsed in _measure(
                partial(broadcast, buffer), args.warmups, args.trials
            ):
                rows.append(("broadcast", name, ranks, message_bytes, trial, worker, elapsed))

    if rank == 0:
        with args.csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(
                ("collective", "algorithm", "ranks", "message_bytes", "trial", "rank", "elapsed_ns")
            )
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--message-bytes", required=True, type=int, nargs="+")
    parser.add_argument("--warmups", required=True, type=int)
    parser.add_argument("--trials", required=True, type=int)
    args = parser.parse_args()

    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        _run_cases(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
