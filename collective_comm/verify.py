"""Independent payload checks and a small torchrun correctness suite."""

from datetime import timedelta

import torch
import torch.distributed as dist
from torch import Tensor

from .allgather import allgather_algorithms
from .broadcast import BROADCAST_ALGORITHMS


def payload(source_rank: int, size: int) -> Tensor:
    """Generate reproducible bytes for a source without communicating."""
    generator = torch.Generator().manual_seed(source_rank)
    return torch.randint(0, 256, (size,), dtype=torch.uint8, generator=generator)


def _assert_every_rank(matches: bool, case: str) -> None:
    # Share the verdict so all workers stop together on a mismatch.
    passed = torch.tensor(int(matches), dtype=torch.int32)
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)
    if not passed.item():
        location = f"rank {dist.get_rank()}" if not matches else "another rank"
        raise RuntimeError(f"{case}: incorrect result on {location}")


def check_allgather(result: Tensor, block_bytes: int, case: str) -> None:
    ranks = dist.get_world_size()
    matches = result.shape == (ranks, block_bytes) and result.dtype == torch.uint8
    if matches:
        matches = all(
            torch.equal(result[source], payload(source, block_bytes))
            for source in range(ranks)
        )
    _assert_every_rank(matches, case)


def check_broadcast(buffer: Tensor, root: int, case: str) -> None:
    _assert_every_rank(torch.equal(buffer, payload(root, buffer.numel())), case)


def main() -> None:
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        ranks = dist.get_world_size()
        rank = dist.get_rank()
        gather_algorithms = allgather_algorithms(ranks)
        for block_bytes in (1, 17, 1024):
            block = payload(rank, block_bytes)
            for name, gather in gather_algorithms.items():
                check_allgather(gather(block), block_bytes, name)

        for root in sorted({0, ranks - 1}):
            for message_bytes in (1, 17, 1024):
                for name, broadcast in BROADCAST_ALGORITHMS.items():
                    if rank == root:
                        buffer = payload(root, message_bytes)
                    else:
                        buffer = torch.zeros(message_bytes, dtype=torch.uint8)
                    broadcast(buffer, root)
                    check_broadcast(buffer, root, f"{name}, root {root}")

        if rank == 0:
            names = ", ".join([*gather_algorithms, *BROADCAST_ALGORITHMS])
            print(f"{ranks} ranks passed: {names}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
