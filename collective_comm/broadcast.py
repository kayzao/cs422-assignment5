"""Broadcast fills a contiguous CPU buffer in place on every non-root rank."""

import torch.distributed as dist
from torch import Tensor


def _relative_rank(root: int) -> tuple[int, int]:
    ranks = dist.get_world_size()
    if not 0 <= root < ranks:
        raise ValueError(f"Broadcast root must be between 0 and {ranks - 1}.")
    return (dist.get_rank() - root) % ranks, ranks


def binary_tree_broadcast(buffer: Tensor, root: int = 0) -> None:
    """Forward along a binary tree, sending to the left child first."""
    rank, ranks = _relative_rank(root)

    # Virtual rank 0 is the root. Translate tree edges back to real ranks.
    if rank > 0:
        parent = (rank - 1) // 2
        dist.irecv(buffer, src=(parent + root) % ranks).wait()

    left_child = 2 * rank + 1
    for child in range(left_child, min(left_child + 2, ranks)):
        # Finish the left send before starting the right send, as in the lecture.
        dist.isend(buffer, dst=(child + root) % ranks).wait()


def binomial_tree_broadcast(buffer: Tensor, root: int = 0) -> None:
    """Let informed ranks start a new subtree at each doubling step."""
    rank, ranks = _relative_rank(root)

    span = 1
    while span < ranks:
        # The informed prefix sends to the next prefix. A newly informed
        # rank starts forwarding on the following step.
        if rank < span:
            child = rank + span
            if child < ranks:
                dist.isend(buffer, dst=(child + root) % ranks).wait()
        elif rank < 2 * span:
            parent = rank - span
            dist.irecv(buffer, src=(parent + root) % ranks).wait()
        span *= 2


BROADCAST_ALGORITHMS = {
    "binary-tree": binary_tree_broadcast,
    "binomial-tree": binomial_tree_broadcast,
}
