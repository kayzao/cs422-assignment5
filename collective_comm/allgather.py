"""AllGather takes one contiguous CPU block per rank and returns rank-ordered rows."""

from collections.abc import Callable

import torch
import torch.distributed as dist
from torch import Tensor


def _exchange(
    outgoing: Tensor, incoming: Tensor, destination: int, source: int
) -> None:
    # Post both operations before waiting, so peers can exchange large messages.
    receive = dist.irecv(incoming, src=source)
    send = dist.isend(outgoing, dst=destination)
    receive.wait()
    send.wait()  # The next round may now reuse the outgoing data.


def ring_allgather(local_block: Tensor) -> Tensor:
    """Forward one source block clockwise per round."""
    rank = dist.get_rank()
    ranks = dist.get_world_size()
    result = local_block.new_empty((ranks, local_block.numel()))
    result[rank].copy_(local_block)

    next_rank = (rank + 1) % ranks
    previous_rank = (rank - 1) % ranks
    for step in range(ranks - 1):
        # Send the block received last round, or our own block in round zero.
        outgoing_rank = (rank - step) % ranks
        incoming_rank = (rank - step - 1) % ranks
        _exchange(result[outgoing_rank], result[incoming_rank], next_rank, previous_rank)

    return result


def _round_count(ranks: int) -> int:
    if ranks < 1 or (ranks & (ranks - 1)):
        raise ValueError("Recursive doubling and Swing need a power-of-two rank count.")
    return ranks.bit_length() - 1


def recursive_doubling_allgather(local_block: Tensor) -> Tensor:
    """Halve the XOR distance and double the number of blocks each round."""
    ranks = dist.get_world_size()
    rounds = _round_count(ranks)
    # The large XOR mask goes first, as in the course's halving/doubling variant.
    partners = [
        tuple(rank ^ (1 << bit) for rank in range(ranks))
        for bit in reversed(range(rounds))
    ]
    return _exchange_growing_prefixes(local_block, dist.get_rank(), ranks, partners)


def swing_allgather(local_block: Tensor) -> Tensor:
    """Exchange with Swing's alternating ring partners in AllGather order."""
    ranks = dist.get_world_size()
    rounds = _round_count(ranks)
    offsets = []
    offset = 0
    for step in range(rounds):
        offset += (-2) ** step
        offsets.append(offset)

    # AllGather visits the reduce-scatter offsets in reverse order.
    partners = [
        tuple(
            (rank + offset if rank % 2 == 0 else rank - offset) % ranks
            for rank in range(ranks)
        )
        for offset in reversed(offsets)
    ]
    return _exchange_growing_prefixes(local_block, dist.get_rank(), ranks, partners)


def _exchange_growing_prefixes(
    local_block: Tensor,
    rank: int,
    ranks: int,
    partners_by_round: list[tuple[int, ...]],
) -> Tensor:
    # Appending each peer's data keeps the next outgoing prefix contiguous.
    blocks = local_block.new_empty((ranks, local_block.numel()))
    blocks[0].copy_(local_block)
    held = 1
    for partners in partners_by_round:
        peer = partners[rank]
        _exchange(blocks[:held], blocks[held : 2 * held], peer, peer)
        held *= 2

    if ranks == 1:
        return blocks

    # A rank's prefix after a round is its earlier prefix followed by its
    # peer's earlier prefix. Expand those two prefixes backwards to find
    # the original rank of every row without sending block IDs.
    origins = [rank]
    for partners in reversed(partners_by_round):
        origins = [origin for owner in origins for origin in (owner, partners[owner])]

    output = torch.empty_like(blocks)
    output.index_copy_(0, torch.tensor(origins, dtype=torch.long), blocks)
    return output


def allgather_algorithms(ranks: int) -> dict[str, Callable[[Tensor], Tensor]]:
    """Return the available algorithms in benchmark order."""
    algorithms = {"ring": ring_allgather}
    if ranks > 0 and (ranks & (ranks - 1)) == 0:
        algorithms["recursive-doubling"] = recursive_doubling_allgather
        algorithms["swing"] = swing_allgather
    return algorithms
