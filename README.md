# CS 422 Assignment 5 · Collective Communication

Five CPU collective algorithms implemented with PyTorch and Gloo. The algorithms use
nonblocking point-to-point sends and receives, followed by waits.

| Collective | Algorithm | Communication pattern |
| --- | --- | --- |
| AllGather | Ring | Forward one block clockwise in each of `p - 1` rounds. |
| AllGather | Recursive doubling | Exchange growing prefixes with XOR partners using descending masks. |
| AllGather | Swing | Exchange growing prefixes using the reverse sequence of signed ring offsets. |
| Broadcast | Binary tree | Receive from a parent and send to the left child before the right child. |
| Broadcast | Binomial tree | Let informed ranks seed new subtrees each step so the informed group doubles. |

AllGather returns a tensor with a row for each source rank. Broadcast fills a
buffer in place and accepts any rank as the root. Ring and both broadcasts work
with arbitrary rank counts. Recursive doubling and Swing require powers of two.
The two doubling algorithms receive directly into a contiguous buffer in arrival
order and reorder the rows once before returning.

## Setup

Create a virtual environment with Python 3.10 and install the pinned dependencies.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements file selects compatible package versions for the active Python.

## Verify correctness

Run the correctness suite from the repository root. It checks byte-for-byte
payloads at every rank, with three block sizes and broadcasts rooted at both the
first and last rank. The three-rank run exercises Ring and both broadcasts.

```sh
for ranks in 1 2 3 4 8; do
  OMP_NUM_THREADS=1 python -m torch.distributed.run \
    --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
    --nproc-per-node="$ranks" -m collective_comm.verify
done
```

If Gloo cannot resolve the local hostname, set `GLOO_SOCKET_IFNAME=lo0` on macOS
or `GLOO_SOCKET_IFNAME=lo` on Linux before running the suite. The benchmark
launcher sets this loopback interface automatically.

## Run the benchmark and plots

```sh
python benchmark.py
python plot_results.py
```

The defaults run all five algorithms with 2, 4, and 8 ranks at 1 MiB and sweep
1 KiB through 8 MiB at eight ranks. AllGather size means the total gathered data.
Each rank starts with `message_bytes / ranks` bytes. Broadcast size means the
root's payload.

Each case first runs a correctness check, then five warm-up iterations and
20 timed trials. Ranks synchronize before the timer starts. Timing includes the
collective's communication and local copies, including any final reordering.
The launcher, input generation, validation, and timing collection run outside the
timer. The plots take the slowest rank's elapsed time per trial and then plot the
median across trials. Runs use one CPU thread per rank and communicate over
loopback on one machine.

The benchmark writes `results/timings.csv` with elapsed nanoseconds for each
rank and trial, plus `results/run.json` with the settings. The plot command
reads those files and writes four PNGs, one for each combination of collective
and horizontal axis. The following commands run a smaller experiment in a separate directory.

```sh
python benchmark.py --ranks 2 4 --sizes-kib 1 4 16 --fixed-kib 16 \
  --warmups 1 --trials 3 --output quick-results
python plot_results.py --results quick-results
```
