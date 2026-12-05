# Assignment 5 for CS422

Implemented using pytorch gloo backend with isend, irecv and wait functions (or
using MPI directly as a C program with corresponding functions for send and recv). Tested across varying number of processes/ranks, and message sizes


- AllGather: Ring, Recursive doubling (halving/doubling), and Swing.
- Broadcast: Binary tree, and Binomial tree