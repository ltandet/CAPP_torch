# Partition and selection

Each dataset uses 100 clients. The training set is divided by a Dirichlet partition controlled by the run seed. Repair clients are then chosen by greedy class-coverage selection with a budget of k = 10.

## CIFAR-10

Alpha values are 0.1, 0.3, 0.5, 0.7, and 1.0 (Table 4). Seeds are 2024, 2025, and 2026.

The CIFAR-10 index files are regenerated deterministically by the provided partition script. The run seed is passed into the Dirichlet draw itself, so the same seed returns the same partition regardless of any other random draws in the process; `--save` writes the per-client indices together with their train/validation cut. The repair set is the greedy coverage selection over a budget of 10 clients; the rule stops once each class reaches the 0.05 coverage threshold, which yields 3-5 clients for the reported CIFAR-10 partitions.

For the availability setting (Table 14), 50 of the 100 clients are available for selection, and the same 50 are used at every selection update; availability is evaluated with `RandomState(seed + 917003)` to keep the schedule fixed per run.

## GTSRB

Alpha values are 0.1, 0.3, 0.5, 0.7, and 1.0. Seeds are 2024, 2025, and 2026. The client partition is a Dirichlet split controlled by the run seed, and the repair clients are the greedy coverage selection with a budget of k = 10.

## CICIoT2023

Alpha values are 0.1, 0.3, 0.5, 0.7, and 1.0. Seeds are 2024, 2025, and 2026. The client partition is a Dirichlet split controlled by the run seed, and the repair clients are the greedy coverage selection with a budget of k = 10.
