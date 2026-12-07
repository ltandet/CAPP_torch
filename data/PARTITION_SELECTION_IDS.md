# Partition and selection

Each dataset uses 100 clients. The training set is divided by a Dirichlet partition controlled by the run seed. Repair clients are then chosen by greedy class-coverage selection with k = 10.

## CIFAR-10

Alpha values are 0.1, 0.3, and 0.5. Seeds are 2024, 2025, and 2026.

The CIFAR-10 index files are regenerated deterministically by the provided partition script. The script seeds NumPy with the run seed and then draws the Dirichlet partition. The repair set is the greedy coverage selection of 10 clients.

For the availability setting, the online schedule uses `RandomState(seed + 917003)`. Each round, 50 of the 100 clients are online, and the 50 are redrawn every round.

## GTSRB

Alpha values are 0.1, 0.3, and 0.5. Seeds are 2024, 2025, and 2026. The client partition is a Dirichlet split controlled by the run seed, and the repair clients are the greedy coverage selection with k = 10.

## CICIoT2023

Alpha values are 0.1, 0.3, and 0.5. Seeds are 2024, 2025, and 2026. The client partition is a Dirichlet split controlled by the run seed, and the repair clients are the greedy coverage selection with k = 10.
