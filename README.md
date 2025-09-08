# RMQ Project

This project provides efficient implementations of Range Minimum Query (RMQ) data structures in Python, including:

- **Sparse Table RMQ**: Fast, memory-efficient queries for static arrays.
- **Full Table RMQ**: Precomputes all possible queries for constant-time lookups.
- **Block Hybrid RMQ**: Combines block-based and summary RMQ structures for flexible performance.
- **Fischer-Huen RMQ** : Combine Block Hybrid structure with block equivalence test to give an algorithm with O(N) preprocessing time and O(1) query time.

## Features

- Plug-and-play RMQ models via a common interface.
- Numpy-based for fast computation.
- Unit tests included.

## Usage

Install dependencies:
```sh
pip install -r requirements.txt
```

Run the main benchmarking and usage example script:
```sh
python run_main.py
```

Run unit tests:
```sh
python -m unittest tests/test_rmq_structures.py
```

## Project Structure

- [`src/rmq_structures.py`](src/rmq_structures.py): RMQ data structure implementations.
- [`run_main.py`](run_main.py): Benchmarking and example usage.
- [`tests/test_rmq_structures.py`](tests/test_rmq_structures.py): Unit tests.

## Some remarks on performance of various RMQ structures 

## Performance Remarks on RMQ Structures

While the theoretical preprocessing times for RMQ structures are well established—O(N log N) for the Sparse Table and O(N) for the Fischer-Huen algorithm—practical performance in Python may differ significantly. In particular, the Python implementation of Fischer-Huen RMQ is considerably slower than the Sparse Table RMQ.

This discrepancy is primarily due to the use of vectorized operations in the Sparse Table implementation, leveraging NumPy for efficient computation. In contrast, key components of the Fischer-Huen algorithm, such as the calculation of Cartesian signatures for blocks and the preprocessing of the Full Lookup Table, inherently require sequential processing and cannot be easily vectorized. As a result, these steps rely on slower Python for-loops.

For applications where preprocessing speed is critical, users should be aware of these limitations in the Python implementation. It is expected that C++ implementations, which can take full advantage of low-level optimizations and parallelism, will demonstrate performance much closer to the theoretical bounds, particularly for the Fischer-Huen.
