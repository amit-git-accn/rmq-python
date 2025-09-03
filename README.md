# RMQ Project

This project provides efficient implementations of Range Minimum Query (RMQ) data structures in Python, including:

- **Sparse Table RMQ**: Fast, memory-efficient queries for static arrays.
- **Full Table RMQ**: Precomputes all possible queries for constant-time lookups.
- **Hybrid RMQ**: Combines block-based and summary RMQ structures for flexible performance.

## Features

- Plug-and-play RMQ models via a common interface.
- Numpy-based for fast computation.
- Unit tests included.

## Usage

Install dependencies:
```sh
pip install numpy
```

Run the main benchmarking script:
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
