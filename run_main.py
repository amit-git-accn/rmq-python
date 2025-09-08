from src.rmq_structures import (
    BlockHybridRMQ,
    SparseTableRMQ,
    FullTableRMQ,
    FischerHuenRMQ,
)
import math
import time
import numpy as np


def warmup_numba():
    dummy_arr = np.random.randint(0, 5, size=5)
    _ = FischerHuenRMQ(dummy_arr)
    _ = FullTableRMQ(dummy_arr, preprocessing_mode="index")
    _ = SparseTableRMQ(dummy_arr, preprocessing_mode="index")
    _ = BlockHybridRMQ(dummy_arr, 2, SparseTableRMQ, SparseTableRMQ, True)


def main():
    """
    warming up numba using tiny arrays to avoid compilation overhead
    during main benchmarking
    """
    t1 = time.perf_counter()
    warmup_numba()
    t2 = time.perf_counter()
    print(f"Numba warmup time (sec): {t2 - t1}")

    n = 20000
    arr = np.random.randint(0, 2000, size=n)

    # preprocessing timings
    b = math.ceil(math.log2(n) / 4)
    t1 = time.perf_counter()
    fischer_huen_rmq = FischerHuenRMQ(arr)

    t2 = time.perf_counter()
    full_rmq = FullTableRMQ(arr, preprocessing_mode="index")

    t3 = time.perf_counter()
    sparse_rmq = SparseTableRMQ(arr, preprocessing_mode="index")

    t4 = time.perf_counter()
    hybrid_rmq = BlockHybridRMQ(arr, b, SparseTableRMQ, SparseTableRMQ, True)
    t5 = time.perf_counter()

    print("Preprocessing times (sec):")
    print(
        (
            f"Fischer-Huen:{t2 - t1}, Full Table: {t3 - t2}, "
            f"Sparse Table:{t4 - t3}, Block Hybrid:{t5 - t4}"
        )
    )

    # Query timings
    t1 = time.perf_counter()
    for i in range(0, n):
        for j in range(i, n):
            _ = fischer_huen_rmq.query_min_value(i, j)
    t2 = time.perf_counter()

    for i in range(0, n):
        for j in range(i, n):
            _ = full_rmq.query_min_value(i, j)
    t3 = time.perf_counter()

    for i in range(0, n):
        for j in range(i, n):
            _ = sparse_rmq.query_min_value(i, j)
    t4 = time.perf_counter()

    for i in range(0, n):
        for j in range(i, n):
            _ = hybrid_rmq.query_min_value(i, j)
    t5 = time.perf_counter()

    print("Query times (sec):")
    print(
        (
            f"Fischer-Huen:{t2 - t1}, Full Table: {t3 - t2}, "
            f"Sparse Table:{t4 - t3}, Block Hybrid:{t5 - t4}"
        )
    )


if __name__ == "__main__":
    main()
