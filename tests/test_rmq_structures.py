import unittest
import numpy as np
import math
from src.rmq_structures import (
    SparseTableRMQ,
    FullTableRMQ,
    BlockHybridRMQ,
    FischerHuenRMQ,
)


class TestRMQImplementations(unittest.TestCase):
    def setUp(self):
        self.arr = np.random.randint(0, 200, size=2000)
        self.n = len(self.arr)
        self.sparse_rmq_val = SparseTableRMQ(
            self.arr,
            preprocessing_mode="value",
        )
        self.sparse_rmq_idx = SparseTableRMQ(
            self.arr,
            preprocessing_mode="index",
        )
        self.full_rmq_val = FullTableRMQ(
            self.arr,
            preprocessing_mode="value",
        )
        self.full_rmq_idx = FullTableRMQ(
            self.arr,
            preprocessing_mode="index",
        )

        b = math.ceil(math.log2(self.n) / 4)
        self.hybrid_rmq = BlockHybridRMQ(
            self.arr,
            b,
            SparseTableRMQ,
            SparseTableRMQ,
        )
        self.hybrid_rmq_equiv = BlockHybridRMQ(
            self.arr,
            b,
            SparseTableRMQ,
            SparseTableRMQ,
            True,
        )
        self.fischer_rmq = FischerHuenRMQ(self.arr)

    def test_query_min_val(self):
        """Tests all RMQ implementations for correctness"""
        for i in range(self.n):
            for j in range(i, self.n):
                expected = np.min(self.arr[i : j + 1])
                self.assertEqual(
                    self.sparse_rmq_val.query_min_value(i, j),
                    expected,
                )
                self.assertEqual(
                    self.sparse_rmq_idx.query_min_value(i, j),
                    expected,
                )
                self.assertEqual(
                    self.full_rmq_val.query_min_value(i, j),
                    expected,
                )
                self.assertEqual(
                    self.full_rmq_idx.query_min_value(i, j),
                    expected,
                )
                self.assertEqual(
                    self.hybrid_rmq.query_min_value(i, j),
                    expected,
                )
                self.assertEqual(
                    self.hybrid_rmq_equiv.query_min_value(i, j),
                    expected,
                )
                self.assertEqual(
                    self.fischer_rmq.query_min_value(i, j),
                    expected,
                )

    def test_query_min_index(self):
        for i in range(self.n):
            for j in range(i, self.n):
                expected_idx = i + np.argmin(self.arr[i : j + 1])
                self.assertEqual(
                    self.sparse_rmq_idx.query_min_index(i, j),
                    expected_idx,
                )
                self.assertEqual(
                    self.full_rmq_idx.query_min_index(i, j),
                    expected_idx,
                )

    def test_query_min_index_and_value(self):
        for i in range(self.n):
            for j in range(i, self.n):
                expected_idx = i + np.argmin(self.arr[i : j + 1])
                expected_val = np.min(self.arr[i : j + 1])
                idx, val = self.sparse_rmq_idx.query_min_index_and_value(i, j)
                self.assertEqual(idx, expected_idx)
                self.assertEqual(val, expected_val)
                idx, val = self.full_rmq_idx.query_min_index_and_value(i, j)
                self.assertEqual(idx, expected_idx)
                self.assertEqual(val, expected_val)

    def test_invalid_indices(self):
        with self.assertRaises(IndexError):
            self.sparse_rmq_val.query_min_value(3, 2)
        with self.assertRaises(IndexError):
            self.sparse_rmq_idx.query_min_value(5, 0)
        with self.assertRaises(IndexError):
            self.full_rmq_val.query_min_value(5, 0)
        with self.assertRaises(IndexError):
            self.full_rmq_idx.query_min_value(4, 1)
        with self.assertRaises(IndexError):
            self.hybrid_rmq.query_min_value(5, 0)
        with self.assertRaises(IndexError):
            self.hybrid_rmq_equiv.query_min_value(5, 0)
        with self.assertRaises(IndexError):
            self.fischer_rmq.query_min_value(5, 0)

    def test_block_equivalence(self):
        # Check that equivalent blocks yield the same RMQ instance.
        # This ensures block equivalence is correctly handled.
        arr = np.tile([1, 2, 3, 4], 5)
        block_rmq_equiv = BlockHybridRMQ(arr, 4, SparseTableRMQ, SparseTableRMQ, True)
        sigs = block_rmq_equiv.block_signatures
        # All blocks should have the same signature
        self.assertTrue(all(s == sigs[0] for s in sigs))

    def test_edge_cases(self):
        # Single ELement
        arr = np.array([42])
        sparse_rmq = SparseTableRMQ(arr)
        full_rmq = FullTableRMQ(arr)
        self.assertEqual(sparse_rmq.query_min_value(0, 0), 42)
        self.assertEqual(full_rmq.query_min_value(0, 0), 42)
        self.assertEqual(sparse_rmq.query_min_index(0, 0), 0)
        self.assertEqual(full_rmq.query_min_index(0, 0), 0)

        # All equal
        arr = np.full(10, 7)
        sparse_rmq = SparseTableRMQ(arr)
        sparse_rmq_idx = SparseTableRMQ(arr, preprocessing_mode="index")
        full_rmq = FullTableRMQ(arr)
        full_rmq_idx = FullTableRMQ(arr, preprocessing_mode="index")
        hybrid_rmq = BlockHybridRMQ(arr, 2, FullTableRMQ, FullTableRMQ)
        hybrid_rmq_equiv = BlockHybridRMQ(arr, 2, FullTableRMQ, FullTableRMQ, True)
        fischer_rmq = FischerHuenRMQ(arr)
        self.assertEqual(sparse_rmq.query_min_value(0, 9), 7)
        self.assertEqual(sparse_rmq_idx.query_min_value(0, 9), 7)
        self.assertEqual(sparse_rmq_idx.query_min_index(0, 9), 0)
        self.assertEqual(full_rmq.query_min_value(0, 9), 7)
        self.assertEqual(full_rmq_idx.query_min_value(0, 9), 7)
        self.assertEqual(full_rmq_idx.query_min_index(0, 9), 0)
        self.assertEqual(hybrid_rmq.query_min_value(0, 9), 7)
        self.assertEqual(hybrid_rmq_equiv.query_min_value(0, 9), 7)
        self.assertEqual(fischer_rmq.query_min_value(0, 9), 7)


if __name__ == "__main__":
    unittest.main()
