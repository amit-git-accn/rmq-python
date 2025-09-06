import unittest
import numpy as np
import math
from src.rmq_structures import SparseTableRMQ, FullTableRMQ, BlockHybridRMQ

class TestRMQImplementations(unittest.TestCase):
  def setUp(self):
    self.arr = np.random.randint(0, 200,size = 2000)
    self.n = len(self.arr)
    self.sparse_rmq_val = SparseTableRMQ(self.arr, preprocessing_mode="value")
    self.sparse_rmq_idx = SparseTableRMQ(self.arr, preprocessing_mode="index")
    self.full_rmq_val = FullTableRMQ(self.arr, preprocessing_mode="value")
    self.full_rmq_idx = FullTableRMQ(self.arr, preprocessing_mode="index")

    b = math.ceil(math.log2(self.n))
    self.hybrid_rmq = BlockHybridRMQ(self.arr, b, SparseTableRMQ, FullTableRMQ)

  def test_query_min_val(self):
    ''' Tests all RMQ implementations for correctness '''
    for i in range(self.n):
      for j in range(i, self.n):
        expected = np.min(self.arr[i:j+1])
        self.assertEqual(self.sparse_rmq_val.query_min_value(i, j), expected)
        self.assertEqual(self.full_rmq_val.query_min_value(i, j), expected)
        self.assertEqual(self.hybrid_rmq.query_min_value(i, j), expected)

  def test_query_min_index(self):
    for i in range(self.n):
      for j in range(i, self.n):
        expected_idx = i + np.argmin(self.arr[i:j+1])
        self.assertEqual(self.sparse_rmq_idx.query_min_index(i, j), expected_idx)
        self.assertEqual(self.full_rmq_idx.query_min_index(i, j), expected_idx)

  def test_query_min_index_and_value(self):
    for i in range(self.n):
      for j in range(i, self.n):
        expected_idx = i + np.argmin(self.arr[i:j+1])
        expected_val = np.min(self.arr[i:j+1])
        idx, val = self.sparse_rmq_idx.query_min_index_and_value(i, j)
        self.assertEqual(idx, expected_idx)
        self.assertEqual(val, expected_val)
        idx, val = self.full_rmq_idx.query_min_index_and_value(i, j)
        self.assertEqual(idx, expected_idx)
        self.assertEqual(val, expected_val)

  def test_edge_cases(self):
    arr = np.array([42])
    sparse_rmq = SparseTableRMQ(arr)
    full_rmq = FullTableRMQ(arr)
    self.assertEqual(sparse_rmq.query_min_value(0, 0), 42)
    self.assertEqual(full_rmq.query_min_value(0, 0), 42)
    self.assertEqual(sparse_rmq.query_min_index(0, 0), 0)
    self.assertEqual(full_rmq.query_min_index(0, 0), 0)

  def test_invalid_indices(self):
    with self.assertRaises(IndexError):
      self.sparse_rmq_val.query_min_value(3, 2)
    with self.assertRaises(IndexError):
      self.full_rmq_idx.query_min_value(4, 1)
    with self.assertRaises(IndexError):
      self.hybrid_rmq.query_min_value(5, 0)

if __name__ == '__main__':
  unittest.main()