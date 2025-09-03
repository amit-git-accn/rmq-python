import unittest
import numpy as np
from src.rmq_structures import SparseTableRMQ, FullTableRMQ, HybridRMQ

class TestRMQImplementations(unittest.TestCase):
  def setUp(self):
    self.arr = np.array([5, 2, 4, 7, 1, 3, 6, 0])
    self.n = len(self.arr)
    self.sparse_rmq = SparseTableRMQ(self.arr)
    self.full_rmq = FullTableRMQ(self.arr)
    b = 2
    self.hybrid_rmq = HybridRMQ(self.arr, b, SparseTableRMQ, FullTableRMQ)

  def test_query_min_val(self):
    ''' Tests all RMQ implementations for correctness '''
    for i in range(self.n):
      for j in range(i, self.n):
        expected = np.min(self.arr[i:j+1])
        self.assertEqual(self.sparse_rmq.query_min_val(i, j), expected)
        self.assertEqual(self.full_rmq.query_min_val(i, j), expected)
        self.assertEqual(self.hybrid_rmq.query_min_val(i, j), expected)

  def test_invalid_indices(self):
    with self.assertRaises(IndexError):
      self.sparse_rmq.query_min_val(3, 2)
    with self.assertRaises(IndexError):
      self.full_rmq.query_min_val(4, 1)
    with self.assertRaises(IndexError):
      self.hybrid_rmq.query_min_val(5, 0)

if __name__ == '__main__':
  unittest.main()