from src.rmq_structures import BlockHybridRMQ, SparseTableRMQ, FullTableRMQ
import math 
import numpy as np

def main():
  n = 20000 
  arr = np.random.randint(0, 2000, size= n)

  b = math.ceil(math.log2(n))
  hybrid_rmq = BlockHybridRMQ(arr, b, SparseTableRMQ, FullTableRMQ)
  full_rmq = FullTableRMQ(arr, preprocessing_mode = "index")
  sparse_rmq = SparseTableRMQ(arr, preprocessing_mode="index")
  
  for i in range(0, n):
    for j in range(i, n):
      res1 = hybrid_rmq.query_min_value(i, j)

  for i in range(0, n):
    for j in range(i, n):
      res2 = full_rmq.query_min_value(i, j)

  for i in range(0, n):
    for j in range(i, n):
      res1 = sparse_rmq.query_min_value(i, j)
 
if __name__ == '__main__':
  main()