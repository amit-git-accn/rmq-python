from src.rmq_structures import HybridRMQ, SparseTableRMQ, FullTableRMQ
import math 
import time 
import numpy as np

def main():
  n = 20000 
  arr = np.random.randint(0, 2000, size= n)

  b = math.ceil(math.log2(n))
  hybrid_rmq = HybridRMQ(arr, b, SparseTableRMQ, FullTableRMQ)
  full_rmq = FullTableRMQ(arr)
  sparse_rmq = SparseTableRMQ(arr)
  
  t1 = time.time()
  for i in range(0, n):
    for j in range(i, n):
      res1 = full_rmq.query_min_val(i, j)
  t2 = time.time()

  for i in range(0, n):
    for j in range(i, n):
      res2 = sparse_rmq.query_min_val(i, j)
  t3 = time.time()

  for i in range(0, n):
    for j in range(i, n):
      res1 = hybrid_rmq.query_min_val(i, j)
  t4 = time.time()

  print(t4-t3, t3-t2, t2-t1)   
 
if __name__ == '__main__':
  main()