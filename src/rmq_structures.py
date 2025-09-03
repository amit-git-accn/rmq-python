from abc import ABC, abstractmethod
import math
import numpy as np
from typing import Type
import time 

''' Implementations for RMQ Data Structures. Allows Plug And Play Of Different RMQ Models In Hybrid Model '''

class BaseRMQ(ABC):

  @abstractmethod
  def __init__(self, data: np.ndarray) -> None:
    self.data = data
    self.n = len(data)

  @abstractmethod
  def _preprocess(self) -> None:
    pass

  @abstractmethod
  def query_min_val(self, i: int, j: int) -> int | float:
    pass

  def check_query_bounds(self, i: int, j: int) -> None:
    if not(0 <= i <= j < self.n):
      raise IndexError("Query Indices Out Of Bounds")

  @staticmethod  
  def _fast_min(x: int | float, y: int | float) -> int | float:
    ''' surprisingly quite faster than built-in min function '''
    z = x if x <= y else y
    return z
  
class SparseTableRMQ(BaseRMQ):
  def __init__(self, data: np.ndarray) -> None:
    super().__init__(data)
    ''' faster than int(math.log2(n)) '''
    self.max_pow = (self.n).bit_length() - 1 
    self.ST = np.full((self.max_pow + 1, self.n), fill_value= -1, dtype= self.data.dtype)
    self._preprocess()

  def _preprocess(self) -> None:
    self.ST[0, :] = self.data

    interval_length = 1
    for k in range(1, self.max_pow+1):
      offset = interval_length
      interval_length = interval_length << 1
      max_ind = self.n - interval_length
      self.ST[k, 0:max_ind+1] = np.minimum(self.ST[k-1, 0:max_ind+1], self.ST[k-1, offset:max_ind+offset+1])

  def query_min_val(self, i: int, j: int) -> int | float:
    self.check_query_bounds(i, j)
    max_pow = (j-i+1).bit_length() - 1
    return self._fast_min(self.ST[max_pow, i], self.ST[max_pow, j-(1 << max_pow)+1])

class FullTableRMQ(BaseRMQ):
  def __init__(self, data: np.ndarray) -> None:
    super().__init__(data)
    self.FT = np.full((self.n, self.n), fill_value= -1, dtype= self.data.dtype)
    self._preprocess()

  def _preprocess(self) -> None:
    for i in range(0, self.n):
      subarray = self.data[i:]
      running_min = np.minimum.accumulate(subarray)
      self.FT[i, i:] = running_min
  
  def query_min_val(self, i: int, j: int) -> int | float:
    self.check_query_bounds(i, j)
    return self.FT[i, j]

class HybridRMQ(BaseRMQ):
  def __init__(self, data: np.ndarray, b: int, summary_rmq_class: Type[BaseRMQ], block_rmq_class: Type[BaseRMQ]) -> None:
    super().__init__(data)
    self.b = b if b >= 1 else 1
    self.num_blocks = math.ceil(self.n/b)
    self.summary_rmq_class = summary_rmq_class
    self.block_rmq_class = block_rmq_class
    self.block_rmqs = [None]*self.num_blocks
    self.summary_rmq = None
    self._preprocess()

  def _preprocess(self) -> None:
    summary_array = np.empty((self.num_blocks,), dtype=self.data.dtype)
    for i in range(0, self.num_blocks):
      block_start, block_end = i*self.b, self._fast_min((i+1)*self.b - 1, self.n - 1)
      block = self.data[block_start:block_end + 1]  ## for numpy arrays slicing is same as view, not copying
      self.block_rmqs[i] = self.block_rmq_class(block)
      summary_array[i] = np.min(block)
    self.summary_rmq = self.summary_rmq_class(summary_array)

  def query_min_val(self, i: int, j: int) -> int | float:
    self.check_query_bounds(i, j)
    
    block_i, rel_idx_i = divmod(i, self.b)
    block_j, rel_idx_j = divmod(j, self.b)

    if block_i == block_j: 
      min_val = self.block_rmqs[block_i].query_min_val(rel_idx_i, rel_idx_j)
    else:
      i_min_val = self.block_rmqs[block_i].query_min_val(rel_idx_i, self.b-1)
      j_min_val = self.block_rmqs[block_j].query_min_val(0, rel_idx_j)
      min_val = self._fast_min(i_min_val, j_min_val)
      if block_i + 1 <= block_j-1:
        summary_min_val = self.summary_rmq.query_min_val(block_i+1, block_j-1)
        min_val = self._fast_min(min_val, summary_min_val)
    return min_val