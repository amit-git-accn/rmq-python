from abc import ABC, abstractmethod
import math
import numpy as np
from typing import Type, Tuple, Optional
import numba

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
  def query_min_value(self, i: int, j: int) -> int | float:
    pass

  def check_query_bounds(self, i: int, j: int) -> None:
    if not(0 <= i <= j < self.n):
      raise IndexError("Query Indices Out Of Bounds")

  @staticmethod  
  def _fast_min(x: int | float, y: int | float) -> int | float:
    ''' surprisingly quite faster than built-in min function '''
    z = x if x <= y else y
    return z
  
class BaseRMQIndices(BaseRMQ):

  @abstractmethod
  def __init__(self, data: np.ndarray, preprocessing_mode: str = "value") -> None:
    super().__init__(data)
    self.store_indices = preprocessing_mode == "index"
    self.stored_data_type = np.int32 if self.store_indices else self.data.dtype

  def _preprocess(self) -> None:
    if self.store_indices:
      self._preprocess_indices()
    else:
      self._preprocess_values()

  @abstractmethod
  def _preprocess_values(self) -> None:
    pass
  
  @abstractmethod
  def _preprocess_indices(self) -> None:
    pass

  @abstractmethod
  def query_min_index_and_value(self, i: int, j: int) -> Tuple[Optional[int], int | float]:
    ''' The method return (min_index, min_value) tuple'''
    pass

  def query_min_value(self, i: int, j: int) -> int | float:
    self.check_query_bounds(i, j)
    min_index, min_val = self.query_min_index_and_value(i, j)
    return min_val 
  
  def query_min_index(self, i: int, j: int) -> int:
    self.check_query_bounds(i, j)
    min_index, min_val = self.query_min_index_and_value(i, j)
    ''' If we know min val, we can't recover argmin without linear scan
        But we work with store_indices on, when we only care about indices & not value'''
    if not min_index:
      min_index = np.where(self.data[i:j+1] == min_val)[0][0]
    return min_index

class SparseTableRMQ(BaseRMQIndices):

  def __init__(self, data: np.ndarray, preprocessing_mode: str = "value") -> None:
    super().__init__(data, preprocessing_mode)
    ''' faster than int(math.log2(n)) '''
    self.max_pow = (self.n).bit_length() - 1 
    ''' wherever possible use np.empty. its way faster than all initialization. A distant second is np.zeros. np.full is slowest'''
    self.ST = np.zeros((self.max_pow + 1, self.n), dtype= self.stored_data_type)
    self._preprocess()

  def _preprocess_values(self) -> None:
    self.ST[0, :] = self.data

    interval_length = 1
    for k in range(1, self.max_pow+1):
      half_interval = interval_length
      interval_length = interval_length << 1
      max_ind = self.n - interval_length
      self.ST[k, 0:max_ind+1] = np.minimum(self.ST[k-1, 0:max_ind+1], self.ST[k-1, half_interval:max_ind+half_interval+1])

  def _preprocess_indices(self) -> None:
    self.ST[0, :] = np.arange(self.n, dtype= self.stored_data_type)

    interval_length = 1
    for k in range(1, self.max_pow+1):
      half_interval = interval_length
      interval_length = interval_length << 1
      max_ind = self.n - interval_length
      first_half, second_half = self.ST[k-1, 0:max_ind+1], self.ST[k-1, half_interval:max_ind+half_interval+1]
      self.ST[k, 0:max_ind+1] = np.where(self.data[first_half] <= self.data[second_half], first_half, second_half)

  def query_min_index_and_value(self, i: int, j: int) -> Tuple[Optional[int], int | float]:
    max_pow = (j-i+1).bit_length() - 1
    left_min, right_min = self.ST[max_pow, i], self.ST[max_pow, j-(1 << max_pow)+1]
    if self.store_indices:
      left_min_val, right_min_val = self.data[left_min], self.data[right_min]
      min_index, min_value = (left_min, left_min_val) if left_min_val <= right_min_val else (right_min, right_min_val)
    else:
      min_index, min_value = None, self._fast_min(left_min, right_min)
    return min_index, min_value

class FullTableRMQ(BaseRMQIndices):

  def __init__(self, data: np.ndarray, preprocessing_mode: str = "value") -> None:
    super().__init__(data, preprocessing_mode)
    self.FT = np.zeros((self.n, self.n), dtype= self.stored_data_type)
    self._preprocess()

  def _preprocess_values(self) -> None:
    for i in range(0, self.n):
      subarray = self.data[i:]
      running_min = np.minimum.accumulate(subarray)
      self.FT[i, i:] = running_min
  
  def _preprocess_indices(self) -> None:
    ''' There is no good and fast vectorized solution to it. Hence using numba for speeding it up
    Numba can probably further speed up other computations too, but not needed at this point '''
    @numba.njit
    def compute_FT(data: np.ndarray) -> np.ndarray:
      n = len(data)
      FT = np.zeros((n, n), dtype = np.int32)
      for i in range(0, n):
        min_index, min_val = i, data[i]
        FT[i, i] = i
        for j in range(i+1, n):
          if data[j] < min_val:
            min_index, min_val = j, data[j]
          FT[i, j] = min_index
      return FT
    
    self.FT = compute_FT(self.data)
  
  def query_min_index_and_value(self, i: int, j: int) -> Tuple[Optional[int], int | float]:
    if self.store_indices:
      min_index= self.FT[i, j]
      min_value = self.data[min_index]
    else:
      min_index = None
      min_value = self.FT[i, j]
    return min_index, min_value

class BlockHybridRMQ(BaseRMQ):
  ''' BlockHybrid is deliberately derived from BaseRMQ instead of BaseRMQIndices, because we dont intend to use 
      nested BlockHybrid Models and hence storing indices is not required for BlockHybrid Models. Note that we 
      need to store indices only if we want to check block equivalence.
  '''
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
    ''' A for loop to avoid having to save all blocks in memory'''
    summary_array = np.empty((self.num_blocks,), dtype=self.data.dtype)
    block_start = -self.b
    for i in range(0, self.num_blocks):
      block_start += self.b
      block = self.data[block_start:block_start + self.b]
      self.block_rmqs[i] = self.block_rmq_class(block)
      summary_array[i] = self.block_rmqs[i].query_min_value(0, len(block)-1) # min of block
    self.summary_rmq = self.summary_rmq_class(summary_array)    
  
  def query_min_value(self, i: int, j: int) -> int | float:
    self.check_query_bounds(i, j)
    block_i, rel_idx_i = divmod(i, self.b)
    block_j, rel_idx_j = divmod(j, self.b)

    if block_i == block_j: 
      min_value = self.block_rmqs[block_i].query_min_value(rel_idx_i, rel_idx_j)
    else:
      i_min_val = self.block_rmqs[block_i].query_min_value(rel_idx_i, self.b-1)
      j_min_val = self.block_rmqs[block_j].query_min_value(0, rel_idx_j)
      min_value = self._fast_min(i_min_val, j_min_val)
      if block_i + 1 <= block_j-1:
        summary_min_val = self.summary_rmq.query_min_value(block_i+1, block_j-1)
        min_value = self._fast_min(min_value, summary_min_val)
     
    return min_value