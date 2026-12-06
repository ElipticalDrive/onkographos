# Data Contiguity Check

Also called: Check contiguity, NumPy array validation

## Overview
This method validates that a NumPy array meets strict memory layout and type requirements, specifically ensuring C-contiguity and `float32` precision [S1, unofficial]. It serves as a prerequisite for [Memory-In Task Creation](20984-memory-in-task-creation.md) to ensure in-memory data structures are compatible with the processing engine [G].

## How it works
**Inputs and Outputs:**
The input is a NumPy array `data` [G]. The output is the same array object `data` if valid, or an exception raised [S1, unofficial].

**Data Structures:**
The input `data` is a standard NumPy `ndarray` [G]. Validation relies on the `data.flags` attribute, specifically `C_CONTIGUOUS` [S1, unofficial]. Type validation relies on `data.dtype` [S1, unofficial].

**Steps:**
1. **Check Contiguity:** Verify if the array is C-contiguous [S1, unofficial]. If `data.flags['C_CONTIGUOUS']` is `False`, the array is not contiguous in C order [G]. Raise an `Exception` or convert using `numpy.ascontiguousarray(data)` [S1, unofficial].
2. **Check Data Type:** Verify if the array dtype is `float32` [S1, unofficial]. If `data.dtype != np.float32`, the precision is incorrect for the target engine [G]. Raise an `Exception` or convert using `data.astype('float32')` [S1, unofficial].
3. **Check Shape:** Verify the array is not empty [S1, unofficial]. If `min(data.shape) == 0`, the array has a zero dimension [G]. Raise an `Exception` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def check_data_contiguity(data: np.ndarray) -> np.ndarray:
    """Ensures numpy arrays are C-contiguous and of type float32.
    Raises an exception if not."""
    if not data.flags['C_CONTIGUOUS']:
        raise Exception("Array is not C-contiguous.")
        # Alternative: data = np.ascontiguousarray(data)
    if data.dtype != np.float32:
        raise Exception("Array dtype is not float32.")
        # Alternative: data = data.astype('float32')
    if min(data.shape) == 0:
        raise Exception("Array has a zero dimension.")
    return data
```

**Parameters:**
None. The method is deterministic based on the input array properties [G].

**Edge Cases and Pitfalls:**
Copy semantics dictate that if the implementation chooses to convert rather than raise, `np.ascontiguousarray` and `.astype()` create copies [S1, unofficial]. This violates the "no copy" intent of some high-performance pipelines if not handled carefully [G]. Fortran order arrays created with `order='F'` are not C-contiguous [G]. Strided arrays resulting from slices often fail the check unless a copy is made [G].

## Subtopics

### [Memory-In Task Creation](20984-memory-in-task-creation.md)
This method creates a "memory-in" task to feed a pre-existing NumPy array into a processing graph, or a "memory-out" task to receive processed data into a pre-allocated NumPy array.

## Operating characteristics
Time complexity is $O(1)$ for checks and $O(N)$ if a copy is required, where $N$ is the number of elements [G]. Memory complexity is $O(1)$ if no copy is made and $O(N)$ if a copy is made [G]. Strengths include preventing subtle bugs in C/C++ extensions that assume contiguous memory and providing fast validation [G][S1, unofficial]. Limitations include failing to handle non-contiguous data gracefully without copying, which may be expensive for large volumes [G]. Use this method before passing data to low-level rendering or reconstruction libraries that do not perform internal validation [G].

## Background
This validation step is part of the data preprocessing pipeline in the FlexTOMO library, a Python-based tomography toolkit [S1, unofficial]. It ensures that NumPy arrays passed to the C++-backed projector and reconstruction engines (like FDK) are in a format the underlying C++ code can directly access without overhead or errors [S1, unofficial].

## Sources
[S1] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
