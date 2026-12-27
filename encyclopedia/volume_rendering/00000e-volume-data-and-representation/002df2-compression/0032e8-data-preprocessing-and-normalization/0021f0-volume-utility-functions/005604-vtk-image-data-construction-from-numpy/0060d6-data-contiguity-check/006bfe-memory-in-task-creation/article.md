# Memory-In Task Creation

Also called: Memory-Out Task Creation

## Overview
This method creates a UFO 'memory-in' task to feed a pre-existing NumPy array into a processing graph, or a 'memory-out' task to receive processed data into a pre-allocated NumPy array [S1, unofficial]. It operates directly on in-memory data structures rather than reading from disk [S1, unofficial]. It builds on [Data Contiguity Check](18253-data-contiguity-check.md) to ensure the underlying array is compatible with the processing engine [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A 2D NumPy array of type `float32` or `complex64` [S1, unofficial].
- **Output:** A configured task object (`in_task` or `out_task`) attached to the processing graph [S1, unofficial].

**Data Structures:**
The method interacts with the UFO task system, where the task object exposes a `props` attribute containing configuration fields [S1, unofficial].
- `in_task.props`:
  - `complex_layout`: Boolean indicating if the data is complex [S1, unofficial].
  - `pointer`: Integer memory address pointing to the start of the array data [S1, unofficial].
  - `width`: Integer, number of columns (doubled for complex data) [S1, unofficial].
  - `height`: Integer, number of rows [S1, unofficial].
  - `number_of_frames`: Integer, fixed at 1 [S1, unofficial].
  - `bit_depth`: Integer, fixed at 32 [S1, unofficial].
- `out_task.props`:
  - `pointer`: Integer memory address pointing to the start of the array data [S1, unofficial].
  - `max_size`: Integer, total number of bytes in the array [S1, unofficial].

**Steps:**
1. Validate that the input array is 2D; raise `ValueError` if `array.ndim != 2` [S1, unofficial].
2. Validate that the input array dtype is `float32` or `complex64`; raise `ValueError` otherwise [S1, unofficial].
3. Determine if the data is complex: `is_complex = array.dtype == np.complex64` [S1, unofficial].
4. Retrieve the task: `in_task = get_task('memory-in')` for input or `out_task = get_task('memory-out')` for output [S1, unofficial].
5. Configure the memory-in task:
   - Set `in_task.props.complex_layout = is_complex` [S1, unofficial].
   - Set `in_task.props.pointer = array.__array_interface__['data'][0]` [S1, unofficial].
   - Set `in_task.props.width = 2 * array.shape[1]` if `is_complex` else `array.shape[1]` [S1, unofficial].
   - Set `in_task.props.height = array.shape[0]` [S1, unofficial].
   - Set `in_task.props.number_of_frames = 1` [S1, unofficial].
   - Set `in_task.props.bit_depth = 32` [S1, unofficial].
   - Store reference: `in_task.np_array = array` to prevent garbage collection [S1, unofficial].
6. Configure the memory-out task:
   - Allocate a NumPy array of shape `(height, width)` with dtype `float32` [S1, unofficial].
   - Set `out_task.props.pointer = array.__array_interface__['data'][0]` [S1, unofficial].
   - Set `out_task.props.max_size = array.nbytes` [S1, unofficial].
   - Store reference: `out_task.np_array = array` to prevent garbage collection [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def get_task(task_type):
    """Helper to retrieve or instantiate a task object with a props namespace."""
    class Task:
        def __init__(self, t):
            self.type = t
            self.props = type('Props', (), {})()
    return Task(task_type)

def create_memory_in_task(array):
    if array.ndim != 2:
        raise ValueError("Input array must be 2D.")
    if array.dtype not in (np.float32, np.complex64):
        raise ValueError("Input array dtype must be float32 or complex64.")
    
    is_complex = array.dtype == np.complex64
    in_task = get_task('memory-in')
    
    in_task.props.complex_layout = is_complex
    in_task.props.pointer = array.__array_interface__['data'][0]
    in_task.props.width = 2 * array.shape[1] if is_complex else array.shape[1]
    in_task.props.height = array.shape[0]
    in_task.props.number_of_frames = 1
    in_task.props.bit_depth = 32
    
    in_task.np_array = array
    return in_task

def create_memory_out_task(array):
    if array.ndim != 2:
        raise ValueError("Output array must be 2D.")
    if array.dtype not in (np.float32, np.complex64):
        raise ValueError("Output array dtype must be float32 or complex64.")
    
    height = array.shape[0]
    width = 2 * array.shape[1] if array.dtype == np.complex64 else array.shape[1]
    out_array = np.zeros((height, width), dtype=np.float32)
    
    out_task = get_task('memory-out')
    out_task.props.pointer = out_array.__array_interface__['data'][0]
    out_task.props.max_size = out_array.nbytes
    
    out_task.np_array = out_array
    return out_task
```

**Parameters:**
- `array`: NumPy array, 2D, `float32` or `complex64` [S1, unofficial].
- `get_task(task_name)`: Function to retrieve a task instance from the graph context [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Garbage Collection:** The NumPy array must remain alive until the graph is executed [S1, unofficial]. The method attaches the array to the task object (`in_task.np_array = array` or `out_task.np_array = array`) to prevent Python's garbage collector from freeing the memory before processing [S1, unofficial].
- **Memory Address:** The pointer is obtained via `array.__array_interface__['data'][0]` [S1, unofficial]. This assumes the array is contiguous and its data buffer is valid [S1, unofficial].

## Operating characteristics
- **Time Complexity:** O(1) for task creation, as it involves only property assignments and validation [S1, unofficial].
- **Memory Complexity:** O(1) additional memory, as it reuses existing array memory [S1, unofficial].
- **Strengths:** Eliminates disk I/O for intermediate data; allows direct manipulation of NumPy arrays within the processing graph [S1, unofficial].
- **Limitations:** Requires the array to be in memory; strict type and dimension constraints; potential for memory leaks if references are not managed correctly (mitigated by the internal reference storage) [S1, unofficial].
- **When to use:** When integrating NumPy-based data processing into a UFO graph without writing to disk [S1, unofficial].
- **When not to use:** For large datasets that do not fit in memory; when data is already in file format (use file-based input tasks) [S1, unofficial].

## Background
This method is part of the UFO toolkit, specifically within the `tofu` package [S1, unofficial]. It enables seamless integration of NumPy arrays into the UFO processing pipeline, supporting both complex and real-valued 2D data [S1, unofficial].

## Sources
[S1] ufo-kit/tofu, https://github.com/ufo-kit/tofu, fetched 2026-10-26 (unofficial)
