# Persistent Ring Buffer Memory Management

Also called: Triple-Buffered Native Allocation, Zero-Allocation Ring Buffer

## Overview
A memory management technique using pre-allocated unmanaged memory blocks arranged in a ring buffer to eliminate garbage collection (GC) overhead in real-time rendering, preventing frame spikes caused by GC sweeps [S1, unofficial]. It sets itself apart from standard dynamic allocation by guaranteeing zero managed heap allocations per frame through static, pre-reserved memory slots [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Maximum scene capacity ($N_{max}$), element size per Gaussian ($elementSize$) [S1, unofficial].
- Output: A contiguous memory view (e.g., `NativeSlice`) pointing to the active frame's buffer, ready for write operations [S1, unofficial].

**Data Structures:**
1. `nativeBufferPointers`: An array of $BUFFER\_COUNT$ pointers to unmanaged memory [S1, unofficial].
2. `persistentArrays`: An array of $BUFFER\_COUNT$ unmanaged memory blocks (e.g., `NativeArray` with `Allocator.Persistent`) [S1, unofficial].
3. `currentFrameIndex`: An integer tracking the active slot, maintained modulo $BUFFER\_COUNT$ [S1, unofficial].

**Formulas:**
Total memory required is defined as:
$$ \mathcal{M}_{total} = 3 \times N_{max} \times (sizeof(Spatial) + sizeof(Transform) + sizeof(Output2DSplat)) $$
For $N_{max} = 2,000,000$ with sizes 16, 32, and 48 bytes respectively, $\mathcal{M}_{total} \approx 576$ MB [S1, unofficial].

**Parameters:**
- `BUFFER_COUNT`: Constant integer set to 3, defining the number of frame slots ($S_0, S_1, S_2$) [S1, unofficial].
- $N_{max}$: Maximum scene capacity, typically 2,000,000 Gaussians [S1, unofficial].

**Steps:**
1. **Initialization**: Allocate three static unmanaged memory blocks during application startup. Store raw pointers in `nativeBufferPointers` [S1, unofficial].
2. **Buffer Access**: Calculate `bufferIdx = currentFrameIndex % BUFFER_COUNT`. Retrieve the raw pointer `nativeBufferPointers[bufferIdx]`. Convert this pointer directly to a `NativeSlice` using unsafe utility functions to avoid GC overhead [S1, unofficial].
3. **Frame Advancement**: Increment `currentFrameIndex` modulo `BUFFER_COUNT` at the end of the frame processing cycle to rotate to the next buffer slot [S1, unofficial].
4. **Synchronization**: Enforce frame dependencies using non-blocking job handle chains. Frame $N$ write operations depend on the completion handle of Frame $N-3$'s GPU readback fence to ensure thread safety without mutexes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import ctypes
import ctypes.util

# Standard unmanaged memory operations
_libc = ctypes.CDLL(ctypes.util.find_library("c"))
_libc.malloc.argtypes = [ctypes.c_size_t]
_libc.malloc.restype = ctypes.c_void_p
_libc.free.argtypes = [ctypes.c_void_p]

class Slice:
    """Contiguous memory view replacing NativeSlice."""
    def __init__(self, ptr, elem_size, count):
        self.ptr = ptr
        self.elem_size = elem_size
        self.count = count

class PersistentRingBufferManager:
    BUFFER_COUNT = 3
    
    def __init__(self, max_capacity: int, element_size: int):
        self.max_capacity = max_capacity
        self.element_size = element_size
        self.native_buffer_pointers = [None] * self.BUFFER_COUNT
        self.persistent_arrays = [None] * self.BUFFER_COUNT
        self.current_frame_index = 0
        
        bytes_per_buffer = max_capacity * element_size
        
        for i in range(self.BUFFER_COUNT):
            # Allocate unmanaged memory block
            self.persistent_arrays[i] = _libc.malloc(bytes_per_buffer)
            # Store raw pointer
            self.native_buffer_pointers[i] = self.persistent_arrays[i]
            
    def get_active_frame_buffer(self, count: int) -> Slice:
        """Retrieves a zero-allocation slice for the active frame."""
        buffer_idx = self.current_frame_index % self.BUFFER_COUNT
        ptr = self.native_buffer_pointers[buffer_idx]
        # Re-interpret pointer directly into Slice without GC overhead
        return Slice(ptr, self.element_size, count)
    
    def advance_frame(self):
        """Rotates to the next buffer slot."""
        self.current_frame_index = (self.current_frame_index + 1) % self.BUFFER_COUNT
        
    def dispose(self):
        """Releases all allocated memory."""
        for i in range(self.BUFFER_COUNT):
            if self.persistent_arrays[i] is not None:
                _libc.free(self.persistent_arrays[i])
```

**Edge Cases and Pitfalls:**
- **Memory Limits**: The total memory footprint (e.g., 576 MB) must fit within available RAM (e.g., mobile 8–16 GB LPDDR5X) [S1, unofficial].
- **Thread Safety**: Direct pointer manipulation requires strict synchronization via job handles to prevent race conditions between CPU writes and GPU reads [S1, unofficial].
- **Initialization**: Memory must be initialized or explicitly marked as uninitialized to avoid undefined behavior if not overwritten before use [G].

## Operating characteristics
- **Time Complexity**: $O(1)$ for buffer access and frame advancement [S1, unofficial].
- **Memory Complexity**: $O(N_{max})$, fixed at initialization [S1, unofficial].
- **Performance**: Eliminates runtime GC allocations (0 Bytes/frame GC Overhead) [S1, unofficial].
- **Strengths**: Predictable latency, no frame spikes from GC sweeps, suitable for real-time mobile rendering [S1, unofficial].
- **Limitations**: Fixed maximum capacity; memory is reserved even if scene is sparse; requires unsafe memory management expertise [S1, unofficial].
- **When to use**: Real-time rendering where GC pauses are unacceptable and scene size is bounded [S1, unofficial].
- **When not to use**: Scenes with highly variable or unbounded object counts where dynamic resizing is preferred [G].

## Background
Originated in the context of mobile-optimized 3D Gaussian Splatting implementations, specifically "Fast-Splat-Mobile," to address performance bottlenecks on mobile SoCs [S1, unofficial]. It leverages Unity's `NativeArray` with `Allocator.Persistent` and unsafe pointer manipulation to achieve zero-allocation pipelines [S1, unofficial].

## Sources
[S1] Fast-Splat-Mobile: Real-Time 3D Gaussian Splatting on Mobile SoCs via Hardware-Aware Render Pipelines, https://doi.org/10.5281/zenodo.21600860, fetched 2026-11-04 (unofficial)
