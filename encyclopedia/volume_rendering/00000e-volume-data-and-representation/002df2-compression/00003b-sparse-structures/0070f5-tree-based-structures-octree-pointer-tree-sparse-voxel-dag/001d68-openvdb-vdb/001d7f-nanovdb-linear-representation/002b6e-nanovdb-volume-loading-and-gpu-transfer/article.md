# NanoVDB Volume Loading and GPU Transfer

Also called: NanoVDB Grid Reading, NanoVDB IO and Transfer

## Overview
This method loads a sparse volume dataset stored in the NanoVDB format from disk into CPU memory and transfers it to the GPU for rendering or simulation [S1, unofficial]. It bridges the serialized, linearized VDB data structure and the GPU memory space by reading the grid handle, extracting the raw float buffer, and uploading it to a GPU buffer [S1, unofficial].

## How it works
**Inputs:**
- A file path string pointing to a valid `.nvdb` file containing a NanoVDB grid [S1, unofficial].
- The expected value type of the grid data, specifically `float` in the reference implementation [S1, unofficial].

**Outputs:**
- A GPU-accessible buffer (e.g., Unity `ComputeBuffer`) containing the volume data [S1, unofficial].
- A CPU-side metadata structure (`NanoVolume`) describing the buffer's layout [S1, unofficial].

**Data Structures:**
The CPU-side metadata is encapsulated in a `NanoVolume` struct [S1, unofficial]. The layout is as follows:
- `buf`: A pointer to the raw grid data (`uint32_t*` in C++, `uint*` in C#) [S1, unofficial].
- `byteSize`: The total size of the data buffer in bytes (`uint64_t` / `ulong`) [S1, unofficial].
- `elementCount`: The number of elements in the buffer (`uint64_t` / `ulong`) [S1, unofficial].
- `structStride`: The stride between elements in bytes (`uint64_t` / `ulong`) [S1, unofficial].

**Steps:**
1. **Read Grid Handle:** Call `nanovdb::io::readGrid(path)` with the file path to obtain a `GridHandle` object [S1, unofficial].
2. **Retrieve Grid Data:** Cast the grid handle to a `FloatGrid` using `gridHandle.grid<float>()` to access the raw data [S1, unofficial].
3. **Validate Buffer:** Check if the buffer pointer returned by the grid is not null [S1, unofficial]. If it is null, throw a `std::runtime_error` with the message "File did not contain a grid with value type float" [S1, unofficial].
4. **Calculate Metadata:**
   - Retrieve the buffer size in bytes: `byteSize = gridHandle.buffer().bufferSize()` [S1, unofficial].
   - Calculate the element count: `elementCount = byteSize / sizeof(float)` [S1, unofficial].
   - Set the struct stride: `structStride = sizeof(float)` [S1, unofficial].
5. **Allocate CPU Structure:** Allocate memory for the `NanoVolume` struct using `malloc(sizeof(struct NanoVolume))` [S1, unofficial].
6. **Populate CPU Structure:**
   - Cast the grid buffer data to `uint32_t*` and assign it to `(*volume)->buf` [S1, unofficial].
   - Assign `byteSize`, `elementCount`, and `structStride` to the corresponding fields in the `NanoVolume` struct [S1, unofficial].
7. **Transfer to Managed Memory (C# Context):**
   - Allocate a `uint[]` array `buf` in C# with size `bufferSize` (cast from `nanoVolume->elementCount`) [S1, unofficial].
   - Copy elements from the native `nanoVolume->buf` to the C# `buf` array using a loop from `i = 0` to `bufferSize` [S1, unofficial].
8. **Upload to GPU:**
   - Create a `ComputeBuffer` with size `bufferSize`, stride `stride` (cast from `nanoVolume->structStride`), and type `ComputeBufferType.Default` [S1, unofficial].
   - Upload the data to the GPU buffer using `gpuBuffer.SetData(buf)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load_nanovdb_to_gpu(file_path: str):
    # Step 1: Read Grid Handle
    grid_handle = read_grid_from_nvdb(file_path)  # Calls nanovdb::io::readGrid(path) [S1, unofficial]
    
    # Step 2: Retrieve Grid Data
    grid = grid_handle.get_grid_float()  # Calls gridHandle.grid<float>() [S1, unofficial]
    
    # Step 3: Validate Buffer
    buffer_ptr = grid.get_buffer_data()
    if buffer_ptr is None:
        raise RuntimeError("File did not contain a grid with value type float")  # Throws std::runtime_error [S1, unofficial]
    
    # Step 4: Calculate Metadata
    byte_size = grid_handle.get_buffer_size()  # Calls gridHandle.buffer().bufferSize() [S1, unofficial]
    element_count = byte_size // 4  # sizeof(float) is 4 bytes [G]
    struct_stride = 4  # sizeof(float) is 4 bytes [G]
    
    # Step 5 & 6: Allocate and Populate CPU Structure
    nano_volume = NanoVolume()
    nano_volume.buf = buffer_ptr  # Cast to uint32_t* [S1, unofficial]
    nano_volume.byte_size = byte_size
    nano_volume.element_count = element_count
    nano_volume.struct_stride = struct_stride
    
    # Step 7: Transfer to Managed Memory
    managed_buf = [0] * int(element_count)
    for i in range(int(element_count)):
        managed_buf[i] = nano_volume.buf[i]  # Loop from 0 to elementCount (source notes buffer size) [S1, unofficial]
        
    # Step 8: Upload to GPU
    gpu_buffer = ComputeBuffer(
        count=int(element_count),
        stride=int(struct_stride),
        type=ComputeBufferType.Default
    )
    gpu_buffer.set_data(managed_buf)  # Calls gpuBuffer.SetData(buf) [S1, unofficial]
    
    return gpu_buffer, nano_volume

class NanoVolume:
    def __init__(self):
        self.buf = None
        self.byte_size = 0
        self.element_count = 0
        self.struct_stride = 0

class ComputeBuffer:
    def __init__(self, count, stride, type):
        self.count = count
        self.stride = stride
        self.type = type
    def set_data(self, data):
        pass

def read_grid_from_nvdb(path):
    pass  # External library call [G]
```

**Parameters:**
- Value type: The grid is expected to have value type `float` [S1, unofficial].

**Edge Cases and Pitfalls:**
- If the file does not contain a grid with value type `float`, the loader throws an exception and fails to load [S1, unofficial].
- The implementation assumes the buffer is contiguous and linear, consistent with the NanoVDB linear representation [S1, unofficial].

## Subtopics

### [In-place Sparse NanoVDB SDF Reading](17542-in-place-sparse-nanovdb-sdf-reading.md)
This method reads sparse NanoVDB signed distance fields (SDFs) in their native sparse tree structure without densifying them into a full voxel grid, allowing memory usage to scale with surface geometry rather than the bounding box volume. It differs from dense readers by maintaining the grid's sparse form and querying active voxels directly, while providing configurable interpolation strategies to ensure gradient continuity for physics simulations.

## Operating characteristics
- **Time Complexity:** Loading is dominated by the I/O read and the linear copy operations [S1, unofficial]. The transfer to GPU is $O(N)$ where $N$ is the number of elements [S1, unofficial].
- **Memory Complexity:** Requires $O(N)$ memory on the CPU for the `NanoVolume` struct and the managed buffer copy, plus $O(N)$ on the GPU [S1, unofficial].
- **Strengths:** Direct access to the linearized buffer allows for efficient transfers [S1, unofficial]. The use of `uint32_t` pointers and `uint64_t` sizes ensures compatibility with 64-bit systems and large datasets [S1, unofficial].
- **Limitations:** The reference implementation copies data to a managed buffer before GPU upload, which doubles memory usage temporarily [S1, unofficial]. It is specific to `float` value types in the provided example [S1, unofficial].
- **When to use:** When rendering or simulating volumes stored in NanoVDB format on a GPU, particularly in environments like Unity where explicit buffer management is required [S1, unofficial].
- **When not to use:** When memory is extremely constrained and in-place GPU mapping is possible, or when the data type is not `float` [S1, unofficial].

## Background
NanoVDB is a GPU-optimized implementation of the VDB format, designed to avoid CPU address space dependencies and allow compact copying via `memcpy` [Parent]. This loading method is part of the ecosystem for using NanoVDB in real-time applications, such as the Unity renderer referenced in the sources [S1, unofficial]. The specific implementation details are derived from an unofficial repository demonstrating the integration of NanoVDB with Unity's compute shaders [S1, unofficial].

## Sources
[S1] andersblomqvist/unity-nanovdb-renderer, https://github.com/andersblomqvist/unity-nanovdb-renderer, fetched 2026-10-27 (unofficial)
