# NanoVDB Volume Loading and GPU Transfer

Also called: NanoVDB Grid Reading, NanoVDB IO and Transfer

## Overview
This method describes the process of loading a sparse volume dataset stored in the NanoVDB format from disk into CPU memory and subsequently transferring it to the GPU for rendering or simulation. It solves the problem of bridging the gap between the serialized, linearized VDB data structure and the GPU's memory space, ensuring that the raw voxel data is correctly interpreted and uploaded. It differs from dense readers by operating directly on the linearized buffer provided by NanoVDB, which is optimized for GPU access, and differs from in-place sparse reading by potentially copying data into a managed buffer before GPU upload [S1, unofficial].

## How it works
**Inputs:**
- A file path string pointing to a valid `.nvdb` file containing a NanoVDB grid.
- The expected value type of the grid data (specifically `float` in the reference implementation).

**Outputs:**
- A GPU-accessible buffer (e.g., Unity `ComputeBuffer`) containing the volume data.
- A CPU-side metadata structure (`NanoVolume`) describing the buffer's layout.

**Data Structures:**
The CPU-side metadata is encapsulated in a `NanoVolume` struct. The layout is as follows:
- `buf`: A pointer to the raw grid data (`uint32_t*` in C++, `uint*` in C#).
- `byteSize`: The total size of the data buffer in bytes (`uint64_t` / `ulong`).
- `elementCount`: The number of elements in the buffer (`uint64_t` / `ulong`).
- `structStride`: The stride between elements in bytes (`uint64_t` / `ulong`).

**Steps:**
1. **Read Grid Handle:** Call `nanovdb::io::readGrid(path)` with the file path to obtain a `GridHandle` object [S1, unofficial].
2. **Retrieve Grid Data:** Cast the grid handle to a `FloatGrid` using `gridHandle.grid<float>()` to access the raw data [S1, unofficial].
3. **Validate Buffer:** Check if the buffer pointer returned by the grid is not null. If it is null, throw a `std::runtime_error` with the message "File did not contain a grid with value type float" [S1, unofficial].
4. **Calculate Metadata:**
   - Retrieve the buffer size in bytes: `byteSize = gridHandle.buffer().bufferSize()` [S1, unofficial].
   - Calculate the element count: `elementCount = byteSize / sizeof(float)` [S1, unofficial].
   - Set the struct stride: `structStride = sizeof(float)` [S1, unofficial].
5. **Allocate CPU Structure:** Allocate memory for the `NanoVolume` struct using `malloc(sizeof(struct NanoVolume))` [S1, unofficial].
6. **Populate CPU Structure:**
   - Cast the grid buffer data to `uint32_t*` and assign it to `(*volume)->buf` [S1, unofficial].
   - Assign `byteSize`, `elementCount`, and `structStride` to the corresponding fields in the `NanoVolume` struct [S1, unofficial].
7. **Transfer to Managed Memory (C# Context):**
   - Allocate a `uint[]` array `buf` in C# with size equal to `elementCount` (cast from `nanoVolume->elementCount`) [S1, unofficial].
   - Copy elements from the native `nanoVolume->buf` to the C# `buf` array using a loop from `i = 0` to `bufferSize` [S1, unofficial].
8. **Upload to GPU:**
   - Create a `ComputeBuffer` with size `bufferSize`, stride `stride` (cast from `nanoVolume->structStride`), and type `ComputeBufferType.Default` [S1, unofficial].
   - Upload the data to the GPU buffer using `gpuBuffer.SetData(buf)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load_nanovdb_to_gpu(file_path: str):
    # Step 1: Read Grid Handle
    grid_handle = nanovdb_io.read_grid(file_path)
    
    # Step 2: Retrieve Grid Data
    grid = grid_handle.grid_float()
    
    # Step 3: Validate Buffer
    buffer_ptr = grid.buffer().data()
    if buffer_ptr is None:
        raise RuntimeError("File did not contain a grid with value type float")
    
    # Step 4: Calculate Metadata
    byte_size = grid_handle.buffer().buffer_size()
    element_count = byte_size / sizeof(float)
    struct_stride = sizeof(float)
    
    # Step 5 & 6: Allocate and Populate CPU Structure
    nano_volume = NanoVolume()
    nano_volume.buf = buffer_ptr  # Cast to uint32_t*
    nano_volume.byte_size = byte_size
    nano_volume.element_count = element_count
    nano_volume.struct_stride = struct_stride
    
    # Step 7: Transfer to Managed Memory (C# specific logic adapted to Python-like pseudocode)
    # Note: In a real C# environment, this involves interop marshaling.
    # Here we simulate the copy to a managed array.
    managed_buf = [0] * int(element_count)
    for i in range(int(element_count)):
        managed_buf[i] = nano_volume.buf[i]
        
    # Step 8: Upload to GPU
    # Assuming a GPU API wrapper exists
    gpu_buffer = ComputeBuffer(
        count=int(element_count),
        stride=int(struct_stride),
        type=ComputeBufferType.Default
    )
    gpu_buffer.set_data(managed_buf)
    
    return gpu_buffer, nano_volume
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
- **Time Complexity:** Loading is dominated by the I/O read and the linear copy operations. The transfer to GPU is $O(N)$ where $N$ is the number of elements.
- **Memory Complexity:** Requires $O(N)$ memory on the CPU for the `NanoVolume` struct and the managed buffer copy, plus $O(N)$ on the GPU.
- **Strengths:** Direct access to the linearized buffer allows for efficient `memcpy`-style transfers. The use of `uint32_t` pointers and `uint64_t` sizes ensures compatibility with 64-bit systems and large datasets.
- **Limitations:** The reference implementation copies data to a managed buffer before GPU upload, which doubles memory usage temporarily. It is specific to `float` value types in the provided example.
- **When to use:** When rendering or simulating volumes stored in NanoVDB format on a GPU, particularly in environments like Unity where explicit buffer management is required.
- **When not to use:** When memory is extremely constrained and in-place GPU mapping is possible, or when the data type is not `float`.

## Background
NanoVDB is a GPU-optimized implementation of the VDB format, designed to avoid CPU address space dependencies and allow compact copying via `memcpy` [Parent]. This loading method is part of the ecosystem for using NanoVDB in real-time applications, such as the Unity renderer referenced in the sources. The specific implementation details are derived from an unofficial repository demonstrating the integration of NanoVDB with Unity's compute shaders.

## Sources
[S1] andersblomqvist/unity-nanovdb-renderer, https://github.com/andersblomqvist/unity-nanovdb-renderer, fetched 2026-10-27 (unofficial)
