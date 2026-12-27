# SPZ Export Optimization

Also called: SPZ export speedup, SPZ v4 export parallelization

## Overview
SPZ Export Optimization is a performance enhancement for exporting 3D Gaussian Splatting scenes to the `.spz` (SPZ v4) format by parallelizing CPU-heavy packing and compression steps [S1, unofficial]. It achieves a 2.6x speedup while maintaining bit-identical output and file sizes within 1% of the previous implementation [S1, unofficial].

## How it works
The method optimizes the conversion from raw `InputSplatData` to the compressed `.spz` byte buffer [S1, unofficial]. It operates on the CPU during the export phase, distinct from the GPU rendering pipeline [S1, unofficial].

**Inputs:** Raw Gaussian attributes (position, scale, rotation, opacity, SH coefficients) in `InputSplatData` arrays [S1, unofficial].
**Outputs:** A compressed `.spz` file containing the packed Gaussian data [S1, unofficial].

**Data Structures:**
The optimization modifies the internal packing logic but does not change the final on-disk binary layout of the SPZ v4 format [S1, unofficial]. The pre-compression stream remains bit-identical to the single-threaded version [S1, unofficial].

**Parameters:**
*   **Compression Level:** 12 (zstd) [S1, unofficial].
*   **Worker Count:** $\min(16, N_{\text{cores}})$ [S1, unofficial].
*   **Chunk Size:** Deterministic chunking for parallel-for loops (exact size not given, but must ensure deterministic ordering) [S1, unofficial].

**Steps:**

1.  **Initialize Compression Context:** Create a compression context (`cctx`) [S1, unofficial].
2.  **Configure Multi-threading:** Set the number of workers for compression [S1, unofficial].
    *   Formula: $N_{\text{workers}} = \min(16, N_{\text{cores}})$
    *   Pitfall: On some platforms, `hardware_concurrency()` may return 0, disabling multi-threaded compression [S1, unofficial]. This value should be clamped to preserve intended performance behavior [S1, unofficial].
    *   Fallback: If the compression library lacks multi-thread support, it silently falls back to single-threaded operation [S1, unofficial].
3.  **Parallel Packing (Quantization):** Execute per-splat packing loops (quantization of attributes) using a deterministic chunked parallel-for loop to distribute work across cores [S1, unofficial].
4.  **Bulk Attribute Copies:** Replace large contiguous attribute copies with `std::memcpy` for bulk CPU tensor/vector transfers to reduce overhead [S1, unofficial].
5.  **Parallel Rotation Swizzle:** Execute the rotation quaternion swizzle (converting `wxyz` to `xyzw` format required by SPZ) using a parallel loop [S1, unofficial].
6.  **Compress:** Write the packed pre-compression stream to the compression context [S1, unofficial]. The resulting stream is bit-identical to the previous single-threaded implementation, verified by hash [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def export_spz_optimized(input_data, output_path):
    # 1. Initialize compression context
    cctx = create_compression_context()
    if cctx is None:
        return False

    # 2. Configure multi-threading
    num_cores = get_hardware_concurrency()
    if num_cores == 0:
        num_cores = 1  # Clamp to 1 to preserve intended behavior [G]
    num_workers = min(16, num_cores)
    set_compression_parameter(cctx, COMPRESSION_NB_WORKERS, num_workers)
    set_compression_parameter(cctx, COMPRESSION_LEVEL, 12)

    # 3. Prepare output buffer
    output_buffer = allocate_buffer()

    try:
        # 4. Parallel Packing and Transformations
        # Step 4a: Parallel Rotation Swizzle (wxyz -> xyzw)
        parallel_for_chunked(input_data.rotations, swizzle_wxyz_to_xyzw)

        # Step 4b: Parallel Quantization/Packing
        packed_stream = parallel_for_chunked_packed(input_data, quantize_and_pack_chunk)

        # Step 4c: Bulk Attribute Copies using memcpy
        memcpy_bulk_attributes(packed_stream, input_data)

        # 5. Compress
        compressed_size = compress_data(cctx, output_buffer, packed_stream)
        if is_error(compressed_size):
            free_compression_context(cctx)
            return False

        # 6. Write to file
        write_file(output_path, output_buffer, compressed_size)
    finally:
        free_compression_context(cctx)

    return True

# Standard operation definitions
def create_compression_context(): ...
def get_hardware_concurrency(): ...
def set_compression_parameter(cctx, param, value): ...
def allocate_buffer(): ...
def parallel_for_chunked(data, func): ...
def swizzle_wxyz_to_xyzw(chunk): ...
def parallel_for_chunked_packed(data, func): ...
def quantize_and_pack_chunk(chunk): ...
def memcpy_bulk_attributes(dest, src): ...
def compress_data(cctx, dest, src): ...
def is_error(code): ...
def write_file(path, data, size): ...
def free_compression_context(cctx): ...
```

## Operating characteristics
*   **Performance:** Exporting a 3.34M Gaussian model (SH3) to SPZ v4 drops from 10.9 seconds to 4.15 seconds in-app [S1, unofficial]. Saving a 3.3M-splat model to `.spz` takes ~4 seconds compared to the previous 11 seconds [S1, unofficial]. This represents a ~2.6x speedup [S1, unofficial].
*   **Memory:** No significant change in memory footprint; the optimization focuses on CPU utilization [S1, unofficial]. The pre-compression stream size is unchanged [S1, unofficial].
*   **File Size:** The resulting file size is within 1% of the previous implementation's size [S1, unofficial].
*   **Correctness:** The packed pre-compression stream is bit-identical to the previous implementation, verified by hash [S1, unofficial]. Loading old and new exports yields bit-identical tensors for all six attributes, verified tensor-by-tensor [S1, unofficial].
*   **Limitations:** The optimization only applies to the SPZ v4 export path [S1, unofficial]. The legacy v3 gzip export path is untouched and unaffected [S1, unofficial]. If the compression library is compiled without multi-thread support, performance reverts to the single-threaded baseline [S1, unofficial].

## Background
This optimization was introduced in Pull Request #1937 to the LichtFeld-Studio repository by MrNeRF [S1, unofficial]. It addresses the CPU bottleneck in the export pipeline of 3D Gaussian Splatting scenes, leveraging modern multi-core CPUs to accelerate the packing and compression phases [S1, unofficial]. The changes were merged into the master branch on September 1, 2026 [S1, unofficial].

## Sources
[S1] SPZ export is 2.6x faster, https://github.com/MrNeRF/LichtFeld-Studio/pull/1937, fetched 2026-11-06 (unofficial)
