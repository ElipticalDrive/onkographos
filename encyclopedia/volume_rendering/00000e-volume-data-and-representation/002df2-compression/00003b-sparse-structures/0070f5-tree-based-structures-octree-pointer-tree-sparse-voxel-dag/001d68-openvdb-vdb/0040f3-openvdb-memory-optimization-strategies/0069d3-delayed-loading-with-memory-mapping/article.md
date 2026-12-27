# Delayed Loading with Memory Mapping

Also called: Lazy Grid Loading, Mapped File I/O

## Overview
Delayed Loading with Memory Mapping is an OpenVDB strategy that minimizes memory usage by mapping VDB files into virtual memory instead of reading all grids into RAM immediately [S1, unofficial]. It enables on-demand access to grid data, allowing the system to maintain grid topology in memory while keeping the bulk of the data on storage [S1, unofficial]. It builds on [OpenVDB Memory Optimization Strategies](10351-openvdb-memory-optimization-strategies.md) by addressing the overhead of broad tile initialization through file-level mapping [G].

## How it works
**Inputs and Outputs:**
- Input: A path to a VDB file [S1, unofficial].
- Output: A stream object that provides access to the file contents, backed either by a direct file read or a memory-mapped buffer [S1, unofficial].

**Data Structures:**
- `std::ifstream`: Standard binary file stream used for direct reading when delayed loading is disabled or when a temporary file copy fails [S1, unofficial].
- `MappedFile`: A wrapper class that manages the memory mapping of a file and handles temporary file cleanup via an `autoDelete` flag [S1, unofficial].
- `TempFile`: A temporary storage location used to copy small files to prevent corruption from concurrent modification [S1, unofficial].
- `std::istream`: The unified interface used by the rest of the OpenVDB library to read data from either the direct stream or the mapped buffer [S1, unofficial].

**Numbered Steps:**
1. Check if delayed loading is enabled globally via `Archive::isDelayedLoadingEnabled()` [S1, unofficial].
2. If delayed loading is disabled, open a standard `std::ifstream` in binary mode [S1, unofficial].
3. If delayed loading is enabled, retrieve the file size and compare it against `copyMaxBytes()` [S1, unofficial].
4. If the file size is less than `copyMaxBytes()`, attempt to copy the file to a temporary location using `TempFile` [S1, unofficial].
5. If the copy fails, log a warning and fall back to direct reading via `std::ifstream` [S1, unofficial].
6. If the file size is greater than or equal to `copyMaxBytes()`, skip the copy and set the temporary file flag to false [S1, unofficial].
7. Create a `MappedFile` instance using the file path (original or temporary) and the temporary file flag [S1, unofficial].
8. Create a buffer from the `MappedFile` instance [S1, unofficial].
9. Construct a new `std::istream` using the buffer [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
- `DEFAULT_COPY_MAX_BYTES`: 500,000,000 bytes (500 MB). Threshold for copying files to a temporary location. Overridable via environment variable `OPENVDB_DELAYED_LOAD_COPY_MAX_BYTES` [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Concurrent Modification:** If the source file is modified while being memory-mapped, reads may be corrupted [S1, unofficial].
- **File Size Threshold:** Files smaller than the threshold are copied to a temporary file; files larger than or equal to the threshold are mapped directly [S1, unofficial].
- **Temporary File Cleanup:** Temporary files created for small files must be automatically deleted when the mapping object is destroyed, handled by the `autoDelete` flag in the C++ implementation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load_vdb_file(filename, delay_load=True):
    """Loads a VDB file using delayed loading with memory mapping if enabled."""
    # Check global delayed loading setting
    if not delay_load or not is_delayed_loading_enabled():
        return open(filename, 'rb')

    is_temp_file = False
    fname = filename
    file_size = os.path.getsize(filename)
    copy_max_bytes = get_copy_max_bytes()

    if file_size < copy_max_bytes:
        try:
            temp_file = tempfile.NamedTemporaryFile(delete=False)
            with open(filename, 'rb') as src:
                temp_file.write(src.read())
            fname = temp_file.name
            is_temp_file = True
        except Exception:
            logging.warning(f"Failed to copy file {filename}, falling back to direct read")
            return open(filename, 'rb')
    else:
        is_temp_file = False

    # Create memory mapping
    fd = os.open(fname, os.O_RDONLY)
    buffer = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    os.close(fd)
    stream = io.BytesIO(buffer)

    return stream
```

## Subtopics

### [Deferred Leaf Loading](22354-deferred-leaf-loading.md)
Deferred Leaf Loading is a memory optimization strategy for OpenVDB that delays the loading of compressed voxel data (`mLeafDAT`) from disk into RAM until the actual voxel values are required for computation. It builds on Delayed Loading with Memory Mapping by encoding file offsets directly into the tree structure, allowing the system to maintain grid topology in memory while keeping the bulk of the data on storage. This approach significantly reduces the in-memory footprint, particularly for large volumes that are partially culled by the camera frustum or dominated by early ray termination.

### Out-of-Core VDB Storage
Out-of-Core VDB Storage is a storage mode for VDB where data is stored on disk and loaded into memory on demand, supporting load-on-read applications like volume rendering but not dynamic topology or stencil-based finite-difference computations [S2, unofficial]. Configuration `[Hash,5,4,3]` uses a smaller tree structure compared to `[Hash,4,3,2]`, resulting in a smaller memory footprint for out-of-core storage [S2, unofficial]. At resolution $16,384^3$, the out-of-core `[Hash,5,4,3]` VDB uses 468.2 MB, compared to 6,722.9 MB for in-core storage [S2, unofficial]. Out-of-core VDB configurations have a memory footprint almost an order of magnitude smaller than in-core configurations, whereas in-core VDB is less than twice the size of DT-Grid [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Memory usage is proportional to the size of the grid topology and metadata, plus the size of any data pages currently mapped or loaded into RAM [G].
- Time complexity for access is $O(1)$ for topology traversal, but I/O latency is introduced when unmapped pages are accessed [G].

**Measured Performance:**
- At resolution $16,384^3$, out-of-core storage reduces memory usage from 6,722.9 MB (in-core) to 468.2 MB [S2, unofficial].
- Out-of-core configurations are almost an order of magnitude smaller than in-core configurations [S2, unofficial].

**Scaling:**
- Scales well to very large volumes that exceed available RAM, limited only by disk I/O bandwidth and OS page cache efficiency [G].

**Strengths and Limitations:**
- **Strengths:** Drastically reduces RAM usage for large, sparse volumes [G].
- **Limitations:** Does not support dynamic topology changes or stencil-based finite-difference computations [S2, unofficial]. Concurrent modification of the source file can cause corruption if not handled by the temporary file copy mechanism [S1, unofficial].

**When to Use:**
- Use for large, static volumes in load-on-read applications like volume rendering [S2, unofficial].
- Use when memory is constrained and the volume is too large to fit in RAM [G].

**When Not to Use:**
- Do not use for dynamic simulations requiring frequent topology changes or stencil-based computations [S2, unofficial].
- Do not use if the source file is being actively modified by another process and the temporary file copy mechanism is not sufficient or disabled [S1, unofficial].

## Background
Delayed Loading with Memory Mapping is part of the OpenVDB library's memory optimization strategies [G]. It was introduced to address the high memory overhead associated with loading large sparse volumes [G]. The technique leverages the operating system's virtual memory management to map file contents directly into the process's address space, avoiding the need to read the entire file into a contiguous buffer in RAM [S1, unofficial]. This approach is particularly relevant for applications like visual effects and scientific visualization, where large datasets are common and memory efficiency is critical [G].

## Sources
[S1] GitHub - openvdbdev/openvdb, https://github.com/openvdbdev/openvdb, fetched 2026-10-27 (unofficial)
[S2] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
