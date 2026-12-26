# Progressive Slicing I/O System


## Overview
An I/O access model for rendering arbitrary planar slices through a volume dataset, using a fixed-size memory cache, asynchronous I/O, and compressed disk storage to provide instant coarse resolution and progressive refinement [S1]. It differs from standard streaming by leveraging the hierarchical Z-order index remapping to map arbitrary 2D slice samples to specific disk blocks, allowing the system to resolve lower-resolution blocks first and progressively refine the image as higher-resolution data arrives [S1].

## How it works
**Inputs:**
1. A planar slice defined as a set of point samples on a 2D grid with arbitrary orientation within the 3D volume [S1].
2. The hierarchical Z-order index hierarchy parameters, including a blocking factor of 64KB [S1].
3. A fixed-size memory cache [S1].

**Outputs:**
1. An output texture filled with sample values, updated progressively as data arrives [S1].

**Data Structures:**
*   **Disk Storage:** A compressed file format with associated metadata [S1]. The data is distributed into blocks of a fixed size, with the first block being slightly larger to accommodate the distribution logic [S1].
*   **Memory Cache:** A fixed-size buffer holding decompressed blocks [S1].
*   **I/O Queue:** A queue of asynchronous I/O requests [S1].
*   **Pending Points:** A set of sample points waiting for their data block to be resolved [S1].

**Steps:**
1. **Slice Definition:** Define the planar slice as a set of point samples on a 2D grid with arbitrary orientation [S1].
2. **Index Conversion:** For each sample point, convert its spatial coordinates into a hierarchical Z-order index [S1].
3. **Block Mapping:** Convert the hierarchical Z-order index into a virtual block number and a local index within that block via simple division [S1].
4. **Cache Query:** Query the virtual block number in the memory cache [S1].
5. **Cache Hit:** If the block is present in the cache, access the sample directly using the local index and return the value [S1].
6. **Cache Miss:** If the block is not in the cache, add an asynchronous I/O request for that block to the I/O queue and mark the point as pending [S1].
7. **Processing Loop:** Continue processing points until all points are resolved (including pending ones) or a predetermined time limit is exceeded [S1].
8. **Asynchronous Fetch:** I/O threads read compressed blocks from disk, decompress them into the cache, and resolve any sample points pending on that cache operation [S1].
9. **Rendering:** An interface thread determines the orientation and position of the current slice plane, sends planar requests to the I/O layer, and fills the output texture as data values return, allowing asynchronous display [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import time
import queue

def progressive_slice_io(slice_points, cache, io_queue, time_limit, block_size=65536):
    """
    Render a planar slice using progressive I/O.
    
    Args:
        slice_points: List of objects with attributes x, y, z, level, u, v.
        cache: Dictionary mapping block_number -> decompressed_block_data.
        io_queue: Queue for asynchronous I/O requests.
        time_limit: Maximum time in seconds to process this frame.
        block_size: Size of each data block in bytes (default 64KB) [S1].
        
    Returns:
        output_texture: 2D array filled with sample values.
    """
    pending_points = []
    resolved_points = set()
    start_time = time.time()
    # [G] Initialize output texture based on slice grid dimensions
    output_texture = [[None for _ in range(100)] for _ in range(100)] 
    
    while len(resolved_points) < len(slice_points) and (time.time() - start_time < time_limit):
        for point in slice_points:
            if point in resolved_points:
                continue
                
            # Step 2: Convert spatial coordinates to hierarchical Z-order index
            z_order_index = spatial_to_z_order(point.x, point.y, point.z, point.level)
            
            # Step 3: Convert Z-order index to virtual block number and local index via simple division
            block_number = z_order_index // block_size
            local_index = z_order_index % block_size
            
            # Step 4: Query cache
            if block_number in cache:
                # Step 5: Cache hit
                block_data = cache[block_number]
                sample_value = block_data[local_index]
                output_texture[point.u][point.v] = sample_value
                resolved_points.add(point)
            else:
                # Step 6: Cache miss
                if block_number not in io_queue.queue:
                    io_queue.put(block_number)
                pending_points.append(point)
        
        # Step 8: Process I/O queue (simulated asynchronous fetch)
        process_io_queue(io_queue, cache)
        
        # Resolve pending points if their blocks are now in cache
        for point in pending_points:
            if point in resolved_points:
                continue
            z_order_index = spatial_to_z_order(point.x, point.y, point.z, point.level)
            block_number = z_order_index // block_size
            local_index = z_order_index % block_size
            if block_number in cache:
                block_data = cache[block_number]
                sample_value = block_data[local_index]
                output_texture[point.u][point.v] = sample_value
                resolved_points.add(point)
        
        pending_points = [p for p in pending_points if p not in resolved_points]
        
        # Yield to allow I/O threads to progress
        time.sleep(0)
        
    return output_texture

def spatial_to_z_order(x, y, z, level):
    """
    Convert 3D spatial coordinates to a hierarchical Z-order index.
    [G] The exact encoding algorithm is not provided in the sources; it relies on the parent method's Z-order logic.
    """
    # Standard Z-order interleaving of coordinates would be implemented here
    return (x << 2) | (y << 1) | z # [G] Example interleaving for demonstration

def process_io_queue(io_queue, cache):
    """
    Process the I/O queue by reading compressed blocks from disk,
    decompressing them, and storing them in the cache.
    """
    while not io_queue.empty():
        block_number = io_queue.get()
        # [G] Standard OS I/O and decompression primitives
        compressed_data = read_from_disk(block_number)
        decompressed_data = decompress(compressed_data)
        cache[block_number] = decompressed_data

def read_from_disk(block_number):
    """Read compressed block from disk using standard OS I/O primitives [S1]."""
    # [G] Standard file read operation
    return b""

def decompress(data):
    """Decompress block data using threaded decompression [S1]."""
    # [G] Standard decompression operation
    return b""
```

**Parameters:**
*   **Block Size:** Arbitrarily selected to be 64KB in the implementation [S1].
*   **Time Limit:** Predetermined processing time limit for each frame [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The conversion from spatial coordinates to Z-order index must handle arbitrary orientations accurately [S1].
*   **Boundaries:** The first block may be slightly larger than subsequent blocks to accommodate the data distribution logic [S1].
*   **Performance:** The implementation lacks speculative prefetching and I/O pipelining (except for threaded decompression), meaning timings include full disk access and decompression time, providing a conservative baseline [S1].

## Operating characteristics
*   **Time Complexity:** Not explicitly stated, but depends on the number of points, cache hit rate, and I/O latency [S1].
*   **Memory Complexity:** Fixed-size memory cache [S1].
*   **Measured Performance:** The implementation provides instant coarse resolution and progressive improvement of the slice image [S1]. Timings include complete disk access time and data decompression time for each frame [S1].
*   **Strengths:** Instant coarse resolution, progressive refinement, efficient use of hierarchical indexing for arbitrary slice orientations [S1].
*   **Limitations:** Lack of speculative prefetching and I/O pipelining (beyond threaded decompression) [S1].
*   **When to Use:** Real-time exploration of very large regular grids where arbitrary slice orientations are required and progressive refinement is acceptable [S1].
*   **When Not to Use:** When low-latency full-resolution access is required without progressive refinement, or when speculative prefetching is critical for performance [S1].

## Background
The method demonstrates the utility of the hierarchical Z-order indexing scheme for the computation and display of arbitrary slices [S1]. It was implemented for Unix and Windows operating systems using standard OS I/O primitives [S1].

## Sources
[S1] Global Static Indexing for Real-Time Exploration of Very Large Regular Grids, https://digital.library.unt.edu/ark:/67531/metadc1413346/?q=ray-grid traversal, fetched 2026-10-28
