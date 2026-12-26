# In-block shuffle and coalesced mapping

Also called: Coalesced Cluster-wise Mapping, In-block shuffle radix counting with coalesced cluster-wise mapping, Modified non-coalesced element-wise mapping

## Overview
This method modifies the shuffle steps of radix sorting to achieve coalesced memory access, addressing the performance penalty of random-like scattering patterns in global memory writes [S1, unofficial]. It sets itself apart from standard element-wise mapping by performing local shuffling in shared memory to cluster same-radix elements, followed by a coalesced cluster-wise mapping to global memory, ensuring that the $i$-th thread outputs data to the $i$-th position in a 128-byte aligned region [S1, unofficial].

## How it works
**Inputs:** An array of values (and optionally indices) residing in global memory, partitioned into blocks processed by a thread block [S1, unofficial].
**Outputs:** The sorted array in global memory [S1, unofficial].
**Data Structures:**
*   **Shared Memory Buffer:** A temporary buffer sized to hold one block of data [S1, unofficial].
*   **Cluster Start Positions:** An array storing the global memory offset of the first element for each unique radix combination (cluster) present in the block [S1, unofficial]. The size of this array equals the number of unique radix combinations [S1, unofficial].

**Algorithm Steps:**
The procedure is executed per radix digit pass [S1, unofficial]. Let $N$ be the number of elements in the block, $B$ be the block size (number of threads), and $R$ be the radix size (number of possible digit values) [S1, unofficial].

1.  **Read to Shared Memory:** All threads in the block read their assigned elements from global memory into the shared memory buffer [S1, unofficial].
2.  **Compute Cluster Start Positions:** Compute the starting global memory offset for each radix cluster and determine the corresponding thread index for coalesced output [S1, unofficial]. Only the start position of the *first* element in each cluster is stored [S1, unofficial]. The position of subsequent elements in the same cluster is defined implicitly based on the mapping position of the first number in the cluster [S1, unofficial].
3.  **Coalesced Cluster-wise Mapping:** Each thread outputs its corresponding data to the global memory output in parallel, once for each radix combination [S1, unofficial]. Reorder numbers in shared memory before outputting to global memory to ensure consecutive numbers with the same radix bits move to successive positions [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_radix(value, radix_size):
    return value & (radix_size - 1)

def sync_threads():
    pass  # [G] Standard thread block synchronization barrier

def get_thread_id():
    return 0  # [G] Standard GPU thread identifier

def in_block_shuffle_coalesced_mapping(block_data, global_out, cluster_starts, RADIX_SIZE, BLOCK_SIZE):
    tid = get_thread_id() % BLOCK_SIZE
    # Step 1: Read data in block to shared memory
    shared_mem = [0] * BLOCK_SIZE
    shared_mem[tid] = block_data[tid]
    sync_threads()

    # Step 2: Compute the position of first elements in a cluster and corresponding thread
    radix_counts = [0] * RADIX_SIZE
    for i in range(BLOCK_SIZE):
        r = extract_radix(block_data[i], RADIX_SIZE)
        radix_counts[r] += 1
    cluster_starts[0] = 0
    for r in range(1, RADIX_SIZE):
        cluster_starts[r] = cluster_starts[r-1] + radix_counts[r-1]

    r = extract_radix(block_data[tid], RADIX_SIZE)
    offset = 0
    for k in range(tid):
        if extract_radix(block_data[k], RADIX_SIZE) == r:
            offset += 1
    global_dest = cluster_starts[r] + offset
    target_tid = global_dest % BLOCK_SIZE
    temp_shared = [0] * BLOCK_SIZE
    temp_shared[target_tid] = shared_mem[tid]
    sync_threads()

    # Step 3: Each thread outputs corresponding data to global memory output
    r = extract_radix(temp_shared[tid], RADIX_SIZE)
    global_out[cluster_starts[r] + tid] = temp_shared[tid]
    sync_threads()
```

**Parameters:**
*   **Alignment Requirement:** Global memory output must be 128-byte aligned to satisfy the coalesced writing condition [S1, unofficial].
*   **Radix Size:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Memory Footprint:** By storing only the first position of each cluster, the memory footprint for tracking positions is reduced compared to storing all mapping positions [S1, unofficial].
*   **Stability Assumption:** The method relies on the stability of the LSD radix sort, which preserves the order of numbers with the same radix combination bits [S1, unofficial].
*   **Shared Memory Usage:** The technique exploits shared memory to achieve both coalesced reading and writing, making the local shuffle fast and efficient [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method adds an $O(N)$ shuffling step in shared memory but reduces the global memory write latency by ensuring coalesced accesses [S1, unofficial].
*   **Memory Complexity:** Requires $O(N)$ shared memory for the block data and $O(R)$ shared memory for cluster start positions, where $R$ is the radix size [S1, unofficial].
*   **Performance:** Provides a 50% performance improvement on graphics cards supporting CUDA 1.0 and 1.1 (e.g., G80 and GeForce Quadro FX generation) [S1, unofficial]. On newer cards (e.g., GTX 280), it provides a 10% improvement [S1, unofficial].
*   **Strengths:** Significantly reduces the penalty of non-coalesced writing, which can account for up to 36% of sorting time in standard implementations [S1, unofficial].
*   **Limitations:** Requires additional logic to compute cluster start positions and implicit offsets [S1, unofficial].

## Background
This technique was proposed to address the inefficiency of random-like scattering patterns in GPU radix sorting, which lead to non-coalesced writing [S1, unofficial]. It is based on the observation that LSD radix sorting is stable, preserving the order of numbers with the same radix combination bits [S1, unofficial]. The method is implemented as an implicit four-way radix counting with an additional in-block shuffle step [S1, unofficial]. Index sorting requires an additional shuffle step for indices, exacerbating cache-misses and memory bandwidth requirements [S1, unofficial].

## Sources
[S1] Fast 4-way parallel radix sorting on GPUs, https://www.sci.utah.edu/~csilva/papers/cgf.pdf, fetched 2026-10-29 (unofficial)
