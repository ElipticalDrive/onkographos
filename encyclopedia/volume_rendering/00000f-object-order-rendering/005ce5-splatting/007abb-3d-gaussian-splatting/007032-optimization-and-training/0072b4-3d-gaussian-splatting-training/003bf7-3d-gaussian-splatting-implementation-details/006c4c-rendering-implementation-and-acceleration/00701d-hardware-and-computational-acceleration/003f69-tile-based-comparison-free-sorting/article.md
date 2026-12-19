# Tile-Based Comparison-Free Sorting

Also called: Comparison-Free Depth Sorting, Tile-Local Sorting

## Overview
Tile-Based Comparison-Free Sorting restricts the depth sorting of 3D Gaussians to individual screen-space tiles to avoid global synchronization, reduce hardware complexity, and achieve fixed latency per output [S1]. Unlike global sorting methods that incur high memory overhead and variable latency, this method uses a comparison-free algorithm with $\langle \text{tile-id}, \text{depth} \rangle$ keys to match the front-to-back $\alpha$-blending requirement deterministically [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ 3D Gaussians projected to screen space, each with a tile identifier and an $n$-bit depth value [S1].
*   **Output:** The Gaussians sorted in front-to-back order within each tile [S1].

**Data Structures:**
*   **Element Vector Table (EVT):** A vector of size $N$ initialized to all 1s [S1]. It tracks unsorted elements; a value of 0 indicates the element has been selected as the Largest Element (LE) in a previous iteration [S1].
*   **Sorting Keys:** Each Gaussian is associated with a key $\langle \text{tile-id}, \text{depth} \rangle$ [S1]. Sorting is performed locally within each tile [S1].

**Parameters:**
*   $N$: Number of Gaussian points in the tile [S1].
*   $n$: Number of bits in the depth value [S1].
*   $k$: Number of parallel clusters in the hardware implementation [S1].

**Algorithm Steps:**
The sorting process identifies the Largest Element (LE) iteratively $N$ times [S1]. In each iteration, the LE is removed from the pool of unsorted elements (by setting its EVT entry to 0) and appended to the sorted list [S1].

1.  **Initialization:** Initialize the EVT of size $N$ with all 1s [S1].
2.  **Concurrent Phase:** Partition the $N$ elements into $k$ parallel clusters [S1]. Process bits starting from the most significant bit (MSB) to the least significant bit (LSB) [S1]. For each bit position, filter out smaller values using bitwise AND operations and multiplexer-based selection within cascaded blocks [S1]. Skip the sign bit operation because near-plane culling excludes points with depth $< 0$, ensuring the sign bit is always 0 [S1].
3.  **Sequential Phase:** Pass the outputs from the concurrent clusters to a linear array of $k$ cascaded blocks [S1]. Refine the selection to identify the single Largest Element (LE) among the currently unsorted elements (where EVT is 1) [S1].
4.  **Data Conflict Resolution:** If multiple elements have the same maximum depth value, the concurrent/sequential logic might return multiple candidates [S1]. To resolve this and ensure a single LE is selected, apply the bitwise operation to the candidate mask $Fo$: $FO_{NEW} = Fo \& (\sim Fo + 1'b1)$ [S1]. This ensures deterministic selection among duplicates [S1].
5.  **Update and Iterate:** Set the EVT entry corresponding to the selected LE to 0 [S1]. Repeat steps 2–4 until the EVT contains all 0s, indicating all $N$ elements are sorted [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tile_based_comparison_free_sort(depths, N, n, k):
    """
    Sorts N Gaussians in a tile using comparison-free sorting.
    depths: List of n-bit integer depth values
    N: Number of Gaussians
    n: Bit width of depth
    k: Number of parallel clusters (hardware parameter)
    """
    # Initialize Element Vector Table (EVT) with 1s
    evt = [1] * N
    sorted_indices = []
    
    # Repeat N times to extract one Gaussian per iteration
    for _ in range(N):
        # Concurrent Phase: Identify candidates for Largest Element (LE)
        # Hardware: k parallel clusters process bits MSB to LSB via bitwise AND/mux cascades
        # Software equivalent: filter unsorted elements and find max depth
        unsorted = [i for i in range(N) if evt[i] == 1]
        if not unsorted:
            break
            
        max_depth = max(depths[i] for i in unsorted)
        le_candidates = [i for i in unsorted if depths[i] == max_depth]
        
        # Data Conflict Resolution: Handle duplicate depths
        if len(le_candidates) > 1:
            # Create bitmask of candidates
            Fo = sum(1 << idx for idx in le_candidates)
            # Apply conflict resolution formula to deterministically select one candidate
            Fo_new = Fo & (~Fo + 1)  # Isolates one bit per hardware spec
            # Find index of the isolated bit
            le_index = le_candidates[(Fo_new.bit_length() - 1) if Fo_new else 0]
        else:
            le_index = le_candidates[0]
            
        # Update EVT and append to sorted list
        evt[le_index] = 0
        sorted_indices.append(le_index)
        
    return sorted_indices
```

**Edge Cases and Pitfalls:**
*   **Duplicate Depths:** The algorithm must handle duplicate depth values [S1]. Without conflict resolution, multiple Gaussians might be identified as the LE simultaneously, leading to incorrect EVT updates [S1]. The bitwise formula $FO_{NEW} = Fo \& (\sim Fo + 1'b1)$ resolves this by deterministically selecting one candidate [S1].
*   **Sign Bit:** The sign bit of the depth value can be skipped in the comparison logic if near-plane culling ensures all valid depths are non-negative [S1].

## Subtopics

### Parallel Comparison-Free Sorting
A tile-based, comparison-free sorting algorithm for Gaussian points that uses an Element Vector Table (EVT) to identify the largest element (LE) in $O(N)$ deterministic cycles, avoiding the high memory overhead of radix sort [S1]. It employs concurrent and sequential phases with bitwise operations to filter elements, making it suitable for predictable hardware scheduling [S1].

## Operating characteristics
*   **Time Complexity:** The algorithm sorts $N$ elements in $O(N)$ deterministic cycles [S1].
*   **Memory Overhead:** Low hardware complexity compared to radix sort, which requires histograms, prefix sums, and scatters [S1].
*   **Latency:** Fixed per-output latency, avoiding the latency spikes associated with global synchronization in full-scene sorting [S1].
*   **Performance:** Achieves full-HD rendering at 129 FPS, offering 3× higher throughput and 5.98× smaller area compared to prior 3DGS accelerators like GSCore [S1].
*   **Strengths:** Deterministic scheduling and low gate count [S1].
*   **Limitations:** Requires careful handling of duplicate depths; performance depends on the number of parallel clusters $k$ [S1].

## Background
The method originates from hardware acceleration research for 3D Gaussian Splatting (3DGS), specifically addressing the bottleneck of sorting millions of Gaussian points [S1]. Traditional global sorting is resource-intensive and causes excess traffic and latency spikes in hardware [S1]. The approach builds on parallel comparison-free sorting algorithms [21, 22] (cited in [S1]) and was optimized for real-time rendering by skipping sign-bit operations and resolving data conflicts [S1].

## Sources
[S1] A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3683714, fetched 2026-10-27
