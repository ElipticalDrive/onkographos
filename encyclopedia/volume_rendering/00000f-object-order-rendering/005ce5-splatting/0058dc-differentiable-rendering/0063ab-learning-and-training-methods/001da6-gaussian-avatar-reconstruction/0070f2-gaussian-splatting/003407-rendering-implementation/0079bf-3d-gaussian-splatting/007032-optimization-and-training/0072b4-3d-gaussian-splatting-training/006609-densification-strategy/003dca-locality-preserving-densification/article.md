# Locality-preserving Densification

Also called: Z-ordering for Gaussians

## Overview
Locality-preserving densification addresses the memory layout bottleneck introduced during the densification phase of 3D Gaussian Splatting, where adding new primitives to the end of parameter buffers causes spatially close Gaussians to be stored far apart in memory [S1, unofficial]. By reordering Gaussians in parameter buffers based on their 3D spatial proximity using Z-ordering (Morton order), the method ensures that neighboring Gaussians in 3D space are also close in memory, thereby improving memory access coalescing [S1, unofficial]. This technique sets itself apart from standard densification by optimizing the data structure layout rather than the primitive generation logic, specifically targeting the reduction of warp divergence and cache misses during rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The current set of $N$ 3D Gaussians with their parameter buffers [S1, unofficial].
*   **Output:** A permuted set of Gaussians where the indices in the parameter buffers are reordered such that spatial locality is preserved [S1, unofficial].

**Data Structures:**
*   **Gaussian Buffer:** The existing contiguous parameter buffer storing Gaussian attributes (position, scale, rotation, opacity, SH coefficients) [S1, unofficial].

**Steps:**
1.  **Trigger Check:** Determine if the current training iteration $t$ is a multiple of the Z-ordering frequency $\tau$ [S1, unofficial].
2.  **Key Generation:** For each Gaussian $i$, compute a Z-order (Morton) key from its 3D position [S1, unofficial].
3.  **Sorting:** Sort the Gaussians based on their Z-order keys [S1, unofficial].
4.  **Buffer Reorganization:** Reorder the entries in the Gaussian parameter buffers according to the sorted order [S1, unofficial].
5.  **Backward Pass Compatibility:** Ensure the rendering pipeline uses a per-Gaussian backward pass to avoid heightened atomic contention [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def morton_encode(x, y, z):
    """Interleave bits of three 10-bit coordinates to form a Morton code [G]."""
    def spread(n):
        n = (n | (n << 16)) & 0x0000000000FF0000000000FF
        n = (n | (n << 8))  & 0x000000000000FF0000000000FF
        n = (n | (n << 4))  & 0x00000000000F00F00000000F
        n = (n | (n << 2))  & 0x000000000030C30C00000003
        n = (n | (n << 1))  & 0x000000000092492400000009
        return n
    return spread(x) | (spread(y) << 1) | (spread(z) << 2)

def apply_z_ordering(gaussians, iteration, frequency=5000):
    """
    Reorders Gaussians in the buffer based on 3D spatial locality using Z-ordering.
    
    Args:
        gaussians: List of Gaussian objects with attributes:
                   - pos: tuple of 3 floats normalized to [0, 1]
                   - scale: tuple of 3 floats
                   - rotation: tuple of 4 floats (quaternion)
                   - opacity: float
                   - sh: tuple of SH coefficients
        iteration: Current training iteration number.
        frequency: Interval in iterations to apply Z-ordering.
        
    Returns:
        None (modifies gaussians list in place)
    """
    if iteration % frequency != 0:
        return

    n = len(gaussians)
    if n == 0:
        return

    # Step 1: Generate Z-order keys for all Gaussians
    # Positions are assumed to be normalized to [0, 1] range for consistent key generation [G]
    keys = []
    for g in gaussians:
        ix = int(g.pos[0] * 1023)
        iy = int(g.pos[1] * 1023)
        iz = int(g.pos[2] * 1023)
        keys.append(morton_encode(ix, iy, iz))

    # Step 2: Sort indices based on keys
    indices = sorted(range(n), key=lambda i: keys[i])

    # Step 3: Reorder Gaussian attributes in-place
    gaussians[:] = [gaussians[i] for i in indices]
```

**Parameters:**
*   **Frequency ($\tau$):** The number of iterations between Z-ordering applications. The recommended value is 5000 iterations [S1, unofficial].
*   **Bit Depth:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Atomic Contention:** Z-ordering is effective only when used with a per-Gaussian backward pass. If the original backward pass with numerous atomic operations is used, Z-ordering heightens atomic contention, negating benefits [S1, unofficial].
*   **Small Scene Size:** Repeated Z-ordering slows down training when the number of Gaussians is small due to a massive increase in atomic contention in the alpha blending backward pass (false sharing) [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The Z-ordering step itself has a computational cost of approximately 4 ms per million Gaussians [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Reduces warp divergence and cache misses, resulting in faster training when scenes contain many Gaussians [S1, unofficial]. It is particularly effective in outdoor scenes where the number of Gaussians can reach 3.8M compared to 1.3M in indoor scenes [S1, unofficial].
*   **Strengths:** Improves memory access coalescing, reduces cache misses, and accelerates training for large-scale scenes [S1, unofficial].
*   **Limitations:** Ineffective or detrimental for small scenes due to overhead and atomic contention. Requires a per-Gaussian backward pass to avoid increased atomic contention [S1, unofficial].
*   **When to Use:** Use when training scenes with a large number of Gaussians and when using a per-Gaussian backward pass [S1, unofficial].
*   **When Not to Use:** Avoid for small scenes or when using the original backward pass with atomic operations [S1, unofficial].

## Background
Locality-preserving densification, also known as Z-ordering for Gaussians, was introduced in the context of optimizing 3D Gaussian Splatting training [S1, unofficial]. It addresses the memory layout issues that arise during the densification process, where new Gaussians are added to the end of parameter buffers, leading to uncoalesced memory accesses [S1, unofficial]. The method leverages Z-ordering (Morton order) to spatially sort Gaussians, ensuring that neighboring Gaussians in 3D space are also close in memory [S1, unofficial]. This optimization is part of a broader effort to improve the training efficiency of 3D Gaussian Splatting, including fusing backward and optimizer steps [S1, unofficial].

## Sources
[S1] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26 (unofficial)
