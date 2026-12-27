# Farthest Point Sampling Initialization

Also called: Farthest Point Sampling, Furthest Point Sampling, FPS, FurthestSampling

## Overview
Farthest Point Sampling Initialization is a method for initializing the positions of primitives in a point cloud by iteratively selecting points that are maximally distant from previously selected ones, ensuring uniform spatial coverage [S1][S2, S3, unofficial]. It differs from its parent, Farthest Point Sampling (FPS), by specifically targeting the initialization phase of volumetric primitives (such as Gaussians or Surfels) rather than general convolution weight placement, often coupled with specific scale initialization strategies based on nearest-neighbor distances within the sampled sequence [S1].

## How it works
**Inputs and Outputs:**
- Input: A point cloud $X = \{x_0, \dots, x_{N-1}\}$ where each $x_i \in \mathbb{R}^3$ [S1][S2, S3, unofficial].
- Input: An integer $K$ (or `npoint`), the number of points to sample [S2, S3, unofficial].
- Input (Batched): Offset arrays `offset` of shape $(B+1)$ and `new_offset` of shape $(B+1)$ defining batch boundaries for $B$ batches [S2, unofficial].
- Output: An array `idx` of shape $(K)$ storing the indices of the selected points [S2, unofficial].

**Data Structures:**
- `distance` array: Stores the minimum squared Euclidean distance from each point to the set of already sampled points, initialized to a large value (e.g., $10^{10}$ or infinity) [S2, S3, unofficial].
- `idx` array: Stores the indices of the selected points [S2, unofficial].
- `tmp` array (CUDA): Temporary tensor for tracking minimum distances during parallel reduction [S2, unofficial].
- Shared memory (CUDA): `dists` (float) and `dists_i` (int) arrays of size `block_size` for parallel reduction [S2, unofficial].

**Algorithm Steps:**
1. **Initialization:** Initialize the `distance` array of size $N$ with a large value (e.g., $10^{10}$) [S2, S3, unofficial]. Select a starting point $I_0$. Implementations vary: some pick a random index [S3, unofficial], while CUDA kernels initialize it to the first point of the current batch (`idx[start_m] = start_n`) [S2, unofficial]. Set `idx[0] = I_0` [S2, S3, unofficial].
2. **Iteration:** For $i$ from 1 to $K-1$:
   a. **Distance Update:** Compute the squared Euclidean distance from every point $x_k$ to the most recently selected point $x_{I_{i-1}}$ [S2, S3, unofficial]. Update the `distance` array:
      $$ \text{distance}[k] = \min(\text{distance}[k], \| x_k - x_{I_{i-1}} \|^2) $$
      for all $k \notin \{I_0, \dots, I_{i-1}\}$ [S1][S2, S3, unofficial].
   b. **Selection:** Find the index $I_i$ that maximizes the `distance` array:
      $$ I_i = \arg\max_{k \notin \{I_0, \dots, I_{i-1}\}} \text{distance}[k] $$
      [S1][S2, S3, unofficial].
   c. **Record:** Set `idx[i] = I_i` [S2, S3, unofficial].
3. **Scale Initialization (Contextual):** After sampling, the scale for primitive $i$ at $x_{I_i}$ can be initialized based on the nearest neighbor distance within the sampled set:
   $$ \text{scale}_i \propto \min_{0 \le j < i} d(x_{I_i}, x_{I_j}) $$
   This creates a hierarchy where earlier samples are larger [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def farthest_point_sampling_initialization(xyz, npoint):
    """
    xyz: List of tuples/lists of shape (N, 3) containing point coordinates.
    npoint: int, number of points to sample.
    Returns: idx, list of shape (npoint) containing indices of sampled points.
    """
    N = len(xyz)
    if npoint > N:
        npoint = N  # Handle edge case [G]
    
    # Initialize distance array to a large value [S2, S3, unofficial]
    distance = [1e10] * N
    visited = [False] * N
    
    # Pick first point: random or first index [S3, unofficial][S2, unofficial]
    import random
    farthest = random.randint(0, N - 1)
    idx = [0] * npoint
    idx[0] = farthest
    visited[farthest] = True
    
    for i in range(1, npoint):
        last_point = xyz[idx[i-1]]
        last_sq = sum(c * c for c in last_point)
        
        # Compute squared distances and update minimums [S2, S3, unofficial]
        for k in range(N):
            if visited[k]:
                continue
            d2 = sum((xyz[k][j] - last_point[j]) ** 2 for j in range(3))
            if d2 < distance[k]:
                distance[k] = d2
        
        # Find the unvisited point with the maximum minimum distance [S1]
        best_dist = -1.0
        best_idx = -1
        for k in range(N):
            if not visited[k] and distance[k] > best_dist:
                best_dist = distance[k]
                best_idx = k
        idx[i] = best_idx
        visited[best_idx] = True
        
    return idx
```

**Parameters:**
- `npoint` (or $K$): The number of points to sample [S2, S3, unofficial].
- `block_size` (CUDA): Number of threads per block for the CUDA kernel. Supported values are powers of 2 from 2 to 1024 [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Degenerate Input:** If $N < K$, the algorithm samples all points [G].
- **Precision:** Squared Euclidean distance is used to avoid square roots, but large coordinate values can lead to overflow or precision loss; clamping is standard practice [G].
- **Boundary Conditions:** In batched processing, offsets must correctly delineate points belonging to each batch to avoid cross-batch distance calculations [S2, unofficial].

## Subtopics

### Batched FPS
Extends the method to process multiple point clouds simultaneously using offset arrays and parallel reduction in CUDA [S2, unofficial].

### Scale-Aware Initialization
Combines FPS with nearest-neighbor distance analysis to initialize primitive scales, creating a multi-resolution hierarchy [S1].

## Operating characteristics
- **Time Complexity:** $O(K \cdot N)$ per batch, where $K$ is the number of sampled points and $N$ is the total number of points [S2, S3, unofficial].
- **Memory Complexity:** $O(N)$ for the distance array [S3, unofficial], plus $O(\text{block\_size})$ shared memory in CUDA implementations [S2, unofficial].
- **Strengths:** Ensures uniform spatial coverage and prevents primitive clustering [S1][S3, unofficial].
- **Limitations:** Computationally expensive for very large $N$ and $K$ [S2, S3, unofficial].

## Background
Farthest Point Sampling was introduced as a standard method for point cloud downsampling and initialization in deep learning for 3D data [S1][S2, S3, unofficial]. It is used in 4D Gaussian Splatting and Gaussian-JEPA to initialize the positions of Gaussians from input point clouds [S2, S3, unofficial]. In the context of Neurally-Textured Surfels, it is used to initialize primitive positions for efficient volume rendering [S1].

## Sources
[S1] Nexels: Neurally-Textured Surfels for Real-Time Novel View Synthesis with Sparse Primitives, https://doi.org/10.1007/978-3-032-37531-5_9, fetched 2026-10-28
[S2] LogosIntelligenceLab/4d-gaussian-splatting, https://github.com/LogosIntelligenceLab/4d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S3] Amazingren/Gaussian-JEPA, https://github.com/Amazingren/Gaussian-JEPA, fetched 2026-10-27 (unofficial)
