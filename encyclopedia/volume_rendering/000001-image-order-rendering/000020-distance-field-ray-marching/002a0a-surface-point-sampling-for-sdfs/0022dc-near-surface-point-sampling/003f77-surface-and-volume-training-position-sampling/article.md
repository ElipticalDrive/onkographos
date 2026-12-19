# Surface and Volume Training Position Sampling

Also called: Efficient Sampling of 3D Training Positions

## Overview
A method to distribute training positions for neural implicit surface reconstruction by combining uniform volume samples, uniform surface samples, and perturbed surface samples to ensure coverage of the object and its immediate vicinity [S1]. It differs from its parent, [Near-Surface Point Sampling](2910-near-surface-point-sampling.md), by explicitly partitioning the sample budget into three distinct categories (volume, surface, perturbed surface) with fixed ratios, rather than relying solely on static perturbation of uniform surface samples [S1].

## How it works
**Inputs:**
- A triangle mesh defining the target surface [S1].
- The bounding radius $r$ of the mesh [S1].
- Total number of training positions $N$ [S1].
- (Optional) An octree structure for NGLOD variants [S1].

**Outputs:**
- A set of $N$ 3D positions $\{x_i\}_{i=1}^N$ for training [S1].

**Data Structures:**
- **CDF Array:** A 1D array storing the cumulative distribution function of triangle areas [S1]. If the mesh has $T$ triangles, this array has size $T$ [S1]. The $i$-th entry stores $\sum_{j=0}^{i} A_j / \sum_{k=0}^{T-1} A_k$, where $A_j$ is the area of triangle $j$ [S1].
- **Triangle List:** Stores the vertices of each triangle to allow position reconstruction [S1].
- **Random Number Generator:** GPU implementation of PCG32 [S1].

**Steps:**

1.  **Preprocessing:**
    Compute the area $A_i$ for each triangle $i$ in the mesh [S1]. Normalize these areas to form a probability distribution and compute the Cumulative Distribution Function (CDF) array [S1]. Store the CDF in an array of size $T$ [S1].

2.  **Volume Sampling:**
    Generate $N_v = \lfloor N/8 \rfloor$ samples uniformly in the unit cube [S1]. Use a GPU implementation of PCG32 to generate uniform random numbers [S1].

3.  **Surface Sampling:**
    Generate $N_s = \lfloor 4N/8 \rfloor$ samples uniformly on the mesh surface [S1]. For each sample, generate a uniform random number $u \in [0, 1)$ [S1]. Perform a binary search on the CDF array to find the index $k$ such that $CDF[k-1] \le u < CDF[k]$ (handling boundaries appropriately) [S1]. This selects triangle $k$ proportional to its area [S1]. Sample a uniformly random position on triangle $k$ using standard sample warping [S1]. *Sample Warping Formula:* Let $r_1, r_2$ be uniform random numbers in $[0, 1)$ [G]. If $r_1 + r_2 > 1$, set $r_1 = 1 - r_1$ and $r_2 = 1 - r_2$ [G]. The position $p$ on a triangle with vertices $v_0, v_1, v_2$ is:
      $$ p = (1 - \sqrt{r_1}) v_0 + \sqrt{r_1}(1 - r_2) v_1 + \sqrt{r_1} r_2 v_2 $$
      [G]

4.  **Perturbed Surface Sampling:**
    Generate $N_p = \lfloor 3N/8 \rfloor$ samples perturbed from the surface [S1]. Generate a base surface sample position $p$ on the mesh [S1]. Generate a random 3D vector $\delta = (\delta_x, \delta_y, \delta_z)$ where each dimension is drawn independently from a logistic distribution with standard deviation $\sigma = r/1024$ [S1]. Add the random vector to the base position to obtain the final sample [S1].

**Parameters:**
- Volume sample ratio: $1/8$ of total training positions [S1].
- Surface sample ratio: $4/8$ of total training positions [S1].
- Perturbed surface ratio: $3/8$ of total training positions [S1].
- Logistic distribution standard deviation: $\sigma = r/1024$ [S1].

**Edge Cases and Pitfalls:**
- **Precision:** The binary search for triangle selection must handle floating-point precision issues at the boundaries of the CDF array [G].
- **Octree Boundaries:** In NGLOD variants, perturbed surface samples might fall outside the octree leaf nodes [S1]. However, the small standard deviation ($r/1024$) ensures this almost never happens, so no modification to the surface sampling routine is needed [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_training_positions(mesh, N, r):
    """
    Generate N training positions for neural implicit surface reconstruction [S1].
    
    Args:
        mesh: Object containing triangles (list of vertex indices) and vertices.
        N: Total number of training positions [S1].
        r: Bounding radius of the mesh [S1].
        
    Returns:
        positions: Array of shape (N, 3) containing the generated positions [S1].
    """
    triangles = mesh.triangles
    vertices = mesh.vertices
    num_triangles = len(triangles)
    
    # Step 1: Preprocessing - Compute CDF of triangle areas [S1]
    areas = np.zeros(num_triangles)
    for i, tri in enumerate(triangles):
        v0, v1, v2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas[i] = 0.5 * np.linalg.norm(cross)
    
    total_area = np.sum(areas)
    cdf = np.cumsum(areas / total_area)
    
    # Initialize output array
    positions = np.zeros((N, 3))
    
    # Step 2: Volume Sampling (1/8th) [S1]
    N_v = N // 8
    # Generate uniform random numbers in [0, 1) using PCG32 [S1]
    vol_samples = np.random.uniform(0, 1, (N_v, 3))
    positions[:N_v] = vol_samples
    
    # Step 3: Surface Sampling (4/8ths) [S1]
    N_s = 4 * N // 8
    # Generate random numbers for triangle selection [S1]
    tri_rand = np.random.uniform(0, 1, N_s)
    # Binary search to find triangle indices [S1]
    tri_indices = np.searchsorted(cdf, tri_rand)
    
    # Generate random numbers for position on triangle [G]
    r1 = np.random.uniform(0, 1, N_s)
    r2 = np.random.uniform(0, 1, N_s)
    
    # Sample warping [G]
    mask = (r1 + r2) > 1
    r1[mask] = 1 - r1[mask]
    r2[mask] = 1 - r2[mask]
    
    sqrt_r1 = np.sqrt(r1)
    one_minus_sqrt_r1 = 1 - sqrt_r1
    one_minus_r2 = 1 - r2
    
    # Get vertices for selected triangles
    v0_indices = np.array([triangles[i][0] for i in tri_indices])
    v1_indices = np.array([triangles[i][1] for i in tri_indices])
    v2_indices = np.array([triangles[i][2] for i in tri_indices])
    
    v0 = vertices[v0_indices]
    v1 = vertices[v1_indices]
    v2 = vertices[v2_indices]
    
    surf_samples = (
        one_minus_sqrt_r1[:, np.newaxis] * v0 +
        sqrt_r1[:, np.newaxis] * one_minus_r2[:, np.newaxis] * v1 +
        sqrt_r1[:, np.newaxis] * r2[:, np.newaxis] * v2
    )
    positions[N_v:N_v + N_s] = surf_samples
    
    # Step 4: Perturbed Surface Sampling (3/8ths) [S1]
    N_p = 3 * N // 8
    # Generate base surface samples [S1]
    tri_rand_p = np.random.uniform(0, 1, N_p)
    tri_indices_p = np.searchsorted(cdf, tri_rand_p)
    
    r1_p = np.random.uniform(0, 1, N_p)
    r2_p = np.random.uniform(0, 1, N_p)
    
    mask_p = (r1_p + r2_p) > 1
    r1_p[mask_p] = 1 - r1_p[mask_p]
    r2_p[mask_p] = 1 - r2_p[mask_p]
    
    sqrt_r1_p = np.sqrt(r1_p)
    one_minus_sqrt_r1_p = 1 - sqrt_r1_p
    one_minus_r2_p = 1 - r2_p
    
    v0_indices_p = np.array([triangles[i][0] for i in tri_indices_p])
    v1_indices_p = np.array([triangles[i][1] for i in tri_indices_p])
    v2_indices_p = np.array([triangles[i][2] for i in tri_indices_p])
    
    v0_p = vertices[v0_indices_p]
    v1_p = vertices[v1_indices_p]
    v2_p = vertices[v2_indices_p]
    
    surf_samples_p = (
        one_minus_sqrt_r1_p[:, np.newaxis] * v0_p +
        sqrt_r1_p[:, np.newaxis] * one_minus_r2_p[:, np.newaxis] * v1_p +
        sqrt_r1_p[:, np.newaxis] * r2_p[:, np.newaxis] * v2_p
    )
    
    # Generate logistic noise with std dev r/1024 [S1]
    # Logistic distribution with scale s has variance = pi^2 * s^2 / 3 [G]
    sigma = r / 1024.0
    s = sigma * np.sqrt(3) / np.pi
    noise = np.random.logistic(0, s, (N_p, 3))
    
    perturbed_samples = surf_samples_p + noise
    positions[N_v + N_s:] = perturbed_samples
    
    return positions
```

## Subtopics

### [Hybrid Voxel- and Surface-Guided Sampling](20870-hybrid-voxel-and-surface-guided-sampling.md)
A sampling strategy to improve training efficiency for neural implicit surface reconstruction in unconstrained Internet photo collections by reducing the search space from a unit bounding sphere to a sparse volume derived from Structure-from-Motion (SfM), and concentrating samples near the estimated surface. It differs from its parent, [Surface and Volume Training Position Sampling](9996-surface-and-volume-training-position-sampling.md), by dynamically leveraging cached SDF predictions from previous iterations to guide fine-level sampling, rather than relying solely on static perturbation of uniform surface samples.

### Octree Sampling for NGLOD
A specialized sampling routine for NeRF-based methods (NGLOD) that ensures training positions are generated within octree leaf nodes to avoid invalid queries, replacing the uniform unit cube sampling [S1]. It differs from the standard volume sampling by rejection sampling a uniformly random leaf node from the array of all octree nodes and then generating a uniform random position within the voxel of the selected leaf node [S1]. A pitfall is that perturbed surface samples might fall outside the octree leaf nodes; this is handled by using a small perturbation standard deviation ($r/1024$) which is small enough to almost never leave the octree, so the surface sampling routine does not need modification [S1].

## Operating characteristics
- **Time Complexity:** Generating uniform volume samples is $O(N)$ [S1]. Surface sampling requires $O(\log T)$ per sample for the binary search on the CDF, where $T$ is the number of triangles [S1]. Perturbed sampling adds $O(1)$ for noise generation [S1]. Total time is $O(N \log T)$ [S1].
- **Memory Complexity:** The CDF array requires $O(T)$ memory [S1].
- **Performance:** The method is efficient due to the use of GPU-based PCG32 and simple arithmetic operations [S1]. The logistic distribution is chosen for being cheaper to compute than Gaussian while having a similar shape [S1].
- **Strengths:** Ensures coverage of both the object surface and its immediate vicinity, which is crucial for training neural implicit surfaces [S1]. The perturbation helps the network learn the signed distance field near the surface [S1].
- **Limitations:** The fixed ratios (1/8, 4/8, 3/8) may not be optimal for all scenes [G]. The method assumes a triangle mesh is available [S1].

## Background
The method was introduced in "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding" by Mueller et al. [S1]. It is used in the context of training neural implicit surface reconstruction methods, specifically those using signed distance fields (SDFs) [S1]. The method is part of the broader family of surface point sampling techniques for SDFs [S1].

## Sources
[S1] Instant Neural Graphics Primitives with a Multiresolution Hash Encoding, https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Mueller22.pdf, fetched 2026-10-28
