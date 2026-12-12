# Hash Grid with Multiple Hash Functions

Also called: Instant-NGP Multi-Hash, Leaf-conditioned Hashing, Multi-Hash Hash Grid, Multi-hash Grid

## Overview
Hash Grid with Multiple Hash Functions is a sparse data structure method that alleviates hash collisions in neural radiance field (NeRF) training by using distinct hash functions for different spatial regions (leaf nodes) [S1][S2, unofficial]. Unlike the standard Hash Grid which uses a single global hash function for all vertices, this method conditions the hash parameters on the leaf node index, ensuring that points mapped to the same warp-space coordinates from different leaf nodes do not collide in the hash table [S1][S2, unofficial].

## How it works
**Inputs:** A 3D point $\mathbf{x}$ in local space, leaf node index $i$, warping function $F_i(\cdot)$, hash table of length $L$, and pre-computed parameters $\pi_{i,k}$ and $\Delta_{i,k}$ for each leaf node $i$ and coordinate $k \in \{1, 2, 3\}$ [S1][S2, unofficial].

**Outputs:** A feature vector $\mathbf{f}(\mathbf{z})$ for point $\mathbf{z}$ in warp space, and subsequently color and density [S1][S2, unofficial].

**Data Structures:** Hash table of size $L$ storing feature vectors [S1][S2, unofficial]. Hash parameters $\{\pi_{i,k}, \Delta_{i,k}\}$ for each leaf node $i$ and coordinate $k \in \{1, 2, 3\}$, fixed for the lifetime of the leaf node [S1][S2, unofficial].

**Steps:**
1. **Warping:** Map the input point $\mathbf{x}$ to the warp space using the leaf-specific warping function:
   $$ \mathbf{z} = F_i(\mathbf{x}) $$
   [S1][S2, unofficial]

2. **Neighbor Identification:** Find the 8 neighboring grid vertices $\hat{\mathbf{v}}$ with integer coordinates that bound $\mathbf{z}$ in the warp space [S1][S2, unofficial].

3. **Hash Computation:** For each of the 8 neighboring vertices $\hat{\mathbf{v}}$, compute the hash index using the leaf-conditioned hash function:
   $$ \text{Hash}_i(\hat{\mathbf{v}}) = \left( \left((\hat{v}_1 \oplus \pi_{i,1}) + \Delta_{i,1}\right) \oplus \left((\hat{v}_2 \oplus \pi_{i,2}) + \Delta_{i,2}\right) \oplus \left((\hat{v}_3 \oplus \pi_{i,3}) + \Delta_{i,3}\right) \right) \bmod L $$
   where $\oplus$ denotes bitwise XOR and $+$ denotes integer addition [S1][S2, unofficial].

4. **Feature Retrieval:** Use the computed hash indices to retrieve the feature vectors $\mathbf{f}(\hat{\mathbf{v}})$ for each of the 8 neighboring vertices from the hash table [S1][S2, unofficial].

5. **Trilinear Interpolation:** Interpolate the feature vector for $\mathbf{z}$ from the 8 retrieved vertex feature vectors based on the fractional part of $\mathbf{z}$ [S1][S2, unofficial].

6. **MLP Evaluation:** Feed the interpolated feature vector $\mathbf{f}(\mathbf{z})$ and the view direction $\mathbf{d}$ into a tiny MLP network to produce color and density [S1][S2, unofficial].

**Parameters:**
- $L$: Length of the hash table [S1][S2, unofficial].
- $\pi_{i,k}$: Random large prime numbers, fixed for a specific leaf node $i$ and coordinate $k$ [S1][S2, unofficial].
- $\Delta_{i,k}$: Random large prime numbers (offsets), fixed for a specific leaf node $i$ and coordinate $k$ [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
- Collisions may still occur within the same leaf node if the hash table is undersized [S1][S2, unofficial].
- The hash function relies on integer arithmetic for vertex coordinates, requiring correct floor/ceil operations to identify bounding vertices [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hash_grid_multi_hash_lookup(x, leaf_index, L, hash_table, primes, offsets, warping_func):
    """
    Lookup feature vector for point x in leaf_index using multi-hash.
    
    Args:
        x: 3D point in local space.
        leaf_index: Index of the leaf node.
        L: Hash table length.
        hash_table: Array of feature vectors.
        primes: Dict mapping leaf_index to list of 3 primes [pi_1, pi_2, pi_3].
        offsets: Dict mapping leaf_index to list of 3 offsets [delta_1, delta_2, delta_3].
        warping_func: Function F_i(x) mapping local to warp space.
        
    Returns:
        Interpolated feature vector.
    """
    # Step 1: Warp
    z = warping_func(leaf_index, x)
    
    # Step 2: Find 8 neighbors and fractional offsets
    v_floor = [math.floor(z[0]), math.floor(z[1]), math.floor(z[2])]
    frac = [z[0] - v_floor[0], z[1] - v_floor[1], z[2] - v_floor[2]]
    
    features = []
    pi = primes[leaf_index]
    delta = offsets[leaf_index]
    
    # Iterate over 8 corners (i, j, k in {0, 1})
    for i in range(2):
        for j in range(2):
            for k in range(2):
                v_hat = [v_floor[0] + i, v_floor[1] + j, v_floor[2] + k]
                
                # Step 3: Compute hash index for this vertex
                t0 = (v_hat[0] ^ pi[0]) + delta[0]
                t1 = (v_hat[1] ^ pi[1]) + delta[1]
                t2 = (v_hat[2] ^ pi[2]) + delta[2]
                hash_idx = (t0 ^ t1 ^ t2) % L
                
                # Step 4: Retrieve feature vector
                f_v_hat = hash_table[hash_idx]
                features.append((f_v_hat, i, j, k))
                
    # Step 5: Trilinear interpolation
    f_z = trilinear_interpolate(features, frac)
    
    return f_z

def trilinear_interpolate(features, frac):
    """
    Trilinearly interpolate feature vectors from 8 grid vertices.
    
    Args:
        features: List of 8 tuples (feature_vector, i, j, k).
        frac: List of 3 fractional coordinates [dx, dy, dz] in [0, 1).
        
    Returns:
        Interpolated feature vector.
    """
    dx, dy, dz = frac
    # Weights for each corner based on fractional coordinates
    w = [
        (1-dx)*(1-dy)*(1-dz), (dx)*(1-dy)*(1-dz),
        (1-dx)*(dy)*(1-dz),    (dx)*(dy)*(1-dz),
        (1-dx)*(1-dy)*(dz),    (dx)*(1-dy)*(dz),
        (1-dx)*(dy)*(dz),      (dx)*(dy)*(dz)
    ]
    # Initialize result vector (assuming feature vectors are lists/arrays of same length)
    result = [0.0] * len(features[0][0])
    for idx, (f_vec, i, j, k) in enumerate(features):
        for c in range(len(result)):
            result[c] += f_vec[c] * w[idx]
    return result
```

## Subtopics

### [Adapted Cuckoo Hashing for Voxel Labels](10183-adapted-cuckoo-hashing-for-voxel-labels.md)
Adapted Cuckoo Hashing for Voxel Labels is a sparse data structure method for caching voxel labels ($\lambda$) and their corresponding keys ($k$) in 4D space (voxel coordinate $\mathbf{v}$ and level of detail $l$) during volume rendering. It solves the problem of efficiently retrieving pre-computed labels for sparse visible regions while minimizing memory footprint and lookup latency. Unlike standard Cuckoo hashing which guarantees insertion via complex reorganization, this variant is adapted to handle cases where an element cannot be moved back to its first position by removing it instead, and limits ejection recursion depth to 1 to reduce thread divergence in parallel renderers.

### [Voxel Caching with Cuckoo Hashing](10184-voxel-caching-with-cuckoo-hashing.md)
An optional voxel cache using Cuckoo hashing to store labels $\lambda$ for tuples of voxel coordinates $v \in \mathbb{N}^3$ and requested LODs $l$, allowing direct access without one-frame latency. It differs from its parent [Hash Grid with Multiple Hash Functions](7678-hash-grid-with-multiple-hash-functions.md) by using a single combined table with a compact 32-bit key and specific rounding to handle multi-resolution queries, and from its sibling [Adapted Cuckoo Hashing for Voxel Labels](10183-adapted-cuckoo-hashing-for-voxel-labels.md) by its specific 4D tuple handling and PCG hash integration.

### Dimension-Wise Context Model
Dimension-Wise Context Model leverages cross-dimensional relations by projecting 3D voxel features onto 2D planes to create Projected Voxel Features (PVF), which serve as context for decoding 2D tri-plane embeddings [S3]. It reconstructs the entire 3D voxel using the spatial hashing function, then projects the 3D voxel along three axes (xy, xz, yz) and records the frequency of +1s along each direction to obtain 2D Projected Voxel Features (PVF) [S3]. During projection, it uses the occupancy grid prior; if a vertex's AOE is 0, it is omitted from the calculation [S3]. The PVF serves as an additional 'previous level' context to estimate probability $p_i$ for each 2D feature $\theta_i$, allowing 2D embeddings to be decoded in a coarse-to-fine order with assistance from dimension-wise context [S3].

### Two-Table Hashing with Quotienting
Two-Table Hashing with Quotienting is a variant using two hash tables $T_1$ and $T_2$ with two hash functions $h_1$ and $h_2$ to allow lookup with only two table accesses, achieving practically fully utilized hash tables with space usage below the information theoretical minimum for storing $2r$ elements [S4]. It uses hash functions of the form $i \mapsto ((a i + b) \bmod p) \bmod r$, where $p$ is a prime larger than any index, $0 < a < p$, $0 \le b < p$, and $r$ is the desired range [S4]. If cell $i$ in the sparse table is non-empty, it can be found in either hash table cell $h_1(i)$ of $T_1$ or cell $h_2(i)$ of $T_2$ [S4]. It selects indices to store based on importance (magnitude); typically all $r$ coefficients of largest magnitude are stored, while about 85% of the $2r$ coefficients of largest magnitude are stored [S4]. A pitfall is that the basic two-table variant requires hash tables of total size twice the number of non-empty sparse table cells, which is redundant, and the quotienting variant loses control over which indices are included [S4].

## Operating characteristics
- **Time Complexity:** Lookup is $O(1)$ per vertex, with constant overhead for computing 3 hash values and trilinear interpolation [S1][S2, unofficial].
- **Memory Complexity:** Memory usage is proportional to the hash table size $L$ and the number of leaf nodes for storing primes and offsets [S1][S2, unofficial].
- **Performance:** Reduces hash collisions between points from different leaf nodes compared to a single global hash function [S1][S2, unofficial].
- **Strengths:** Alleviates the conflict problem where different leaf nodes map to the same warp-space coordinates [S1][S2, unofficial]. Simple to implement.
- **Limitations:** Requires pre-computation and storage of hash parameters for each leaf node. Does not resolve collisions occurring within the same leaf node.
- **When to use:** When using Instant-NGP or similar hash grid based NeRF methods with free camera trajectories or complex geometry where collisions from different spatial regions are a concern [S1][S2, unofficial].
- **When not to use:** When memory is extremely constrained and the overhead of storing multiple hash parameters is prohibitive, or when the scene is simple and a single hash function is sufficient.

## Background
The method was introduced in F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories [S1][S2, unofficial]. It builds on the Instant-NGP hash grid [S1][S2, unofficial] by addressing the collision problem that arises when multiple leaf nodes map to the same warp space coordinates. The intuition is that using different hash functions for different leaf nodes ensures that points from different regions do not interfere with each other in the hash table, even if they map to the same warp space location [S1][S2, unofficial].

## Sources
[S1] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://doi.org/10.1109/cvpr52729.2023.00404, fetched 2026-10-26
[S2] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://openaccess.thecvf.com/content/CVPR2023/html/Wang_F2-NeRF_Fast_Neural_Radiance_Field_Training_With_Free_Camera_Trajectories_CVPR_2023_paper.html, fetched 2026-10-27 (unofficial)
[S3] How Far can we Compress Instant-NGP-Based NeRF?, https://doi.org/10.1109/cvpr52733.2024.01921, fetched 2026-10-26
[S4] Fast Random Access to Wavelet Compressed Volumetric Data Using Hashing, https://doi.org/10.7146/brics.v8i34.21694, fetched 2026-10-26
