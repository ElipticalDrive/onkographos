# Locality-preserving Densification

Also called: Z-ordering for Gaussians

## Overview
Locality-preserving densification addresses the memory access throttling caused by spatially disordered Gaussian parameters in buffers during training [S1, unofficial]. By reordering Gaussians based on 3D spatial proximity using Z-ordering (Morton order), it ensures that spatially close primitives are stored contiguously in memory, thereby improving memory access coalescing [S1, unofficial]. It sets itself apart from sibling methods by focusing on hardware-level memory efficiency rather than geometric or photometric quality metrics, specifically targeting the bottleneck of uncoalesced memory accesses and warp divergence [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The current set of $N$ Gaussians, each defined by position $\mathbf{p}_k$, covariance $\Sigma_k$, opacity $\alpha_k$, and spherical harmonics coefficients [G].
*   **Output:** A reordering of the Gaussian parameter buffers such that the spatial locality of the Gaussians is preserved in the linear memory layout [S1, unofficial].

**Data Structures:**
The method operates on the existing parameter buffers used by the rasterizer [S1, unofficial]. No new data structures are introduced; instead, indices or pointers into the existing buffers are permuted [G]. The core data required for ordering is the 3D position $\mathbf{p}_k = (x_k, y_k, z_k)$ of each Gaussian [S1, unofficial].

**Steps:**
1.  **Trigger Check:** Determine if the current training iteration $t$ satisfies the periodicity condition for Z-ordering [S1, unofficial]. The standard interval is every 5,000 iterations [S1, unofficial].
2.  **Coordinate Quantization:** For each Gaussian $k$, quantize its 3D position $\mathbf{p}_k$ into a fixed number of bits [G]. The position is mapped to an integer coordinate $(X_k, Y_k, Z_k)$ within a bounded spatial range [G].
3.  **Z-Order Encoding:** Compute the Morton code (Z-order) for each Gaussian [G]. The Morton code $M_k$ is formed by interleaving the bits of the quantized coordinates:
    $$ M_k = \sum_{i=0}^{b-1} (x_i 2^{3i} + y_i 2^{3i+1} + z_i 2^{3i+2}) $$
    where $x_i, y_i, z_i$ are the $i$-th bits of $X_k, Y_k, Z_k$ respectively [G].
4.  **Sorting:** Sort the Gaussians based on their Morton codes $M_k$ [G]. This can be done using a radix sort or a standard comparison sort, leveraging the integer nature of the codes for efficiency [G].
5.  **Buffer Reordering:** Apply the permutation derived from the sort to all associated Gaussian attributes (position, covariance, opacity, SH coefficients, etc.) in the parameter buffers [S1, unofficial]. This ensures that Gaussians with similar Morton codes (and thus similar 3D locations) are adjacent in memory [S1, unofficial].
6.  **Backward Pass Compatibility:** Ensure the rasterizer's backward pass is implemented as a per-Gaussian backward pass [S1, unofficial]. The method is ineffective and may degrade performance if used with the original backward pass that relies on numerous atomic operations, as the reordering would heighten atomic contention [S1, unofficial].

**Parameters:**
*   **Frequency:** 5,000 iterations [S1, unofficial].
*   **Bit Depth:** Not given in the sources [G].
*   **Computational Cost:** Approximately 4 ms per million Gaussians [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Small Gaussian Counts:** Repeated Z-ordering slows down training when the number of Gaussians is small [S1, unofficial]. This occurs due to a massive increase in atomic contention in the alpha blending backward pass (false sharing), rather than the reordering overhead outweighing memory benefits [S1, unofficial].
*   **Backward Pass Dependency:** The technique performs effectively *only* when used with the per-Gaussian backward pass [S1, unofficial]. Using it with the original backward pass increases atomic contention, negating the benefits [S1, unofficial].
*   **Precision:** Quantization of coordinates must be handled carefully to avoid collisions or loss of precision that could affect rendering quality, though the primary goal is memory layout, not geometric precision [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_z_ordering(gaussians, iteration, frequency=5000):
    """
    Reorders Gaussian parameters based on 3D spatial proximity using Z-ordering.
    
    Args:
        gaussians: Object containing arrays for positions, covariances, opacities, etc.
        iteration: Current training iteration number.
        frequency: Interval in iterations to apply Z-ordering.
        
    Returns:
        None (modifies gaussians in place)
    """
    # Step 1: Trigger Check
    if iteration % frequency != 0:
        return

    # Step 2: Coordinate Quantization
    # Quantize positions to fixed bit depth within a known bounding box [G]
    bits = 12
    # Assume gaussians.bounds provides (min_x, max_x, min_y, max_y, min_z, max_z) [G]
    min_x, max_x, min_y, max_y, min_z, max_z = gaussians.bounds
    range_x = max_x - min_x if max_x != min_x else 1.0
    range_y = max_y - min_y if max_y != min_y else 1.0
    range_z = max_z - min_z if max_z != min_z else 1.0
    
    scale_x = (2**bits - 1) / range_x
    scale_y = (2**bits - 1) / range_y
    scale_z = (2**bits - 1) / range_z
    
    quantized = []
    for p in gaussians.positions:
        qx = int((p[0] - min_x) * scale_x)
        qy = int((p[1] - min_y) * scale_y)
        qz = int((p[2] - min_z) * scale_z)
        qx = max(0, min(qx, 2**bits - 1))
        qy = max(0, min(qy, 2**bits - 1))
        qz = max(0, min(qz, 2**bits - 1))
        quantized.append((qx, qy, qz))
    
    # Step 3: Z-Order Encoding
    morton_codes = []
    for qx, qy, qz in quantized:
        morton_codes.append(interleave_bits(qx, qy, qz, bits))
    
    # Step 4: Sorting
    # Get sorting indices based on Morton codes
    sort_indices = sorted(range(len(morton_codes)), key=lambda i: morton_codes[i])
    
    # Step 5: Buffer Reordering
    # Apply permutation to all Gaussian attributes
    gaussians.positions = [gaussians.positions[i] for i in sort_indices]
    gaussians.covariances = [gaussians.covariances[i] for i in sort_indices]
    gaussians.opacities = [gaussians.opacities[i] for i in sort_indices]
    gaussians.sh_coefficients = [gaussians.sh_coefficients[i] for i in sort_indices]

def interleave_bits(x, y, z, bits):
    """
    Interleaves the bits of x, y, and z to create a Morton code.
    """
    morton = 0
    for i in range(bits):
        morton |= (x & (1 << i)) << (2 * i)
        morton |= (y & (1 << i)) << (2 * i + 1)
        morton |= (z & (1 << i)) << (2 * i + 2)
    return morton
```

## Subtopics

### GroupFlow
Groups Gaussians for efficient processing rather than strictly ordering by spatial locality [G]. Link: [GroupFlow](6351-groupflow.md). Selection criteria not given in the sources.

### 3DGS-MCMC
Uses Markov Chain Monte Carlo for densification rather than deterministic memory reordering [G]. Link: [3DGS-MCMC](7852-3dgs-mcmc.md). Selection criteria not given in the sources.

### VS-Splat Voxel Selection
Selects voxels for splatting based on visibility rather than Gaussian buffer ordering [G]. Link: [VS-Splat Voxel Selection](9132-vs-splat-voxel-selection.md). Selection criteria not given in the sources.

### Progressive and Multi-stage Training
Manages training stages rather than memory layout optimization [G]. Link: [Progressive and Multi-stage Training](9966-progressive-and-multi-stage-training.md). Selection criteria not given in the sources.

### Hyperparameter Settings
Defines default values rather than implementing a specific algorithm [G]. Link: [Hyperparameter Settings](11076-hyperparameter-settings.md). Selection criteria not given in the sources.

### Adaptive Gaussian Refinement
Adjusts Gaussians based on error metrics rather than memory locality [G]. Link: [Adaptive Gaussian Refinement](11448-adaptive-gaussian-refinement.md). Selection criteria not given in the sources.

### Hybrid and Diffusion Representations
Combines Gaussians with other representations rather than using pure Gaussian densification [G]. Link: [Hybrid and Diffusion Representations](11473-hybrid-and-diffusion-representations.md). Selection criteria not given in the sources.

### Termination entropy criterion
Stops training based on entropy rather than acting as a densification method [G]. Link: [Termination entropy criterion](12065-termination-entropy-criterion.md). Selection criteria not given in the sources.

### Pruning and Sparsification
Removes low-opacity Gaussians rather than reordering existing ones [G]. Link: [Pruning and Sparsification](12354-pruning-and-sparsification.md). Selection criteria not given in the sources.

### Texel Size Adaptation and Primitive Management
Adjusts primitive size based on texel size rather than memory layout [G]. Link: [Texel Size Adaptation and Primitive Management](12592-texel-size-adaptation-and-primitive-management.md). Selection criteria not given in the sources.

### Momentum Consistency-Guided Densification
Uses momentum for densification decisions rather than memory locality [G]. Link: [Momentum Consistency-Guided Densification](14457-momentum-consistency-guided-densification.md). Selection criteria not given in the sources.

### GSGEN Appearance Refinement
Refines appearance rather than focusing on geometry or memory [G]. Link: [GSGEN Appearance Refinement](15753-gsgen-appearance-refinement.md). Selection criteria not given in the sources.

### Multi-view Consistency and Scoring
Scores Gaussians based on multi-view consistency rather than memory layout [G]. Link: [Multi-view Consistency and Scoring](15793-multi-view-consistency-and-scoring.md). Selection criteria not given in the sources.

### Guided Sampling
Guides sampling for densification rather than using memory reordering [G]. Link: [Guided Sampling](16326-guided-sampling.md). Selection criteria not given in the sources.

### 3D Gaussian Splatting Optimization Heuristics
Provides general heuristics rather than a specific memory optimization [G]. Link: [3D Gaussian Splatting Optimization Heuristics](16882-3d-gaussian-splatting-optimization-heuristics.md). Selection criteria not given in the sources.

### Multi-view Consistent Densification
Ensures multi-view consistency rather than relying on memory locality [G]. Link: [Multi-view Consistent Densification](17168-multi-view-consistent-densification.md). Selection criteria not given in the sources.

### Hyper-3DG
Represents a specific implementation variant rather than a general method [G]. Link: [Hyper-3DG](17300-hyper-3dg.md). Selection criteria not given in the sources.

### Selective Gaussian Densification
Selectively densifies based on criteria rather than using memory reordering [G]. Link: [Selective Gaussian Densification](18688-selective-gaussian-densification.md). Selection criteria not given in the sources.

### PSCD-GS (Perception-Structure Collaborative Densification)
Uses perception and structure metrics rather than memory locality [G]. Link: [PSCD-GS (Perception-Structure Collaborative Densification)](18905-pscd-gs-perception-structure-collaborative-densification.md). Selection criteria not given in the sources.

### Parallel Grid Sorting Algorithm
Provides a general sorting method rather than a densification strategy [G]. Link: [Parallel Grid Sorting Algorithm](19021-parallel-grid-sorting-algorithm.md). Selection criteria not given in the sources.

## Operating characteristics
**Time and Memory Complexity:**
The computational cost of Z-ordering is approximately 4 ms per million Gaussians [S1, unofficial]. The memory complexity is $O(N)$ for storing the Morton codes and sorting indices, where $N$ is the number of Gaussians [G].

**Measured Performance:**
The method reduces warp divergence and cache misses, resulting in faster training when scenes contain many Gaussians [S1, unofficial]. It is particularly effective in reducing memory access bottlenecks in large-scale scenes [S1, unofficial].

**Scaling:**
The benefit scales with the number of Gaussians [S1, unofficial]. For small numbers of Gaussians, the overhead of Z-ordering and the resulting false sharing in the backward pass can slow down training [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Significantly improves memory access coalescing, reduces warp divergence, and accelerates training for large scenes [S1, unofficial].
*   **Limitations:** Ineffective and potentially harmful for small scenes due to false sharing and atomic contention in the backward pass [S1, unofficial]. Requires a per-Gaussian backward pass to be effective [S1, unofficial].

**When to Use:**
Use when training large scenes with millions of Gaussians and a per-Gaussian backward pass is implemented [S1, unofficial]. Avoid when the number of Gaussians is small or when using the original backward pass with atomic operations [S1, unofficial].

## Background
Locality-preserving densification, also known as Z-ordering for Gaussians, was introduced in the "Faster-GS" paper to address memory layout issues in 3D Gaussian Splatting training [S1, unofficial]. The authors observed that adding new Gaussians at the end of parameter buffers during densification caused spatially close Gaussians to be far apart in memory, leading to uncoalesced memory accesses [S1, unofficial]. The method was developed as part of a broader effort to optimize the training speed and memory efficiency of 3D Gaussian Splatting, including fusing backward and optimizer steps [S1, unofficial].

## Sources
[S1] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26 (unofficial)
