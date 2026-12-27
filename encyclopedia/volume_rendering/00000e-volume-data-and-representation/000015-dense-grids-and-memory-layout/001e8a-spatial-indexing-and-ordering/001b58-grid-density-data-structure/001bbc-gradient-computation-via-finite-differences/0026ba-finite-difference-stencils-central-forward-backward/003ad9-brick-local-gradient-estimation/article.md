# Brick-local Gradient Estimation
Also called: Central Differences within a Brick, Clamped Central Differences for Bricks

## Overview
Brick-local Gradient Estimation computes the volume gradient at a voxel using central differences restricted to the spatial bounds of the current brick [S1, unofficial]. It avoids indirection lookups in the ray-casting hot loop by operating within a single brick's atlas slot [S1, unofficial]. It differs from standard central differences by clamping sample offsets to the brick's sampleable range and adjusting the denominator to account for reduced stencil spans near brick boundaries [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The scalar field stored in a brick atlas; the current voxel position $\mathbf{p}$; the brick's LOD scale factor $h$ (`brick.lodScale`); and the brick's metadata defining the sampleable range $[\mathbf{p}_{min}, \mathbf{p}_{max}]$ (`brick.sampleMin`, `brick.sampleMax`) [S1, unofficial].
*   **Output:** The gradient vector $\nabla V = (g_x, g_y, g_z)$ at $\mathbf{p}$ [S1, unofficial].

**Data Structures:**
The method operates on a single brick's data slot [S1, unofficial]. The brick metadata includes:
*   `sampleMin`: Vector3, the minimum valid sample coordinate within the brick.
*   `sampleMax`: Vector3, the maximum valid sample coordinate within the brick.
*   `lodScale`: Float, the scaling factor $h$ for the current Level of Detail [S1, unofficial].

**Algorithm Steps:**
For each axis $i \in \{x, y, z\}$, the gradient component $g_i$ is computed as follows:

1.  Define the offset vector $\mathbf{d}_i$ with magnitude $h$ along axis $i$ and zero elsewhere [S1, unofficial].
2.  Calculate the high and low sample positions:
    $$ \mathbf{p}_{hi} = \text{clamp}(\mathbf{p} + \mathbf{d}_i, \mathbf{p}_{min}, \mathbf{p}_{max}) $$
    $$ \mathbf{p}_{lo} = \text{clamp}(\mathbf{p} - \mathbf{d}_i, \mathbf{p}_{min}, \mathbf{p}_{max}) $$
    where $\text{clamp}(\mathbf{v}, \mathbf{a}, \mathbf{b})$ restricts each component of $\mathbf{v}$ to the range $[\mathbf{a}, \mathbf{b}]$ [S1, unofficial].
3.  Compute the span $s_i$ in finest-level voxels:
    $$ s_i = \max\left( \frac{\mathbf{d}_i \cdot (\mathbf{p}_{hi} - \mathbf{p}_{lo})}{h}, 0.001 \right) $$
    This corrects the slope magnitude when the clamped positions span less than two level voxels near a brick face [S1, unofficial].
4.  Sample the scalar field at the clamped positions using affine interpolation:
    $$ V_{hi} = \text{sampleAtlasAffine}(\mathbf{p}_{hi}) $$
    $$ V_{lo} = \text{sampleAtlasAffine}(\mathbf{p}_{lo}) $$
5.  Compute the gradient component:
    $$ g_i = \frac{V_{hi} - V_{lo}}{s_i} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_brick_local_gradient(voxel_pos, brick, atlas):
    """
    Computes gradient using brick-local central differences with clamping and span correction.
    voxel_pos: list of 3 floats
    brick: object with attributes lodScale, sampleMin, sampleMax (each list of 3 floats)
    atlas: object providing affine texture sampling
    """
    h = brick.lodScale
    p_min = brick.sampleMin
    p_max = brick.sampleMax
    gradient = [0.0, 0.0, 0.0]
    
    for i in range(3):
        # Define offset vector with magnitude h along axis i
        offset = [0.0, 0.0, 0.0]
        offset[i] = h
        
        # Clamp positions to brick sampleable range
        p_hi = clamp([voxel_pos[j] + offset[j] for j in range(3)], p_min, p_max)
        p_lo = clamp([voxel_pos[j] - offset[j] for j in range(3)], p_min, p_max)
        
        # Compute span in finest-level voxels
        diff = [p_hi[j] - p_lo[j] for j in range(3)]
        projected_dist = sum(diff[j] * offset[j] for j in range(3))
        span = max(projected_dist / h, 0.001)
        
        # Sample field values [G]
        v_hi = sample_atlas_affine(p_hi, atlas)
        v_lo = sample_atlas_affine(p_lo, atlas)
        
        # Compute component
        gradient[i] = (v_hi - v_lo) / span
        
    return gradient

def clamp(v, min_val, max_val):
    return [max(min(v[j], max_val[j]), min_val[j]) for j in range(3)]

def sample_atlas_affine(p, atlas):
    # [G] Standard affine (bilinear/trilinear) texture fetch from the brick atlas
    return atlas.sample_affine(p)
```

**Edge Cases and Pitfalls:**
*   **Brick Boundaries:** Offsets are clamped to the sampleable range to handle brick boundaries [S1, unofficial].
*   **Zero Denominator:** The span calculation includes a floor of $0.001$ to prevent division by zero when $\mathbf{p}_{hi} == \mathbf{p}_{lo}$ [S1, unofficial].

## Subtopics

### [Gradient Cache](10335-gradient-cache.md)
A per-brick caching mechanism that stores computed gradients to avoid redundant finite difference calculations during ray casting. It differs from precomputing gradients for the entire volume by requiring only modest, volume-size-independent memory, and differs from cell-local caching by persisting across cells within a single brick. It is a specialized optimization of Brick-local Gradient Estimation that trades repeated border computations for reduced intra-brick redundancy.

## Operating characteristics

## Background

## Sources
[S1] Show HN: Kiln – WebGPU-native out-of-core volume rendering for multi-GB datasets, https://github.com/MPanknin/kiln-render, fetched 2026-10-26 (unofficial)
