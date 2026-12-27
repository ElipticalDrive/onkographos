# Froxel Depth Distribution
## Overview
Froxel Depth Distribution is a non-linear depth distribution for froxel grids that makes nearby froxels smaller to capture volumetric detail where needed most [S1, unofficial]. It allocates grid resolution across the camera's view frustum depth using an exponential power function, setting it apart from linear depth partitioning by concentrating spatial detail near the camera while coarsening it at greater distances [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: Normalized clip-space depth $z \in [0, 1]$, exponential distribution factor $s$ [S1, unofficial].
- Output: Transformed depth value $z'$ used to index or scale the froxel grid along the depth axis [S1, unofficial].

**Data Structures:**
The froxel grid is a 3D texture or volume buffer with a fixed resolution of $160 \times 90 \times 128$ (Width $\times$ Height $\times$ Depth) within the camera frustum [S1, unofficial]. The depth dimension is partitioned using the transformed coordinates $z'$ [S1, unofficial].

**Steps:**
1. Retrieve the normalized depth $z$ of the current froxel or sample point in clip space, where $0$ is the near plane and $1$ is the far plane [S1, unofficial].
2. Apply the exponential distribution function to compute the transformed depth $z'$ [S1, unofficial].
3. Use $z'$ to determine the froxel's position or size within the depth dimension of the grid [S1, unofficial].

**Formulas:**
- Depth transformation: $z'(z) = z^s$, where $z \in [0, 1]$ is the normalized depth in clip space, $s$ is the exponential distribution factor, and $z'$ is the transformed depth value [S1, unofficial].

**Parameters:**
- Distribution factor $s$: Controls the rate of depth compression [S1, unofficial]. A value of $s = 2.0$ provides a reasonable quality trade-off between nearby and far-away froxels [S1, unofficial]. This value was used consistently in the referenced Godot tests [S1, unofficial].

**Edge Cases and Pitfalls:**
- At $z=0$, the derivative $dz'/dz = s z^{s-1}$ is zero for $s > 1$, which may cause precision issues if not handled, though $z=0$ typically corresponds to the near plane where froxels are smallest [G].
- The mapping is non-linear; linear interpolation in clip space $z$ does not correspond to linear interpolation in physical depth or grid indices [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def transform_depth(z: float, s: float) -> float:
    z = max(0.0, min(1.0, z))
    z_prime = z ** s
    return z_prime
```
## Subtopics

### [Froxel Volume (Frustum Grid)](2758-froxel-volume-frustum-grid.md)
Stores volumetric data in a view-frustum-aligned 3D texture grid, optimizing for view-dependent rendering with smaller voxels near the camera. It sets itself apart from per-pixel raymarching by costing a single pass over the grid regardless of resolution. Choose it when rendering large-scale volumetric effects in real-time without directional light scaling overhead.

### [Logarithmic Depth Partitioning](3335-logarithmic-depth-partitioning.md)
Uses logarithmic spacing to enforce minimum angle resolution for surface normals, keeping cell extent ratios constant. It sets itself apart from linear depth partitioning by maintaining a constant minimum angle step between reconstructed surfaces across the entire depth range. Choose it when continuous appearance in final renders from extracted boundary surface depths is required.

## Operating characteristics
- **Time and Memory Complexity:** The depth transformation is a single power operation per froxel/voxel access, which is computationally inexpensive [G]. The grid resolution is fixed at $160 \times 90 \times 128$ in the reference implementation [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Captures volumetric detail where needed most (near the camera) without increasing the total voxel count [S1, unofficial].
- **Limitations:** Requires careful handling of interpolation when sampling across froxel boundaries due to the non-linear depth mapping [G]. Not suitable for scenes where uniform depth resolution is required [G].
## Background
Originating from research into real-time volumetric rendering in the Godot engine, this method was introduced to improve the quality of froxel-based rendering [S1, unofficial]. It is part of a broader effort to enable real-time volumetric effects with temporal anti-aliasing [S1, unofficial].
## Sources
[S1] Temporal Anti-Aliasing for Real-Time Froxel-Based Volumetric Rendering - Advances in volumetric temporal anti-aliasing for real-time rendering of participating media, https://openalex.org/W7218067689, fetched 2026-11-01 (unofficial)
