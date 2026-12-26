# Two-Level Visibility Culling

Also called: Coarse block visibility, Fine filtering

## Overview
Two-Level Visibility Culling is a hierarchical culling strategy that minimizes data transfer and computation for large-scale out-of-core 3D Gaussian Splatting (3DGS) by separating culling into a conservative CPU-side block filter and an exact GPU-side primitive filter [S1, unofficial]. It differs from standard Frustum Culling by operating on aggregated block bounding volumes first to reduce I/O bandwidth, rather than testing every primitive immediately, and builds on [Frustum Culling](8463-frustum-culling.md) for the geometric tests [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs:** $\mathcal{K}$ (set of all scene blocks, each summarized by a bounding sphere), $\mathcal{B}_t$ (camera batch for the current frame), $R_t$ (set of resident blocks currently materialized in GPU VRAM) [S1, unofficial].
*   **Outputs:** $\mathcal{K}_t$ (active block set intersecting the frustum), $I_t$ (final contributing Gaussian set for forward and backward passes) [S1, unofficial].

### Data Structures
*   **Block Metadata:** Stored on CPU or SSD, containing $c_k$ (3D vector center) and $r_k$ (scalar radius) [S1, unofficial].
*   **Frustum Planes:** 6 planes defining the view volume, each represented by a normal vector $\mathbf{n}$ and distance $d$, or equivalently by the signed distance function $f(\mathbf{p}) = \mathbf{n} \cdot \mathbf{p} + d$ [G].

### Steps
1.  **Level 1: Coarse Block Culling (CPU)**
    Compute the active block set $\mathcal{K}_t$ for the camera batch $\mathcal{B}_t$ using coarse bounding spheres [S1, unofficial]. For each block $k$ with center $c_k$ and radius $r_k$, apply a 6-plane frustum test [S1, unofficial]. Keep the block if its bounding sphere intersects the frustum [S1, unofficial].
2.  **Level 2: Fine Filtering and Rendering (GPU)** [S1, unofficial].
    After residency selection materializes the selected resident blocks $R_t$ in VRAM, run the standard 3DGS projection and rasterization pipeline on the resident visible blocks [S1, unofficial]. Determine the final contributing set $I_t \subseteq \bigcup_{k \in (R_t \cap \mathcal{K}_t)} \text{Block}(k)$ [S1, unofficial]. Only Gaussians in $I_t$ participate in the forward pass and receive non-zero gradients in the backward pass [S1, unofficial].

### Formulas
*   Active block set: $\mathcal{K}_t = \mathcal{K}(\mathcal{B}_t) = \bigcup_{c \in \mathcal{B}_t} \{k \mid \text{visible}(k, c)\}$ [S1, unofficial].
*   Sphere culling condition: A sphere is culled if its signed distance $d$ to any frustum plane satisfies $d < -r_k$ [S1, unofficial].

### Parameters and Edge Cases
*   **Bounding Volume:** Level 1 uses bounding spheres for culling [S1, unofficial].
*   **Conservatism:** Level 1 is conservative and may admit extra blocks, but Level 2 applies the exact 3DGS pipeline, preserving standard rendering and backpropagation semantics [S1, unofficial].
*   **Precision:** Signed distance calculations must handle floating-point precision carefully near the boundary $d = -r_k$ [G].
*   **Degenerate Input:** Empty blocks or blocks with no visible primitives pass Level 1 but are correctly filtered out during Level 2 rasterization [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_level_visibility_culling(blocks, cameras, resident_blocks):
    # blocks: list of dicts with 'id', 'center' (vec3), 'radius' (float), 'gaussians' (list)
    # cameras: list of dicts with 'planes' (list of 6 tuples: (nx, ny, nz, d))
    # resident_blocks: set of block ids currently in VRAM
    active_block_ids = set()
    
    # Level 1: CPU-side coarse culling
    # Compute active block set K_t = union over cameras of visible blocks
    for cam in cameras:
        for blk in blocks:
            visible = True
            for (nx, ny, nz, d) in cam['planes']:
                # Signed distance from block center to plane
                dist = nx * blk['center'][0] + ny * blk['center'][1] + nz * blk['center'][2] + d
                # Cull if sphere is strictly outside the plane (d < -r_k)
                if dist < -blk['radius']:
                    visible = False
                    break
            if visible:
                active_block_ids.add(blk['id'])
                
    # Level 2: GPU-side fine culling
    contributing_gaussians = []
    # Determine final contributing set I_t subset of union over (R_t intersect K_t)
    for blk in blocks:
        if blk['id'] in active_block_ids and blk['id'] in resident_blocks:
            for gauss in blk['gaussians']:
                # Standard 3DGS rasterization visibility test (e.g., projected radius > 0, depth test) [G]
                contributing_gaussians.append(gauss['id'])
                
    return active_block_ids, contributing_gaussians
```

## Subtopics

### Clipping-based Visibility Culling
A variant used in hierarchical molecular visualization that employs a simple object-space clipping plane to selectively reveal model parts [S2]. It applies trivial reject tests at the lowest primitive of each level of a three-level acceleration structure (µLAS, mLAS, nLAS) [S2]. At µLAS, if all vertices of a prism/box fall in the invisible region, traversal terminates because mesostructures and nanostructures on it are also invisible [S2]. If some vertices are invisible (prism cut in half), traversal continues to finer levels where the clipping test is applied more finely [S2]. At mLAS, if all vertices of a molecule's AABB fall in the invisible region, traversal terminates [S2]. At nLAS (atom level), clipping is not applied to ensure accurate representation [S2].

## Operating characteristics
*   **Memory/IO:** The coarse filtering ensures that subsequent SSD/PCIe transfers scale with the selected block working set, rather than with the full model size $N$ [S1, unofficial].
*   **Strengths:** The method enables out-of-core rendering of billion-primitive scenes by decoupling culling from rendering and minimizing data movement [S1, unofficial]. It preserves standard 3DGS rendering and backpropagation semantics [S1, unofficial].
*   **Limitations:** Level 1 conservatism may transfer more data than strictly necessary if blocks are large relative to visible content [S1, unofficial]. It requires maintaining block metadata on the CPU [S1, unofficial].
*   **When to use:** The method is suitable for large-scale 3DGS scenes where full scene projection is too expensive and data resides on slower storage [S1, unofficial].

## Background
Two-Level Visibility Culling was introduced in TideGS for scalable training of over one billion 3D Gaussian Splatting primitives via out-of-core optimization [S1, unofficial]. It addresses the bottleneck of SSD/PCIe traffic that would otherwise scale with the full model size $N$ [S1, unofficial]. The method leverages the hierarchical nature of 3DGS storage to perform coarse culling on the CPU before engaging the GPU pipeline [S1, unofficial].

## Sources
[S1] TideGS: Scalable Training of Over One Billion 3D Gaussian Splatting Primitives via Out-of-Core Optimization, https://doi.org/10.48550/arxiv.2605.20150, fetched 2026-10-26 (unofficial)
[S2] Nanouniverse: Virtual Instancing of Structural Detail and Adaptive Shell Mapping., https://doi.org/10.1109/tvcg.2025.3618914, fetched 2026-10-26
