# One-shot Euclidean Signed Distance Field (ESDF)

Also called: Fixed-point monotone-min Jacobi sweep ESDF, One-shot ESDF

## Overview
The One-shot Euclidean Signed Distance Field (ESDF) method computes a proper Euclidean signed distance field from a Truncated Signed Distance Field (TSDF) grid using a cold-start approach [S1, unofficial]. It composes topology dilation to allocate a support band around the zero-crossing, boundary seeding, and a fixed-point monotone-min Jacobi sweep over 26-connectivity neighbors [S1, unofficial]. It sets itself apart from incremental variants by recomputing the entire field from scratch, ensuring global consistency at the cost of higher per-frame latency [S1, unofficial].

## How it works
**Inputs:** TSDF grid $G_{tsdf}$ with sidecars $W, O$; truncation $\tau_{tsdf}$; maximum ESDF distance $\tau_{esdf}$ [S1, unofficial].
**Outputs:** ESDF grid $G_{esdf}$; signed-distance sidecar $\ell$ [S1, unofficial].
**Data Structures:** $G_{esdf}$ grid of floating-point values; $N_{26}(v)$ the set of 26 neighbors of voxel $v$ (face, edge, and corner adjacent); $x_v, x_u$ the 3D coordinates of voxel centers [S1, unofficial].
**Parameters:** $\tau_{tsdf}$ is the TSDF truncation distance, typically $3 \times$ voxel size [S1, unofficial]. $\tau_{esdf}$ is the maximum distance to compute, beyond which values are clamped [S1, unofficial].

**Steps:**
1. **Topology Dilation:** Expand the active region to include a band of voxels around the TSDF zero-crossing: $G_{esdf} \leftarrow \text{dilateGrid}(G_{tsdf}, \lceil \tau_{esdf}/\tau_{tsdf} \rceil)$ [S1, unofficial].
2. **Seeding:** Initialize the sidecar and boundary values: $\ell[v] \leftarrow \text{sign}(G_{tsdf}[v]) \cdot |G_{tsdf}[v]|$ if $G_{tsdf}[v] > 0 \land |G_{tsdf}[v]| < \tau_{tsdf}$, else $+\infty$ [S1, unofficial].
3. **Fixed-Point Monotone-Min Jacobi Sweep:** Iterate until convergence: initialize $changed \leftarrow \text{True}$; while $changed$ is true, set $changed \leftarrow \text{False}$; for each voxel $v \in G_{esdf}$ (iterated in parallel), compute $G_{new} \leftarrow \min_{u \in N_{26}(v)} (G_{esdf}[u] + \text{sign}(G_{tsdf}[u]) \cdot \|x_v - x_u\|)$; if $|G_{new}| < |G_{esdf}[v]|$, update $G_{esdf}[v] \leftarrow G_{new}$ and set $changed \leftarrow \text{True}$ [S1, unofficial].
4. **Clamping:** Clamp the sidecar to the valid range: $\ell \leftarrow \text{clamp}(\ell, -\tau_{esdf}, +\tau_{esdf})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sign(x):
    return 1.0 if x >= 0.0 else -1.0

def one_shot_esdf(G_tsdf, tau_tsdf, tau_esdf):
    # 1. Topology Dilation
    radius = math.ceil(tau_esdf / tau_tsdf)
    dilated_voxels = set()
    for v in G_tsdf:
        if G_tsdf[v] > 0 and abs(G_tsdf[v]) < tau_tsdf:
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    for dz in range(-radius, radius + 1):
                        if dx*dx + dy*dy + dz*dz <= radius*radius:
                            dilated_voxels.add((v[0]+dx, v[1]+dy, v[2]+dz))

    # Initialize ESDF grid with infinity
    G_esdf = {v: float('inf') for v in dilated_voxels}

    # 2. Seeding
    for v in dilated_voxels:
        tsdf_val = G_tsdf.get(v, 0.0)
        if tsdf_val > 0 and abs(tsdf_val) < tau_tsdf:
            G_esdf[v] = sign(tsdf_val) * abs(tsdf_val)
        else:
            G_esdf[v] = float('inf')

    # 3. Fixed-Point Monotone-Min Jacobi Sweep
    changed = True
    while changed:
        changed = False
        for v in dilated_voxels:
            min_val = float('inf')
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        u = (v[0]+dx, v[1]+dy, v[2]+dz)
                        val_u = G_esdf.get(u, float('inf'))
                        tsdf_u = G_tsdf.get(u, 0.0)
                        dist = math.sqrt(dx*dx + dy*dy + dz*dz)
                        candidate = val_u + sign(tsdf_u) * dist
                        if candidate < min_val:
                            min_val = candidate
            if abs(min_val) < abs(G_esdf[v]):
                G_esdf[v] = min_val
                changed = True

    # 4. Clamping
    sidecar = {v: max(-tau_esdf, min(tau_esdf, G_esdf[v])) for v in dilated_voxels}
    return G_esdf, sidecar
```

**Edge Cases and Pitfalls:**
- **Precision:** The monotone-min property guarantees convergence without oscillation [S1, unofficial].
- **Boundaries:** Voxels outside the dilated grid are implicitly $+\infty$ [G]. Out-of-bounds TSDF values default to $0.0$ in the sweep [G].
- **Degenerate Input:** An empty or fully truncated TSDF yields an ESDF of $+\infty$ or $0$ depending on seeding logic [G].

## Subtopics

### Incremental ESDF with dirty-mask short-circuit
An incremental warm-start variant that reuses the previous ESDF grid to save computation [S1, unofficial]. It uses a dirty mask to identify only the voxels that have changed in the TSDF [S1, unofficial]. If the dirty mask is provided and empty, it returns the previous ESDF and sidecar immediately [S1, unofficial]. Otherwise, it dilates the grid, injects the previous ESDF values, seeds only the dirty voxels, and runs the fixed-point sweep to convergence [S1, unofficial]. This variant is chosen when the scene changes incrementally and low latency is required, whereas the one-shot method is used for full consistency or large changes [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Proportional to the number of voxels in the dilated grid, including sidecars [S1, unofficial].
- **Performance:** The Voxel-Block-Mapping (VBM) parallel iteration provides significant speedup over per-leaf-slot dispatch, especially for low-occupancy stencils [S1, unofficial].
- **Strengths:** Guarantees global Euclidean distance accuracy; simple parallel implementation [S1, unofficial].
- **Limitations:** High latency for large scenes due to full recomputation; memory intensive for large dilated grids [S1, unofficial].
- **When to use:** When global consistency is required, or when the scene undergoes large changes [S1, unofficial].

## Background
The method is part of the family of Euclidean Distance Voxel SDF generation techniques [S1, unofficial]. It builds on the standard parallel-chamfer envelope for 26-connectivity used by systems like FIESTA [Han et al. 2019] and nvblox [Millane et al. 2024] [S1, unofficial]. The specific one-shot cold-start algorithm is detailed in the context of dynamic GPU sparse grids from NVIDIA Research [S1, unofficial].

## Sources
[S1] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
