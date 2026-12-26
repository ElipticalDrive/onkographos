# Field Smoothing Pass — Density Field Smoothing, Field Blur

Also called: Box kernel filtering, GPU-based Scalar Field Smoothing, Pre-extraction smoothing

## Overview
A preprocessing step that applies a smoothing filter to the electromagnetic-potential scalar field on the GPU before isosurface extraction to suppress high-frequency variations and produce spatially coherent surfaces [S1]. Unlike mesh-based smoothing, this method does not directly average or displace vertices of an already extracted mesh; it filters the scalar field first, allowing Marching Cubes to generate rounded geometry instead of sharp stair-stepped edges [S1]. It builds on [Box Smoothing for Level-Set Extraction](4420-box-smoothing-for-level-set-extraction.md) [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D uniform Cartesian grid of scalar values representing the electromagnetic potential, with constant spacing along each spatial axis [S1].
*   **Output:** A smoothed scalar field and the resulting isosurface geometry extracted via Marching Cubes [S1].

**Data Structures:**
*   The scalar field is stored as a 3D array [S1].
*   No padding is used; boundary samples use only valid neighboring grid locations [S1].

**Parameters:**
*   $\lambda$ (smoothing coefficient): Set to $0.35$ [S1].
*   Number of iterations: $5$ [S1].
*   Kernel size: $3 \times 3 \times 3$ [S1].

**Steps:**
1.  The input scalar field serves as the initial state $V^{(0)}$ [S1].
2.  For each iteration $t$ from $0$ to $4$ (5 iterations total):
    a. For each voxel $(i,j,k)$ in the grid:
        i. Identify the set of valid neighbors $\mathcal{W}_{i,j,k}$ within the $3 \times 3 \times 3$ neighborhood centered at $(i,j,k)$ [S1]. Valid neighbors are those where indices $a,b,c$ satisfy $i-1 \le a \le i+1$, $j-1 \le b \le j+1$, $k-1 \le c \le k+1$, and lie within the grid bounds [S1].
        ii. Calculate the number of valid neighbors $|\mathcal{W}_{i,j,k}|$ [S1].
        iii. Compute the new voxel value using the update rule:
        $$ V^{(t+1)}_{i,j,k} = (1-\lambda)V^{(t)}_{i,j,k} + \frac{\lambda}{|\mathcal{W}_{i,j,k}|} \sum_{(a,b,c) \in \mathcal{W}_{i,j,k}} V^{(t)}_{a,b,c} $$
        where $\lambda = 0.35$ [S1].
    b. After processing all voxels, the field state advances to $V^{(t+1)}$ [S1].
3.  After 5 iterations, the final smoothed field is denoted $\tilde{V}$ [S1].
4.  Marching Cubes is performed again on $\tilde{V}$ [S1].
5.  For each intersected grid edge with endpoints $\mathbf{x}_0$ and $\mathbf{x}_1$, and corresponding scalar values $\tilde{V}(\mathbf{x}_0)$ and $\tilde{V}(\mathbf{x}_1)$, the isosurface vertex position $\mathbf{p}$ for isovalue $\tau$ is recomputed as:
    $$ \mathbf{p} = \mathbf{x}_0 + \frac{\tau - \tilde{V}(\mathbf{x}_0)}{\tilde{V}(\mathbf{x}_1) - \tilde{V}(\mathbf{x}_0)} (\mathbf{x}_1 - \mathbf{x}_0) $$
    [S1].
6.  Face normals are recomputed from the resulting triangle geometry [S1].

**Pitfalls:**
*   Smoothing affects vertex coordinates indirectly through filtered scalar values; triangle connectivity and vertex count may change if the filtered field alters the local Marching Cubes case [S1].
*   Boundary handling must strictly exclude invalid neighbors without padding to avoid introducing artificial data [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def field_smoothing_pass(field, nx, ny, nz, lambda_val=0.35, iterations=5):
    current_field = [[[field[i][j][k] for k in range(nz)] for j in range(ny)] for i in range(nx)]
    for t in range(iterations):
        next_field = [[[0.0 for k in range(nz)] for j in range(ny)] for i in range(nx)]
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    neighbor_sum = 0.0
                    neighbor_count = 0
                    for a in range(max(0, i-1), min(nx, i+2)):
                        for b in range(max(0, j-1), min(ny, j+2)):
                            for c in range(max(0, k-1), min(nz, k+2)):
                                neighbor_sum += current_field[a][b][c]
                                neighbor_count += 1
                    center_val = current_field[i][j][k]
                    avg_neighbor = neighbor_sum / neighbor_count
                    next_field[i][j][k] = (1 - lambda_val) * center_val + lambda_val * avg_neighbor
        current_field = next_field
    return current_field

def marching_cubes_edge_intersection(x0, x1, v0, v1, isovalue):
    denominator = v1 - v0
    t = (isovalue - v0) / denominator
    return [x0[i] + t * (x1[i] - x0[i]) for i in range(3)]
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Tested on a $256^3$ uniform Cartesian grid on a GPU [S1]. The same procedure is applicable to $512^3$ fields, though experiments for scalability evaluation used $512^3$ primarily for buffer capacity testing [S1].
*   **Strengths:** Suppresses local high-frequency variations and produces a more spatially coherent surface without modifying the mesh topology directly [S1].
*   **Limitations:** Does not address out-of-core streaming or tile-based caching for very large datasets; future work is needed for improved scalability and feature preservation [S1].
*   **When to use:** When the input scalar field contains high-frequency noise or stair-stepping artifacts that degrade the visual quality of the extracted isosurface [S1].

## Background
The method was introduced in the context of visual tools for 3D plasma simulation, specifically for GPU-based isosurface extraction of electromagnetic-potential scalar fields [S1]. It was developed to address the visual artifacts produced by raw scalar fields in plasma simulations, such as high-frequency variations that lead to noisy isosurfaces [S1]. The approach leverages GPU parallelism to apply the smoothing filter efficiently before the Marching Cubes extraction step [S1].

## Sources
[S1] Visual tools for 3D plasma simulation: GPU-based isosurface extraction ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC13674866/, fetched 2026-10-30
