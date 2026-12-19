# Volume SDF

Also called: Isocontour SDF Generation, SDF Rebuild, Volume to SDF Conversion

## Overview
The Volume SDF operation rebuilds a signed distance field from a given isocontour within a scalar volume, producing a new SDF at the same resolution as the input [S1]. It solves the problem of converting non-distance scalar fields (such as fog or density volumes) into proper signed distance fields for fast distance queries, or renormalizing existing SDFs that have been distorted [S1]. This method operates directly on volumetric data using either the Fast Marching Method (default) or the Fast Iterative Method [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A standard Houdini volume primitive containing a scalar field $v(\mathbf{x})$ [S1]. Note: VDB volumes are not supported [S1].
*   **Output:** A volume primitive of identical resolution and dimensions containing the rebuilt signed distance field $d(\mathbf{x})$ [S1].

**Data Structures:**
The input and output are dense 3D grids [S1]. The new SDF maintains the exact same resolution as the original volume [S1]. Let $\Delta_{\text{voxel}}$ denote the smallest current voxel size in the volume [S1].

**Parameters:**
1.  **Iso Surface ($I_{\text{iso}}$):** The scalar value in the input volume that defines the zero-level set of the new SDF [S1].
    *   Typical values: $0.5$ for fog volumes; $0$ for existing SDF sources [S1].
2.  **Invert (boolean):** If true, the sign of the generated SDF is flipped relative to the original volume's gradient direction [S1].
    *   Default: False, meaning the sign of the SDF matches the original, so higher values in the original are higher values in the result [S1].
    *   Use case: For fog volumes, set to True so the white areas of fog become negative, hence inside [S1].
3.  **Use Maximum Distance (boolean):** If true, computation stops for voxels beyond a specified distance from the isocontour [S1].
4.  **Maximum Distance ($D_{\text{max}}$):** The object-space distance threshold [S1]. Voxels farther than $D_{\text{max}}$ from the isocontour are clamped to $\pm D_{\text{max}}$ [S1].
5.  **Rebuild With Fast Iterative Method (boolean):** Selects the algorithm [S1].
    *   False: Uses the default Fast Marching Method [S1].
    *   True: Uses the Fast Iterative Method (FIM) [S1].
6.  **FIM Tolerance (Fraction of Voxel Size):** The signed distance at a voxel will be recomputed at each rebuilding iteration until it converges to the specified tolerance [S1]. This value is based on the fraction of the smallest current voxel size [S1]. For example, if the smallest voxel size of the volume is $0.05$ and the user-specified FIM tolerance is $0.001$, then the signed-distance value at a voxel will be recomputed until the new value changes by less than $0.05 \times 0.001$ [S1].
7.  **Max FIM Iterations ($K_{\text{max}}$):** The Fast Iterative Method will continually recompute the signed distance value of a voxel until it converges to the above tolerance [S1]. This repeats until all the voxels in the bandwidth (or entire field if bandwidth is turned off) have converged [S1]. In the unlikely event that the voxels do not converge, the maximum iteration parameter will allow the rebuilder to exit at this specified limit [S1]. This value should be several times larger than the bandwidth size to ensure that all the voxels in the band can be rebuilt [S1].

**Algorithm Steps:**

1.  **Initialization:**
    *   Create output field $d(\mathbf{x})$ initialized to infinity ($\infty$) for all voxels [G: Standard SDF initialization].
    *   Identify the **Frontier Set** $F$: voxels where $|v(\mathbf{x}) - I_{\text{iso}}| < \epsilon$ (where $\epsilon$ is a small threshold for numerical equality, effectively the isocontour voxels) [G: Standard isocontour extraction].
    *   For each voxel $\mathbf{x} \in F$, set $d(\mathbf{x}) = 0$ [G: Standard SDF initialization].
    *   Determine the sign convention: by default, the sign of the SDF matches the original volume's gradient direction, so higher input values yield higher output distances [S1]. If **Invert** is true, reverse this mapping [S1].

2.  **Propagation (Selection based on parameter):**

    *   **Case A: Fast Marching Method (Default)** [S1]
        *   Maintain a Min-Heap $H$ of voxels in $F$, keyed by their current $d(\mathbf{x})$ [G: Standard FMM implementation].
        *   While $H$ is not empty:
            1.  Extract voxel $\mathbf{x}_{\text{min}}$ with the smallest $d$ value from $H$ [G: Standard FMM implementation].
            2.  Mark $\mathbf{x}_{\text{min}}$ as "Fixed" [G: Standard FMM implementation].
            3.  For each neighbor $\mathbf{n}$ of $\mathbf{x}_{\text{min}}$:
                *   If $\mathbf{n}$ is not Fixed and not in $H$:
                    *   Compute tentative distance $d_{\text{tent}}$ using the Eikonal equation approximation based on neighbors' fixed distances [G: Standard FMM implementation].
                    *   Insert $\mathbf{n}$ into $H$ with key $d_{\text{tent}}$ [G: Standard FMM implementation].
                *   Else if $\mathbf{n}$ is in $H$:
                    *   Update key of $\mathbf{n}$ in $H$ to $\min(d_{\text{tent}}, \text{current key})$ [G: Standard FMM implementation].

    *   **Case B: Fast Iterative Method (FIM)** [S1]
        *   Initialize a set of "Active" voxels $A = F$ [G: Standard FIM implementation].
        *   Set iteration counter $k = 0$.
        *   While $A$ is not empty and $k < K_{\text{max}}$:
            1.  Create empty set $A_{\text{next}}$.
            2.  For each voxel $\mathbf{x} \in A$:
                *   Compute new distance $d_{\text{new}}(\mathbf{x})$ using the Fast Iterative update rule (typically averaging neighbors or solving the local quadratic equation) [G: Standard FIM implementation].
                *   Let $\Delta d = |d_{\text{new}}(\mathbf{x}) - d_{\text{old}}(\mathbf{x})|$ [G: Standard FIM implementation].
                *   If $\Delta d > \tau_{\text{frac}} \cdot \Delta_{\text{voxel}}$:
                    *   Update $d(\mathbf{x}) = d_{\text{new}}(\mathbf{x})$ [G: Standard FIM implementation].
                    *   Add neighbors of $\mathbf{x}$ to $A_{\text{next}}$ [G: FIM typically propagates changes to neighbors if the value changes significantly].
            3.  $A = A_{\text{next}}$.
            4.  $k = k + 1$.

3.  **Clamping and Boundary Conditions:**
    *   If **Use Maximum Distance** is true:
        *   For all voxels $\mathbf{x}$, if $|d(\mathbf{x})| > D_{\text{max}}$, clamp $d(\mathbf{x}) = \text{sign}(d(\mathbf{x})) \cdot D_{\text{max}}$ [S1].
    *   Apply boundary conditions. The node changes the volume boundary condition to SDF [S1]. To change to constant or streak, use the Primitive SOP [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_sdf(volume_data, iso_surface, invert, use_max_dist, max_dist, use_fim, fim_tolerance_frac, max_fim_iters, min_voxel_size):
    """
    Rebuilds a signed distance field from a volume.
    
    Args:
        volume_data: 3D list of shape (Nx, Ny, Nz) containing scalar values v(x).
        iso_surface: float, the isocontour value to become the zero level set.
        invert: bool, if True, flip the sign of the resulting SDF relative to input gradient.
        use_max_dist: bool, if True, clamp distances beyond max_dist.
        max_dist: float, the maximum distance to compute.
        use_fim: bool, if True use Fast Iterative Method, else Fast Marching Method.
        fim_tolerance_frac: float, fraction of min voxel size for FIM convergence.
        max_fim_iters: int, max iterations for FIM.
        min_voxel_size: float, the smallest current voxel size in the volume.
        
    Returns:
        3D list of shape (Nx, Ny, Nz) containing the signed distance field d(x).
    """
    import heapq
    import math
    
    Nx, Ny, Nz = len(volume_data), len(volume_data[0]), len(volume_data[0][0])
    d = [[[float('inf')] * Nz for _ in range(Ny)] for _ in range(Nx)]
    
    frontier = []
    for x in range(Nx):
        for y in range(Ny):
            for z in range(Nz):
                if abs(volume_data[x][y][z] - iso_surface) < 1e-6:
                    d[x][y][z] = 0.0
                    frontier.append((x, y, z))
                    
    # Determine sign convention based on input volume relative to iso_surface
    # Default: v >= iso_surface -> positive (exterior), v < iso_surface -> negative (interior)
    def get_sign(x, y, z):
        sign = 1.0 if volume_data[x][y][z] >= iso_surface else -1.0
        if invert:
            sign = -sign
        return sign

    if use_fim:
        active = set(frontier)
        for k in range(max_fim_iters):
            if not active:
                break
            next_active = set()
            for (x, y, z) in active:
                neighbors = get_neighbors(x, y, z, Nx, Ny, Nz)
                fixed_neighbors = [(nx, ny, nz) for (nx, ny, nz) in neighbors if d[nx][ny][nz] < float('inf')]
                if not fixed_neighbors:
                    continue
                # Standard FIM update: solve local Eikonal equation approximation [G]
                dists = sorted([d[nx][ny][nz] for (nx, ny, nz) in fixed_neighbors])
                if len(dists) >= 2:
                    d1, d2 = dists[0], dists[1]
                    new_dist = (d1 + d2 + math.sqrt((d1 - d2)**2 + 4 * min_voxel_size**2)) / 2
                else:
                    new_dist = dists[0] + min_voxel_size
                    
                delta = abs(new_dist - d[x][y][z])
                if delta > fim_tolerance_frac * min_voxel_size:
                    d[x][y][z] = new_dist * get_sign(x, y, z)
                    for (nx, ny, nz) in neighbors:
                        if d[nx][ny][nz] == float('inf'):
                            next_active.add((nx, ny, nz))
            active = next_active
    else:
        heap = []
        for (x, y, z) in frontier:
            heapq.heappush(heap, (0.0, x, y, z))
        while heap:
            dist, x, y, z = heapq.heappop(heap)
            if d[x][y][z] < dist:
                continue
            neighbors = get_neighbors(x, y, z, Nx, Ny, Nz)
            # Compute tentative distance from fixed neighbors [G]
            fixed_vals = [d[nx][ny][nz] for (nx, ny, nz) in neighbors if d[nx][ny][nz] < float('inf')]
            if not fixed_vals:
                continue
            min_fixed = min(fixed_vals)
            tentative = min_fixed + min_voxel_size
            for (nx, ny, nz) in neighbors:
                if d[nx][ny][nz] == float('inf'):
                    d[nx][ny][nz] = tentative
                    heapq.heappush(heap, (tentative, nx, ny, nz))
                    
    # Apply sign convention to all computed distances
    for x in range(Nx):
        for y in range(Ny):
            for z in range(Nz):
                if d[x][y][z] != float('inf'):
                    d[x][y][z] = d[x][y][z] * get_sign(x, y, z)
                    
    if use_max_dist:
        for x in range(Nx):
            for y in range(Ny):
                for z in range(Nz):
                    val = d[x][y][z]
                    if val > max_dist:
                        d[x][y][z] = max_dist
                    elif val < -max_dist:
                        d[x][y][z] = -max_dist
                        
    return d

def get_neighbors(x, y, z, Nx, Ny, Nz):
    neighbors = []
    for dx, dy, dz in [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]:
        nx, ny, nz = x+dx, y+dy, z+dz
        if 0 <= nx < Nx and 0 <= ny < Ny and 0 <= nz < Nz:
            neighbors.append((nx, ny, nz))
    return neighbors
```

## Operating characteristics
*   **Time Complexity:** The time complexity depends on the selected algorithm: the Fast Marching Method uses a heap-based approach, while the Fast Iterative Method uses an iterative sweep [S1]. The Fast Iterative Method is generally faster than the default Fast Marching Method, but it is not as accurate [S1].
*   **Memory Complexity:** $O(N)$ for storing the distance field and auxiliary structures (heap or active set) [G: Standard grid-based SDF storage].
*   **Performance:** The Fast Iterative Method is generally faster than the default Fast Marching Method, but it is not as accurate [S1]. This should be used when performance is prioritized over the accuracy of the SDF [S1].
*   **Limitations:**
    *   Does not work with VDB volumes; only standard Houdini volumes are supported [S1].
    *   FIM accuracy is lower than FMM [S1].
    *   Requires careful tuning of `Max FIM Iterations` to ensure convergence, especially for large bandwidths [S1].

## Background
The Volume SDF node has been available in Houdini since version 10.0 [S1]. It is part of the SOP (Surface Operator) network, allowing it to be used in procedural geometry workflows [S1]. It is often used in conjunction with Volume VOP, Volume Mix, and IsoOffset nodes [S1].

## Sources
[S1] Volume SDF - SideFX, https://www.sidefx.com/docs/houdini/nodes/sop/volumesdf.html, fetched 2026-10-27
