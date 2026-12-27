# Voxelization of Lines and Planes

Also called: Slab-based Voxelization, N-separating Voxelization, 6-separating voxelization, 26-separating voxelization, 26-Separating Plane Voxelization

## Overview
This method generates a discrete, topologically correct voxel representation of 2D lines and 3D planes by defining a "slab" of thickness $t$ around the geometric primitive [S2]. It guarantees **N-separability** (no N-connected ray paths penetrate the surface) and **N-minimality** (no redundant voxels) for $N \in \{4, 6, 8, 26\}$ [S2]. It sets itself apart from standard rasterization or simple distance-thresholding by deriving the slab thickness $t$ analytically from the surface normal and grid resolution to strictly prevent topological holes (e.g., 26-holes) [S2]. Unlike [3D Scan-conversion](1895-3d-scan-conversion.md) which may fill volumes, this method produces a thin shell; unlike [Distance-based Voxelization](3500-distance-based-voxelization.md) which uses a fixed radius, this method uses a normal-dependent thickness [S2].

## How it works
**Inputs:**
*   Geometric primitive: A 2D line segment or a 3D plane defined by $A_p X + B_p Y + C_p Z + D_p = 0$ [S2].
*   Grid parameters: Voxel width $L$, grid resolution [S2].
*   Separability type $N$: 4, 6, 8, or 26 [S2].

**Outputs:**
*   A set of voxel indices $\tilde{S}$ representing the discretized surface [S2].

**Data Structures:**
*   **Voxel Grid:** A 3D array (or sparse structure) of boolean values (0/1) or integers [G].
*   **Plane Equation Coefficients:** $A_p, B_p, C_p, D_p$ [S2].

**Parameters:**
*   $L$: Voxel width (grid spacing) [S2].
*   $t_N$: Slab thickness threshold for separability $N$ [S2].

**Formulas for Thickness:**
The thickness $t$ is calculated based on the angle between the surface normal and the grid diagonal/face normal to ensure minimality [S2]:

1.  **2D Line (4-separating):**
    $$t_4 = \frac{L}{2 \cos \beta}$$
    Where $\beta$ is the angle between the line normal and the pixel diagonal [S2].

2.  **2D Line (8-separating):**
    $$t_8 = \frac{L}{2 \cos \alpha}$$
    Where $\alpha$ is the angle between the line normal and the pixel diagonal [S2].

3.  **3D Plane (6-separating):**
    $$t_6 = \frac{L}{2 \cos \beta}$$
    Where $\beta$ is the angle between the plane normal and the normal to the voxel face [S2].

4.  **3D Plane (26-separating):**
    $$t_{26} = \frac{L}{2 \sqrt{3} \cos \alpha}$$
    Where $\alpha$ is the angle between the plane normal and the voxel space diagonal [S2].

**Algorithm Steps:**

1.  **Normalize Plane:** Ensure $\sqrt{A_p^2 + B_p^2 + C_p^2} = 1$ [S2].
2.  **Calculate Thickness:** Compute $t_N$ using the appropriate formula based on the desired separability $N$ and the normal vector components [S2].
3.  **Iterate Voxels:** For each voxel $(x, y, z)$ in the bounding volume of the primitive:
    a. Calculate the signed distance from the voxel center to the plane:
       $$val = A_p x + B_p y + C_p z + D_p$$
    b. Check if the voxel center lies within the slab:
       $$-t_N \leq val \leq t_N$$
    c. If true, mark voxel $(x, y, z)$ as occupied (1); otherwise, mark as empty (0) [G].
4.  **Handle Degeneracies:** Use infinitesimal perturbation if the surface passes exactly through a corner, edge, or face to ensure intersection happens strictly inside a voxel, avoiding ambiguous boundary cases [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxelize_plane(Ap, Bp, Cp, Dp, L, N, grid_bounds):
    """
    Voxelize a plane for N-separability.
    Ap, Bp, Cp, Dp: Plane equation coefficients.
    L: Voxel width.
    N: Separability type (6 or 26 for 3D; 4 or 8 for 2D).
    grid_bounds: Tuple of (min_x, max_x, min_y, max_y, min_z, max_z).
    """
    # 1. Normalize normal vector
    norm = math.sqrt(Ap**2 + Bp**2 + Cp**2)
    Ap /= norm
    Bp /= norm
    Cp /= norm
    
    # 2. Calculate thickness t_N
    if N == 26:
        # Alpha is angle between normal and voxel diagonal (1,1,1)
        cos_alpha = abs(Ap + Bp + Cp) / math.sqrt(3)
        if cos_alpha == 0:
            cos_alpha = 1e-9
        t = L / (2 * math.sqrt(3) * cos_alpha)
    elif N == 6:
        # Beta is angle between normal and nearest face normal
        cos_beta = max(abs(Ap), abs(Bp), abs(Cp))
        if cos_beta == 0:
            cos_beta = 1e-9
        t = L / (2 * cos_beta)
    elif N == 8:
        # 2D case
        cos_alpha = abs(Ap + Bp) / math.sqrt(2)
        if cos_alpha == 0:
            cos_alpha = 1e-9
        t = L / (2 * cos_alpha)
    elif N == 4:
        # 2D case
        cos_beta = max(abs(Ap), abs(Bp))
        if cos_beta == 0:
            cos_beta = 1e-9
        t = L / (2 * cos_beta)
    else:
        raise ValueError("Unsupported N")

    # 3. Iterate and classify
    voxels = []
    min_x, max_x, min_y, max_y, min_z, max_z = grid_bounds
    for x in range(min_x, max_x):
        for y in range(min_y, max_y):
            for z in range(min_z, max_z):
                # Center of voxel
                cx = x + 0.5
                cy = y + 0.5
                cz = z + 0.5
                
                val = Ap * cx + Bp * cy + Cp * cz + Dp
                
                if -t <= val <= t:
                    voxels.append((x, y, z))
                    
    return voxels
```

**Edge Cases and Pitfalls:**
*   **26-Holes:** If a voxel is intersected by the plane but excluded, it creates a 26-hole [S2].
*   **Degeneracies:** Surfaces passing exactly through voxel corners/edges must be handled via infinitesimal perturbation to ensure the intersection target lies strictly inside a voxel [S1, unofficial].
*   **Minimality:** The method guarantees minimality by using the exact threshold derived from the normal [S2].

## Subtopics

### [4-Separating Line Voxelization](2502-4-separating-line-voxelization.md)
A method to generate a discrete, 4-separating, and 4-minimal voxel representation of a 2D line segment. It solves the problem of ensuring topological correctness (no 4-holes) and efficiency (no redundant voxels) for line primitives in a grid. It sets itself apart from standard scanline algorithms by dynamically calculating a thickness threshold $t_4$ based on the line's angle relative to the grid axes, rather than using a fixed width or simple midpoint tests.

## Operating characteristics
*   **Time Complexity:** $O(V)$ where $V$ is the number of voxels in the bounding volume [S2].
*   **Memory Complexity:** Proportional to the number of voxels in the output set $\tilde{S}$ [G].
*   **Performance:** Measured on a non-optimized implementation [S2].
*   **Strengths:** Guarantees topological correctness (separability) and minimality [S2].
*   **Limitations:** Requires calculation of normal-dependent thickness [S2].
*   **When to use:** When topological correctness (e.g., for ray marching without penetration) is critical [G].
*   **When not to use:** When visual fidelity is the only concern and speed is paramount [G].

## Background
*   **Origin:** The method was presented in "An Accurate Method for Voxelizing Polygon Meshes" [S2].
*   **Development:** It extends 2D scan-line algorithms to 3D by using a distance criterion (thickness $t$) derived from the normal vector [S2].
*   **Usage:** Used in surface graphics for converting polygon meshes to voxel data for volume rendering, ensuring that ray casting against the voxelized surface does not penetrate the original separating surface [S1, unofficial][S2].

## Sources
[S1] A Topological Approach to Voxelization, https://research.nvidia.com/sites/default/files/pubs/2013-06_A-Topological-Approach/laine2013egsr_paper.pdf, fetched 2026-10-29 (unofficial)
[S2] An Accurate Method for Voxelizing Polygon Meshes, https://web.eecs.utk.edu/~huangj/papers/polygon.pdf, fetched 2026-10-29
