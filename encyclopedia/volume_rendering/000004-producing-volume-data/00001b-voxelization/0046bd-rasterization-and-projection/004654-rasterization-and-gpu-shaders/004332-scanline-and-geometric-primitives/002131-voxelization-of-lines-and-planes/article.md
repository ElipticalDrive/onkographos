# Voxelization of Lines and Planes

Also called: Slab-based Voxelization, N-separating Voxelization, 6-separating voxelization, 26-separating voxelization, 26-Separating Plane Voxelization

## Overview
This method generates a discrete, topologically correct volumetric representation of 2D lines and 3D planes by defining a "slab" of voxels around the geometric primitive [S2]. It solves the problem of ensuring N-separability (preventing N-connected ray paths from penetrating the surface) and N-minimality (excluding unnecessary voxels) for planar primitives [S1, unofficial][S2]. It sets itself apart from standard scanline algorithms by using a distance criterion based on the surface normal and grid geometry to determine voxel inclusion, rather than simple midpoint tests or fixed-width fills [S2].

## How it works
**Inputs:**
*   Geometric primitive: A 2D line segment or a 3D plane defined by equation $A_p X + B_p Y + C_p Z + D_p = 0$ [S2].
*   Grid parameters: Voxel width $L$, grid resolution $(N_x, N_y, N_z)$, and bounding box [S2].
*   Separability type $N \in \{4, 6, 8, 26\}$, determining the connectivity of the ray path to be blocked [S2].

**Outputs:**
*   A set of voxels $\tilde{S}$ (binary volume) where voxels are marked "black" (1) if they belong to the slab, and "white" (0) otherwise [S2].

**Data Structures:**
*   **Voxel Grid:** A 3D array of boolean or integer values, indexed by integer coordinates $(x, y, z)$ [G].
*   **Plane Coefficients:** Normalized coefficients $(A_p, B_p, C_p, D_p)$ [S2].

**Preprocessing:**
1.  **Normalization:** Ensure the plane normal is normalized such that $\sqrt{A_p^2 + B_p^2 + C_p^2} = 1$ [S2].
2.  **Degeneracy Handling:** Handle cases where the surface passes exactly through a corner, edge, or face by applying infinitesimal perturbation [S1, unofficial]. This ensures intersections occur strictly inside voxels, avoiding ambiguous boundary conditions [S1, unofficial].

**Thickness Calculation:**
The thickness parameter $t$ defines the half-width of the slab [S2]. It is derived from the voxel width $L$ and the angle between the grid's diagonal/edge and the plane normal [S2].
*   **For 2D Lines:**
    *   $t_4 = \frac{L}{2 \cos \beta}$, where $\beta$ is the angle between the normal and the pixel diagonal [S2].
    *   $t_8 = \frac{L}{2 \cos \alpha}$, where $\alpha$ is the angle between the normal and the pixel diagonal [S2].
*   **For 3D Planes:**
    *   $t_6 = \frac{L}{2 \cos \beta}$, where $\beta$ is the angle between the normal and the normal to the face of the voxel [S2].
    *   $t_{26} = \frac{L}{2 \sqrt{3} \cos \alpha}$, where $\alpha$ is the angle between the voxel diagonal $K$ and the plane normal $N$ [S2].

**Voxel Inclusion Test:**
For each voxel center $(x, y, z)$ within the grid bounds:
1.  Calculate the signed distance from the center to the plane: $val = A_p x + B_p y + C_p z + D_p$ [S2].
2.  Include the voxel in $\tilde{S}$ if $-t \leq val \leq t$ [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxelize_plane(Ap, Bp, Cp, Dp, L, Nx, Ny, Nz, N_separability):
    """
    Voxelize a 3D plane into a 3D grid using slab-based N-separating voxelization.
    
    Args:
        Ap, Bp, Cp, Dp: Plane equation coefficients (Ax + By + Cz + D = 0).
        L: Voxel width (grid spacing).
        Nx, Ny, Nz: Grid dimensions.
        N_separability: 6 or 26.
        
    Returns:
        grid: 3D boolean array of shape (Nx, Ny, Nz).
    """
    # 1. Normalize the normal vector
    mag = math.sqrt(Ap**2 + Bp**2 + Cp**2)
    if mag == 0:
        raise ValueError("Zero normal vector")
    Ap /= mag
    Bp /= mag
    Cp /= mag
    
    # 2. Determine thickness t based on separability
    if N_separability == 26:
        # alpha is angle between voxel diagonal (1,1,1) and plane normal (Ap,Bp,Cp)
        # cos(alpha) = |Ap + Bp + Cp| / sqrt(3)
        cos_alpha = abs(Ap + Bp + Cp) / math.sqrt(3)
        if cos_alpha == 0:
            t = L / 2.0  # Fallback for degenerate alignment
        else:
            t = L / (2.0 * math.sqrt(3) * cos_alpha)
    elif N_separability == 6:
        # beta is angle between plane normal and voxel face normal (axis-aligned)
        # cos(beta) = max(|Ap|, |Bp|, |Cp|)
        cos_beta = max(abs(Ap), abs(Bp), abs(Cp))
        if cos_beta == 0:
            t = L / 2.0
        else:
            t = L / (2.0 * cos_beta)
    else:
        raise ValueError("Only 6 and 26 separability are defined for 3D planes in source.")

    # 3. Initialize grid
    grid = [[[False for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    
    # 4. Evaluate voxels
    for x in range(Nx):
        for y in range(Ny):
            for z in range(Nz):
                val = Ap * x + Bp * y + Cp * z + Dp
                if -t <= val <= t:
                    grid[x][y][z] = True
                else:
                    grid[x][y][z] = False
                    
    return grid
```

**Edge Cases and Pitfalls:**
*   **26-Holes:** If a voxel is intersected by the plane but excluded, it creates a 26-hole [S2]. The proof demonstrates that if such a voxel $P$ exists with neighbors $Q$ and $R$ on opposite sides not included, the distance from the center $C$ to the plane must be $\leq t_{26}$, meaning $P$ should have been included [S2].
*   **Minimality:** The method guarantees minimality; removing any included voxel would introduce a hole [S2].
*   **Performance:** The naive implementation described is non-optimized [S2]. An efficient incremental algorithm is needed for faster voxelization [S2].

## Subtopics

### [4-Separating Line Voxelization](2502-4-separating-line-voxelization.md)
A method to generate a discrete, 4-separating, and 4-minimal voxel representation of a 2D line segment. It solves the problem of ensuring topological correctness (no 4-holes) and efficiency (no redundant voxels) for line primitives in a grid. It sets itself apart from standard scanline algorithms by dynamically calculating a thickness threshold $t_4$ based on the line's angle relative to the grid axes, rather than using a fixed width or simple midpoint tests.

## Operating characteristics
*   **Time Complexity:** $O(N_x N_y N_z)$ for the naive voxel-center evaluation approach [G]. The source notes that timing results are based on a non-optimized implementation and that an efficient incremental algorithm is needed [S2].
*   **Memory Complexity:** $O(N_x N_y N_z)$ to store the binary voxel grid [G].
*   **Measured Performance:** VPM (Voxels per millisecond) is used as a metric [S2]. Performance decreases as the number of voxels increases due to linked list maintenance costs in the implementation [S2]. Scene alignment and polygon size affect VPM; larger polygons like those in the 'Connector' scene yield higher VPM than smaller polygons like those in the 'Pump' scene [S2].
*   **Strengths:** Guarantees topological correctness (N-separability) and minimality [S2]. Eliminates common voxelization artifacts at edges and vertices [S2].
*   **Limitations:** 26-separating voxelization produces significantly more Vertex and Edge Voxels than 6-separating voxelization, though Body Voxels are similar [S2]. Visually, 6- and 26-separating models are virtually indistinguishable, making 6-separating preferable for display purposes due to lower computational cost [S2].
*   **When to use:** When topological correctness is critical (e.g., ray casting where ray paths are constrained to N-connectivity) [G].
*   **When not to use:** When visual fidelity is the only concern and performance is paramount; 6-separating is faster and visually similar [S2].

## Background
The method originates from research into topological approaches to voxelization [S1, unofficial]. Cohen-Or and Kaufman provided in-depth analysis of separability [S1, unofficial]. The specific slab-based method for planes and polygons was presented in "An Accurate Method for Voxelizing Polygon Meshes" [S2], which introduced the distance criterion based on the normal vector to ensure both separability and minimality [S2]. Existing algorithms did not provide a mechanism to guarantee both separability and minimality, especially for polygon meshes where edge and vertex regions pose difficulties [S2].

## Sources
[S1] A Topological Approach to Voxelization, https://research.nvidia.com/sites/default/files/pubs/2013-06_A-Topological-Approach/laine2013egsr_paper.pdf, fetched 2026-10-29 (unofficial)
[S2] An Accurate Method for Voxelizing Polygon Meshes, https://web.eecs.utk.edu/~huangj/papers/polygon.pdf, fetched 2026-10-29
