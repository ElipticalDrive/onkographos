# Analytic Voxelization

Also called: Digitization, Digitization (T_o

## Overview
Analytic Voxelization converts parametrically defined continuous geometric objects ($Q_c$) into digital object representations ($D_p$) defined on a 3D grid [S1]. It solves the problem of mapping continuous descriptions into discrete structures by assigning voxels a membership value in $[0, 1]$ that reflects the fraction of the total voxel volume occupied by the object, rather than an all-or-none binary value [S1]. Unlike [Signed Distance Field Voxelization](3849-signed-distance-field-voxelization.md) which computes distance metrics, or [Surface-Aware Discretization](6820-surface-aware-discretization.md) which may use rasterization heuristics, this method relies on exact geometric integration of the object's volume against the voxel grid [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A parametrically defined continuous geometric object $Q_c$ (e.g., implicit surfaces, parametric solids) and a 3D grid definition (resolution, origin, spacing) [S1][G].
*   **Output:** A digital representation $D_p$ consisting of a 3D array of voxels, where each voxel stores a scalar value in $[0, 1]$ [S1].

**Data Structures:**
*   **Voxel Grid:** A 3D array $V$ of size $N_x \times N_y \times N_z$ [G]. Each element $V_{i,j,k}$ stores a float value representing the occupancy fraction [S1].
*   **Object Definition:** The continuous object $Q_c$ is defined by analytical equations or parametric surfaces that allow for the computation of volume intersections [S1].

**Steps:**
1.  **Grid Initialization:** Initialize the voxel grid $V$ with zeros [G].
2.  **Voxel Evaluation:** For each voxel $(i, j, k)$ in the grid:
    a. Determine the spatial bounds of the voxel volume $Vol_{i,j,k}$ in world space [G].
    b. Compute the intersection volume between the continuous object $Q_c$ and the voxel volume $Vol_{i,j,k}$ [S1].
    c. Compute the total volume of the voxel $Vol_{total}$ [G].
    d. Calculate the membership value $m = \frac{Vol_{intersect}}{Vol_{total}}$ [S1].
    e. Clamp $m$ to the range $[0, 1]$ [G].
    f. Store $m$ in $V_{i,j,k}$ [G].
3.  **Output:** Return the populated voxel grid $V$ [G].

**Formulas:**
The digitization operation is characterized by the transforms:
$$ T_o: Q_c \to Q $$
$$ T_b: S_c \to S $$
$$ T_s: Q_c \cup S_c \to D_p $$
where $Q_c$ and $S_c$ are the sets of all parametric object and surface descriptions, and $D_p$ is the digital representation [S1].

The membership value $m$ for a voxel is defined as:
$$ m = \frac{\text{Volume}(Q_c \cap \text{Voxel})}{\text{Volume}(\text{Voxel})} $$

**Parameters:**
*   **Grid Resolution:** Determines the size of $Vol_{total}$ [G].
*   **Object Precision:** The accuracy of the analytical intersection calculation [G].
Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Boundaries:** Voxels completely inside $Q_c$ get 1, completely outside get 0, and intersecting voxels get the fraction [S1].
*   **Precision:** Computing the exact intersection volume for complex parametric surfaces can be numerically unstable [G]. Use robust geometric predicates or adaptive subdivision for complex boundaries [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def analytic_voxelization(object_qc, grid_origin, grid_spacing, grid_dims):
    """
    Voxelize a continuous parametric object into a density grid.
    
    Args:
        object_qc: An object representing the continuous parametric geometry.
        grid_origin: Tuple (x, y, z) of the grid's minimum corner.
        grid_spacing: Float, the side length of a single voxel.
        grid_dims: Tuple (nx, ny, nz), the number of voxels in each dimension.
        
    Returns:
        A 3D list of shape (nx, ny, nz) with values in [0, 1].
    """
    nx, ny, nz = grid_dims
    voxel_volume = grid_spacing ** 3
    grid = [[[0.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # Determine spatial bounds of the voxel volume in world space [G]
                x_min = grid_origin[0] + i * grid_spacing
                y_min = grid_origin[1] + j * grid_spacing
                z_min = grid_origin[2] + k * grid_spacing
                x_max = x_min + grid_spacing
                y_max = y_min + grid_spacing
                z_max = z_min + grid_spacing
                
                # Compute intersection volume between object_qc and the axis-aligned box [G]
                intersect_vol = compute_intersection_volume(object_qc, (x_min, y_min, z_min), (x_max, y_max, z_max))
                
                # Calculate membership value m = Vol_intersect / Vol_total [S1]
                fraction = intersect_vol / voxel_volume
                
                # Clamp to [0, 1] [G]
                fraction = max(0.0, min(1.0, fraction))
                
                grid[i][j][k] = fraction
                
    return grid

def compute_intersection_volume(object_qc, box_min, box_max):
    # Computes the volume of intersection between object_qc and the axis-aligned box.
    # Implementation depends on the specific parametric definition of object_qc.
    # Not given in the sources.
    pass
```

## Subtopics

### [Monte Carlo 2D Voxelization](1734-monte-carlo-2d-voxelization.md)
Monte Carlo 2D Voxelization is a differentiable method for converting a 2D triangle mesh into a volumetric occupancy grid using Monte Carlo integration of the generalized winding number, with optional adaptive and stratified sampling. It computes voxel occupancy by sampling triangles and projecting samples into voxels, using a box filter to accumulate contributions. Unlike Analytic Voxelization which uses exact geometric integration, this method relies on stochastic sampling, making it robust to complex topology but introducing variance. It builds on Analytic Voxelization by providing a differentiable path for gradient-based optimization of mesh geometry.

### [Differentiable Voxelization (MC/CF)](1742-differentiable-voxelization-mc-cf.md)
Differentiable Voxelization converts parametrically defined continuous geometric objects, specifically simplicial meshes, into digital voxel representations (winding numbers or occupancy grids) while providing exact gradients with respect to mesh vertex positions. It solves the problem of integrating differentiable rendering or optimization pipelines with discrete voxel-based representations by avoiding the non-differentiable nature of standard rasterization or brute-force ray casting. Unlike Monte Carlo 2D Voxelization which relies on stochastic sampling, this method uses closed-form integration for piecewise linear surfaces and box filters, yielding deterministic and highly efficient results. It builds on Analytic Voxelization by extending analytic integration to support automatic differentiation.

### [Analytic Moment Voxelization](3307-analytic-moment-voxelization.md)
Analytic Moment Voxelization is a GPU-based technique for converting 3D polyhedra into digital volume representations by computing analytic moments of a polynomial density field over the polyhedron's volume. It uses geometric clipping and simplicial decomposition to derive exact moment integrals, rather than relying on sampling or rasterization.

### [Analytic Tetrahedron Voxelization](3724-analytic-tetrahedron-voxelization.md)
Analytic Tetrahedron Voxelization converts a parametrically defined continuous tetrahedral mesh into a digital voxel representation by computing physically conservative moments (volume, linear, quadratic) for each grid cell. Unlike standard binary voxelization which only stores occupancy, this method ensures that the total mass in each grid cell exactly equals the integral of the input density field over the cell, avoiding aliasing noise. It sets itself apart from Monte Carlo 2D Voxelization and Differentiable Voxelization (MC/CF) by providing exact, deterministic geometric intersection results rather than statistical approximations, and from Analytic Moment Voxelization by focusing specifically on the tetrahedral primitive and its robust clipping implementation [G].

### Precomputed Obstacle Voxelization
Precomputed Obstacle Voxelization involves precomputing voxelization for obstacles with simple analytic transformations and applying the inverse transformation during texture access [S2, unofficial]. When accessing inside-outside and obstacle velocity textures, texture coordinates are multiplied by the inverse of the transformation matrix to get the appropriate values [S2, unofficial]. This method only applies to simple analytic transformations (e.g., rigid translation and rotation), not complex skinning operations [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G] Standard implementation scales as $O(N_x N_y N_z \cdot C)$, where $C$ is the cost of computing the intersection volume for a single voxel.
*   **Memory Complexity:** Not given in the sources. [G] Standard implementation requires $O(N_x N_y N_z)$ for the output grid.
*   **Strengths:** Retains geometric accuracy by encoding partial occupancy; suitable for applications requiring precise volume calculations (e.g., radiation therapy planning, prosthesis design) [S1].
*   **Limitations:** Computationally expensive for complex objects due to the need for exact analytic integration [G]. Not suitable for real-time applications with highly dynamic complex meshes without precomputation or simplification [S2, unofficial].
*   **When to Use:** When exact volume fractions are required and the object geometry is simple enough for analytic intersection or can be precomputed [S2, unofficial].
*   **When Not to Use:** For real-time rendering of complex, dynamic meshes where performance is critical; consider Monte Carlo or rasterization-based methods instead [G].

## Background
The concept of digitizing continuous parametric objects into digital representations was introduced by Upadhyay and Goncalves [S1]. They proposed that digitization should retain the inaccuracies accompanying this operation by assigning membership values in $[0, 1]$ based on the fraction of voxel volume occupied [S1]. This approach allows for the visualization, manipulation, and analysis of continuous objects in conjunction with scene-derived objects [S1]. The method has been applied in fields such as prosthesis design and radiation therapy planning [S1]. Precomputed variants for obstacles have been discussed in the context of real-time fluid simulation [S2, unofficial].

## Sources
[S1] Imaging transforms for visualizing surfaces and volumes, https://doi.org/10.1007/bf03168529, fetched 2026-10-29
[S2] PDF Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
