# Distance-based Voxelization

Also called: Direct Voxelization of Geometric Objects, Distance-based Voxelization for Cubic Objects, Lagrangian Method Voxelization

## Overview
Distance-based Voxelization directly maps geometric primitives (such as spheres, cylinders, or implicit surfaces) into a discrete volumetric grid without an intermediate polygon mesh conversion [S1]. It includes a voxel in the representation if the Euclidean distance from the voxel center to the geometric surface $S$ is smaller than a threshold $t$ [S1]. Unlike sibling methods that rely on polygon conversion or ray-stabbing of polygonal boundaries, this approach operates in object space by directly evaluating distances to geometric primitives, prioritizing efficiency and accuracy [S1].

## How it works
**Inputs:**
- Geometric definition of surface $S$ (e.g., implicit equation, parametric form, or primitive parameters) [S1].
- Grid resolution $(N_x, N_y, N_z)$ and bounding box [G].
- Distance threshold $t$ (chosen to guarantee 6- or 26-separability) [S1].

**Outputs:**
- A 3D voxel grid where each voxel is marked as part of the surface if its distance to $S$ is $\le t$, otherwise outside [G].

**Data Structures:**
- A 3D array `voxels[N_x][N_y][N_z]` of boolean or integer types [G].
- For general surfaces, a function $f(x,y,z)=0$ defining $S$ [S1].

**Steps:**
1. **Define Domain:** Establish the 3D grid covering the bounding volume of the object $S$ [G].
2. **Subset Selection:** Identify voxels in the vicinity of the surface $S$ to scan efficiently [S1].
3. **Distance Evaluation:** For each voxel center $(x, y, z)$ in the subset, calculate the minimum Euclidean distance to $S$ [S1]. For regular shapes, use analytical formulas [S1]. For general surfaces, use the Lagrangian Method to find the point $(x_0, y_0, z_0)$ on $S$ that minimizes the distance [S1].
4. **Thresholding:** If the distance $d \le t$, set `voxels[x][y][z] = 1`; otherwise, set to 0 [S1].
5. **Separability Check:** Ensure the resulting representation satisfies 6- or 26-connectivity separability requirements [S1].

**Formulas:**
The distance minimization problem is defined by minimizing the squared Euclidean distance function [S1]:
$$p(x, y, z) = (x - x_0)^2 + (y - y_0)^2 + (z - z_0)^2$$
where $(x, y, z)$ is the voxel center and $(x_0, y_0, z_0)$ is a point on the surface $S$ [S1].

For the Lagrangian Method, the problem is to find $(x_0, y_0, z_0)$ on $S$ defined by $f(x_0, y_0, z_0) = 0$ that minimizes $p(x, y, z)$ [S1]. This involves solving the system of equations derived from the Lagrange multipliers:
$$\nabla p = \lambda \nabla f$$
$$f(x_0, y_0, z_0) = 0$$
where $\lambda$ is the Lagrange multiplier [G].

**Parameters:**
- Threshold $t$: Chosen to guarantee 6- or 26-separability. Specific values are not given in the sources; the authors chose parameter values arbitrarily [S1].
- Example parameters from source: Sphere radius 61.4, Cylinder radius 49.7 and height 158.2, Function parameter $k=10.0$ for $x^2 + y^2 + kz = 0$ [S1].

**Edge Cases and Pitfalls:**
- **High-Order Polynomials:** Solving for the closest point on general surfaces using the Lagrangian Method may require solving high-order polynomial equations that lack analytical solutions [S1]. Numerical methods must be used for high accuracy [S1].
- **Non-Planar Objects:** The topological correctness of the method for non-planar objects needs further proof [S1].
- **Efficiency:** The method is described as non-optimized in the source; efficient scanning of the voxel space vicinity is critical for performance [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def distance_based_voxelization(surface_func, grid_min, grid_max, resolution, threshold):
    """
    Voxelize a geometric surface based on distance threshold.
    
    Args:
        surface_func: Callable returning (x0, y0, z0) for regular shapes, 
                      or defining f(x,y,z)=0 for general surfaces.
        grid_min: Tuple (min_x, min_y, min_z) defining grid origin.
        grid_max: Tuple (max_x, max_y, max_z) defining grid extent.
        resolution: Tuple (Nx, Ny, Nz) defining grid dimensions.
        threshold: Float, maximum distance to include a voxel.
        
    Returns:
        3D list of booleans representing the voxelized surface.
    """
    Nx, Ny, Nz = resolution
    voxels = [[ [False for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    dx = (grid_max[0] - grid_min[0]) / Nx
    dy = (grid_max[1] - grid_min[1]) / Ny
    dz = (grid_max[2] - grid_min[2]) / Nz
    
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                x = grid_min[0] + (i + 0.5) * dx
                y = grid_min[1] + (j + 0.5) * dy
                z = grid_min[2] + (k + 0.5) * dz
                dist = compute_distance_to_surface(surface_func, x, y, z)
                if dist <= threshold:
                    voxels[i][j][k] = True
    return voxels

def compute_distance_to_surface(surface_func, x, y, z):
    """
    Computes the minimum Euclidean distance from point (x,y,z) to the surface.
    Uses analytical formulas for regular shapes, Lagrangian method for general surfaces.
    """
    # For regular shapes (sphere, cylinder), use analytical distance formulas [S1].
    # For general surfaces, use the Lagrangian Method to find the point (x0, y0, z0) on S
    # that minimizes the distance to (x, y, z) [S1].
    # The sources do not provide a specific numerical solver for high-order polynomial equations.
    # A standard numerical optimization routine (e.g., Newton-Raphson or gradient descent) 
    # would be implemented here to solve the Lagrange multiplier system [G].
    # Placeholder for numerical solver step: sources do not give it.
    return 0.0
```

## Subtopics

### [Volume-Sampled Antialiasing](11212-volume-sampled-antialiasing.md)
A technique that produces alias-free 3D models by performing antialiasing on a view-independent representation during modeling. It differs by focusing on smooth, alias-free models for volume graphics manipulations rather than just display aesthetics.

### [Ray-Stabbing Voxelization](24442-ray-stabbing-voxelization.md)
Converts polygonal models to volume models using signed distance maps to repair topological issues like holes and nested geometries. It targets CAD/VR model repair through hardware-accelerated depth maps, whereas distance-based voxelization focuses on direct geometric object voxelization.

## Operating characteristics
- **Time Complexity:** Depends on the number of voxels in the vicinity of the surface and the cost of distance calculation [S1].
- **Memory Complexity:** $O(N_x N_y N_z)$ for the voxel grid [G].
- **Performance:** The source implementation was non-optimized [S1].
- **Strengths:** Direct voxelization without polygon conversion; accurate and topologically correct for regular shapes; eliminates common voxelization artifacts at edges and vertices [S1].
- **Limitations:** Requires numerical methods for general surfaces [S1]. Topological correctness for non-planar objects is not fully proven [S1]. Efficiency needs optimization [S1].
- **When to Use:** When direct voxelization of geometric primitives is desired for efficiency and accuracy, especially for regular shapes or when topological correctness is critical [S1].
- **When Not to Use:** For complex polygonal meshes where polygon-based methods are more established; when real-time performance is critical and numerical optimization is too slow [G].

## Background
Originated from research on accurate voxelization of polygon meshes, which was extended to direct voxelization of geometric objects [S1]. The method was demonstrated on cubic objects such as spheres, cylinders, and implicit functions [S1]. The work was partially supported by Ford Motor Company [S1]. The approach is based on the principle that voxels can be included if their distance to the surface is below a threshold, providing a foundation for voxelization algorithms relying on geometric distance [S1].

## Sources
[S1] An Accurate Method for Voxelizing Polygon Meshes, https://web.eecs.utk.edu/~huangj/papers/polygon.pdf, fetched 2026-10-29
