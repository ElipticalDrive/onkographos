# Distance-based Voxelization
Also called: Direct Voxelization of Geometric Objects, Distance-based Voxelization for Cubic Objects, Lagrangian Method Voxelization

## Overview
Distance-based Voxelization voxelizes objects directly without polygon conversion by including voxels where the distance to the surface $S$ is smaller than a threshold $t$ [S1]. It generates accurate, topologically correct 6- or 26-separating representations of geometric primitives while avoiding artifacts common in polygon-based rasterization [S1]. Unlike [Scanline and Geometric Primitives](10941-scanline-and-geometric-primitives.md), which relies on rasterizing triangles, this method operates in object space by measuring the Euclidean distance from voxel centers to the geometric surface [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A geometric surface definition $S$, a voxel grid resolution, and a distance threshold $t$ [S1].
*   **Output:** A 3D voxel grid where voxels are marked as part of the surface if their distance to $S$ is $\le t$ [S1]. The output forms a 6- or 26-separating representation [S1].

**Data Structures:**
*   **Voxel Grid:** A 3D array of booleans or integers [G]. The dimensions are derived from the bounding box of the object and the target resolution [G].
*   **Surface Definition:** Defined by an equation $f(x, y, z) = 0$ or parametric coordinates [S1].

**Steps:**
1.  **Define Bounding Volume:** Determine the subset of the voxel space in the vicinity of the surface $S$ to scan [S1].
2.  **Iterate Voxels:** For each voxel center $(x, y, z)$ in the subset, calculate the minimum distance to the surface $S$ [S1].
3.  **Distance Calculation:** For regular shapes like spheres and cylinders, measure the distance analytically [S1]. For general surfaces, use the Lagrangian Method to find the point on the surface minimizing the distance to the voxel center [S1].
4.  **Minimization Problem:** The distance is found by minimizing the squared Euclidean distance function:
    $$p(x, y, z) = (x - x_0)^2 + (y - y_0)^2 + (z - z_0)^2$$
    where $(x_0, y_0, z_0)$ is a point on the surface $S$ and $(x, y, z)$ is the voxel center [S1].
5.  **Solve for Surface Point:** If the surface allows (e.g., $x^2 + y^2 + kz = 0$), use analytical solutions to find $(x_0, y_0, z_0)$ [S1]. Otherwise, use numerical methods to solve the high-order polynomial equations resulting from the Lagrangian constraints [S1].
6.  **Mark Voxels:** If the calculated distance $d \le t$, mark the voxel as part of the surface [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def distance_based_voxelization(grid_bounds, resolution, threshold):
    """
    Voxelize a geometric surface based on distance.
    
    Args:
        grid_bounds: Tuple (min_x, max_x, min_y, max_y, min_z, max_z).
        resolution: Integer, target voxel count along the largest dimension.
        threshold: Float, maximum distance for inclusion.
    """
    # [G] Compute uniform voxel size from bounding box span
    span = max(grid_bounds[1] - grid_bounds[0], 
               grid_bounds[3] - grid_bounds[2], 
               grid_bounds[5] - grid_bounds[4])
    voxel_size = span / resolution
    
    # [G] Derive grid dimensions from bounds and voxel size
    dim_x = int((grid_bounds[1] - grid_bounds[0]) / voxel_size)
    dim_y = int((grid_bounds[3] - grid_bounds[2]) / voxel_size)
    dim_z = int((grid_bounds[5] - grid_bounds[4]) / voxel_size)
    grid = [[[False for _ in range(dim_z)] for _ in range(dim_y)] for _ in range(dim_x)]
    
    for i in range(dim_x):
        for j in range(dim_y):
            for k in range(dim_z):
                # [G] Compute voxel center coordinates
                x = grid_bounds[0] + (i + 0.5) * voxel_size
                y = grid_bounds[2] + (j + 0.5) * voxel_size
                z = grid_bounds[4] + (k + 0.5) * voxel_size
                
                # [Comment] The source does not provide the numerical solver algorithm.
                # It states that for general surfaces, the Lagrangian Method minimizes
                # p(x,y,z) and requires solving high-order polynomial equations numerically [S1].
                # For regular shapes, analytical distance formulas are used [S1].
                x0, y0, z0 = find_closest_point_on_surface(x, y, z)
                
                # Calculate squared Euclidean distance
                dist_sq = (x - x0)**2 + (y - y0)**2 + (z - z0)**2
                
                # Check threshold against squared distance
                if dist_sq <= threshold**2:
                    grid[i][j][k] = True
                    
    return grid

def find_closest_point_on_surface(x, y, z):
    # [Comment] The source does not specify the implementation for finding (x0, y0, z0).
    # It requires minimizing the squared distance function using the Lagrangian Method [S1].
    raise NotImplementedError("Solver algorithm not provided in source [S1]")
```

**Parameters:**
*   **Threshold ($t$):** Determines the thickness of the voxelized shell and was chosen to achieve 6-separability in the source example [S1].
*   **Resolution:** The source used a $256 \times 256 \times 256$ grid [S1].
*   **Surface Parameters:** Sphere radius: 61.4 [S1]. Cylinder radius: 49.7 and height: 158.2 [S1]. Function parameter $k$ for $x^2 + y^2 + kz = 0$: 10.0 [S1].

**Edge Cases and Pitfalls:**
*   **High-Order Polynomials:** Solutions via the Lagrangian Method may require solving high-order polynomial equations without analytical solutions, requiring numerical methods for high accuracy [S1].
*   **Non-Planar Objects:** The topological correctness of the method for non-planar objects needs further proof [S1].

## Subtopics

### [Volume-Sampled Antialiasing](11212-volume-sampled-antialiasing.md)
A 3D object-space technique that performs antialiasing once on a view-independent representation during modeling to produce alias-free 3D models stored in a volume buffer. Unlike 2D scan-converted graphics antialiasing, it emphasizes producing smooth, alias-free 3D models suitable for volume graphics manipulations. Choose it when generating view-independent, topologically clean models for volume rendering pipelines.

### [Ray-Stabbing Voxelization](24442-ray-stabbing-voxelization.md)
Converts a polygonal model into a volume model by computing a signed distance map, which is then used to reconstruct a closed, watertight polygonal surface. It explicitly targets topological repair of CAD/VR models through hardware-accelerated orthographic projection depth maps rather than sampling for antialiasing purposes. Choose it when repairing holes, nested geometries, or overlapping surfaces in CAD/VR assets.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Proportional to the volume of the bounding box of the voxel grid [G].
*   **Measured Performance:** The source implementation was noted as "non optimized" [S1]. It was tested on a $256 \times 256 \times 256$ grid with a sphere of radius 61.4, a cylinder of radius 49.7 and height 158.2, and a function $x^2 + y^2 + 10.0z = 0$ [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Provides accurate, topologically correct representations without polygon conversion artifacts [S1]. Guarantees minimality and accuracy for polygon meshes [S1].
*   **Limitations:** Computationally expensive for general surfaces due to the need for numerical solutions to high-order polynomials [S1]. The source implementation was noted as "non optimized" [S1].
*   **When to Use:** When high accuracy and topological correctness are required for regular shapes or when avoiding polygon rasterization artifacts is critical [S1].
*   **When Not to Use:** Not given in the sources.

## Background
This method was presented by Cohen and Kaufman in "An Accurate Method for Voxelizing Polygon Meshes" [S1]. It extends traditional voxelization by allowing direct voxelization of geometric objects (spheres, cylinders, implicit functions) without first converting them to polygon meshes [S1]. The authors claim this approach forms the basis for a new breed of voxelization algorithms that rely on geometric distance for desirable topological and geometrical characteristics [S1]. The work was partially supported by Ford Motor Company [S1].

## Sources
[S1] An Accurate Method for Voxelizing Polygon Meshes, https://web.eecs.utk.edu/~huangj/papers/polygon.pdf, fetched 2026-10-29
