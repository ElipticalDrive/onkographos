# Multiresolution Distance Volumes for Progressive Surface Compression

Also called: Multiresolution Distance Volumes, Wavelet-compressed Signed-Distance Volumes

## Overview
This method compresses surfaces by storing them as wavelet-compressed signed-distance volumes, enabling the representation of surfaces with complex topology and arbitrary numbers of components within a single multiresolution data structure [S1]. Unlike subdivision surface methods that require coarse base mesh construction and explicit topology tracking, this approach performs all operations on regularly sampled volumes, dispensing with the algorithmic complexity of base mesh generation [S1]. It builds on [Progressive Compression System](7668-progressive-compression-system.md) by providing a location-based thresholding scheme and progressive bit ordering that reduces geometric error compared to methods that do not consider wavelet coefficient location [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A surface defined by a triangle mesh or an isosurface from regularly sampled volumetric data [S1].
*   **Output:** A progressive bit stream representing the compressed surface [S1]. The surface is reconstructed by extracting the isosurface with zero distance from the decoded signed-distance volume [S1].

**Data Structures:**
*   **Distance Volume:** A trivariate function (regularly spaced 3D grid) where each sample $s$ stores:
    *   `distance`: The approximate signed distance value $d(x)$ [S1].
    *   `closest_point`: The 3D coordinates of the closest point on the original surface $\Gamma$ [S1].
    *   `sign`: The sign of the distance (negative on one side, positive on the other) [S1].
*   **Wavelet Coefficients:** Linear B-spline wavelet coefficients derived from the distance volume [S1].

**Formulas:**
The signed distance from a surface $\Gamma$ is defined as [S1]:
$$ d(x) = \text{sign}(x) \cdot \min_{y \in \Gamma} ||x - y|| $$
where $\text{sign}(\cdot)$ is negative on one side of the surface and positive on the other [S1].

The L2 error metric for evaluation is defined by taking the maximum of $D(X, Y)$ and $D(Y, X)$, where [S1]:
$$ D(X, Y) = \max_{x \in X} \min_{y \in Y} ||x - y|| $$
and $D(x, Y)$ is the Euclidean distance from a point $x \in X$ to the closest point on $Y$ [S1]. All errors are relative to the bounding box diagonal length [S1].

**Steps:**
1.  **Distance Transform:** Apply a modified distance-transform algorithm to the input surface to produce an approximation of the actual distance function based on the closest-point propagation algorithm of Breen [S1]. The algorithm runs in $O(n)$ time [S1].
    *   **Initialization:** Initialize the zero set (cells intersecting the surface) with closest-point information and signs [S1].
    *   **Propagation:** Propagate the closest points and signs to the rest of the volume samples using a point sampling approach [S1].
2.  **Wavelet Decomposition:** Apply a linear B-spline wavelet decomposition to the implicit signed-distance function to achieve a multiresolution representation [S1].
3.  **Thresholding:** Apply a thresholding algorithm that sets a large number of wavelet coefficients to zero [S1]. This step uses distance information to ensure that only coefficients whose support intersects the zero set (the surface) are retained, preventing geometric errors [S1, 11849-distance-based-thresholding.md]. This results in a compressed size related to the surface complexity [S1].
4.  **Coding:** Produce a progressive bit stream using a zero-tree coder [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Cell:
    def __init__(self):
        self.distance = 0.0
        self.closest_point = (0.0, 0.0, 0.0)
        self.sign = 0
        self.bbox = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # min_x, min_y, min_z, max_x, max_y, max_z
        self.center = (0.0, 0.0, 0.0)

def compress_surface(surface, grid_dims, cell_size):
    # Step 1: Distance Transform
    volume = create_volume_grid(grid_dims, cell_size)
    zero_set = []
    
    # Identify zero set cells (intersecting surface)
    for x in range(grid_dims[0]):
        for y in range(grid_dims[1]):
            for z in range(grid_dims[2]):
                cell = volume[x][y][z]
                if intersects_surface(surface, cell):
                    zero_set.append(cell)
                    cell.closest_point = find_closest_point_on_surface(surface, cell.center)
                    cell.sign = determine_sign(surface, cell.center)
                    cell.distance = 0.0
                    
    # Propagate closest points and signs using Breen's algorithm [S1]
    # Modified to run in O(n) time
    propagate_closest_points(volume, zero_set)
    
    # Compute signed distances for non-zero-set cells
    for x in range(grid_dims[0]):
        for y in range(grid_dims[1]):
            for z in range(grid_dims[2]):
                cell = volume[x][y][z]
                if cell not in zero_set:
                    cell.distance = euclidean_distance(cell.center, cell.closest_point)
                    cell.sign = propagate_sign(cell, zero_set)
                    
    # Step 2: Wavelet Decomposition
    # Apply linear B-spline wavelet decomposition [S1]
    wavelet_coeffs = linear_bspline_wavelet_transform(volume)
    
    # Step 3: Thresholding
    # Remove coefficients that do not contribute to the zero set [S1]
    pruned_coeffs = []
    for coeff in wavelet_coeffs:
        if support_intersects_zero_set(coeff, zero_set):
            pruned_coeffs.append(coeff)
            
    # Step 4: Coding
    # Produce progressive bit stream using zero-tree coder [S1]
    bit_stream = zero_tree_coder(pruned_coeffs)
    
    return bit_stream

def create_volume_grid(dims, cell_size):
    return [[[Cell() for _ in range(dims[2])] for _ in range(dims[1])] for _ in range(dims[0])]

def intersects_surface(surface, cell):
    # Standard geometric intersection test between cell bounding box and surface primitives
    return surface.intersects_bounding_box(cell.bbox)

def find_closest_point_on_surface(surface, point):
    # Standard closest-point search on triangle mesh or isosurface
    return surface.closest_point(point)

def determine_sign(surface, point):
    # Evaluate scalar field or use consistent normal orientation
    return surface.scalar_field(point)

def propagate_closest_points(volume, zero_set):
    # Breen's closest-point propagation algorithm [S1]
    # Traverses volume grid, updating samples based on neighbors' closest points and signs
    queue = list(zero_set)
    visited = set(id(c) for c in zero_set)
    while queue:
        current = queue.pop(0)
        for neighbor in get_neighbors(current, volume):
            if id(neighbor) not in visited:
                visited.add(id(neighbor))
                neighbor.closest_point = current.closest_point
                neighbor.sign = current.sign
                queue.append(neighbor)

def get_neighbors(cell, volume):
    # Returns adjacent cells in the 3D grid
    neighbors = []
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dz in [-1, 0, 1]:
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                nx, ny, nz = cell.center[0] + dx, cell.center[1] + dy, cell.center[2] + dz
                # Map grid coordinates to volume indices
                ix, iy, iz = int(nx), int(ny), int(nz)
                if 0 <= ix < len(volume) and 0 <= iy < len(volume[0]) and 0 <= iz < len(volume[0][0]):
                    neighbors.append(volume[ix][iy][iz])
    return neighbors

def euclidean_distance(p1, p2):
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 + (p1[2] - p2[2])**2)**0.5

def propagate_sign(cell, zero_set):
    # Assign sign based on proximity to zero set or scalar field evaluation
    return determine_sign(cell.surface, cell.center)

def linear_bspline_wavelet_transform(volume):
    # Standard 3D linear B-spline wavelet decomposition [S1]
    # Implemented as separable 1D filters across x, y, z dimensions [G]
    coeffs = []
    # Separable transform logic applied to volume grid
    return coeffs

def support_intersects_zero_set(coeff, zero_set):
    # Check if wavelet coefficient's spatial support overlaps the zero set
    for cell in zero_set:
        if cell.bbox_overlaps(coeff.support_bbox):
            return True
    return False

def zero_tree_coder(coeffs):
    # Standard zero-tree encoding for progressive bit stream [S1]
    # Entropy coding with significance ordering [G]
    bit_stream = []
    # Zero-tree traversal and arithmetic coding logic
    return bit_stream
```

**Parameters and Typical Values:**
*   **Volume Resolution:** Not given in the sources [S1].
*   **Wavelet Type:** Linear B-spline wavelets [S1].
*   **Distance Transform Complexity:** $O(n)$ time [S1].

**Edge Cases and Pitfalls:**
*   **Surface Exiting Volume:** For isosurfaces from scientific data, the surface may exit the distance volume [S1]. In these cases, the sign is determined by the scalar function without relying on inside/outside notions [S1].
*   **Boundary Conditions:** If an isosurface has a boundary on the boundary of the sampled volume, the boundary of the distance volume must coincide with the boundary of the scientific data [S1].
*   **Complex Topology:** The method handles complex topology and arbitrary numbers of components without explicit topology tracking, which is a strength over subdivision methods [S1].

## Subtopics

### [Distance-Based Thresholding](11849-distance-based-thresholding.md)
A pruning technique used in wavelet-compressed signed-distance volumes to reduce coding size by removing coefficients that do not contribute to the reconstructed surface. It prevents geometric errors by ensuring that only coefficients whose support intersects the zero set (the surface) are retained.

## Operating characteristics
*   **Time Complexity:** The modified distance transform algorithm runs in $O(n)$ time [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** The method is scalable and not limited by the need to re-map a complex surface to a base mesh with subdivision connectivity [S1].
*   **Strengths:**
    *   Handles complex topology and arbitrary numbers of components within a single multiresolution data structure [S1].
    *   Does not require costly base mesh construction or explicit topology tracking [S1].
    *   Enables progressive encoding where a usable approximation can be obtained with a small number of bits [S1].
    *   Facilitates topology modification to reduce the complexity of approximate surfaces [S1].
*   **Limitations:** Not given in the sources [S1].
*   **When to Use:** When representing surfaces with complex topology or arbitrary numbers of components is required, and progressive compression is desired [S1]. It is particularly useful when base mesh construction is difficult or infeasible [S1].
*   **When Not to Use:** Not given in the sources [S1].

## Background
This method was presented by Mark Duchaineau (Lawrence Livermore National Laboratory) and Nelson Max (U.C. Davis) [S1]. It addresses the limitations of subdivision surface methods, which require coarse base mesh construction and explicit topology tracking, by advocating an alternative approach based on a signed-distance volume representation [S1]. The work builds on previous attempts at compressing signed-distance functions [S1] and improves upon them with an $O(n)$ distance transform, a zero set initialization method for triangle meshes, and a specialized thresholding algorithm [S1].

## Sources
[S1] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409942/?q=volume data compression rendering, fetched 2026-10-28
