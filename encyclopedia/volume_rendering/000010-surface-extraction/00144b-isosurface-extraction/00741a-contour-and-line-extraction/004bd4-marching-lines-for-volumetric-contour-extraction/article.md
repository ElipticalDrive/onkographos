# Marching Lines for Volumetric Contour Extraction

Also called: Burns et al. Contour Extraction, Burns et al. method, seed-and-traverse for contours, voxel-based contour tracing

## Overview
A method to extract sparse linear features (contours) directly from volumetric data by tracing intersection curves between an isosurface and a 'contour surface' defined by the view direction, avoiding full volume traversal [S1]. Unlike [Surface Tessellation from Iso-Contours](3696-surface-tessellation-from-iso-contours.md) which generates mesh geometry, or [Marching Lines](13118-marching-lines.md) which is a general 2D/3D line tracing algorithm, this method specifically targets volumetric data using a randomized seed-and-traverse framework to achieve interactive frame rates [S1, S2]. It differs from [Flexible Isosurface](23822-flexible-isosurface.md) by focusing on 1D line primitives rather than 2D surfaces, and from [Intelligent Scissors for 3D Volume Surface Contour Detection](24265-intelligent-scissors-for-3d-volume-surface-contour-detection.md) by being fully automatic and view-dependent rather than interactive and user-guided [S1, S2].

## How it works
The method extracts contours by finding the intersection of two implicit surfaces: the isosurface $F$ and the contour surface $C$ [S1]. The isosurface is defined by the scalar field $\phi$ and a threshold $\tau$, while the contour surface is defined by the view direction $\mathbf{v}$ and the gradient of $\phi$ [S1].

**Inputs and Outputs:**
*   **Input:** A 3D matrix of real-numbered data values $\phi(i, j, k)$ positioned at the nodes of a regularly spaced lattice [S1]. A threshold value $\tau$ within the range of data values [S1]. A view vector $\mathbf{v}$ (unit vector from a point on the surface to the camera) [S1].
*   **Output:** A set of line segments representing the intersection curves, stored in main memory [S1].

**Data Structures:**
*   **Voxel Grid:** The input volume is treated as a grid of voxels, where data values are positioned at the nodes of a regularly spaced lattice [S1].
*   **Seed List:** A list of seed cells (voxels) that contain valid starting points for contour loops [S1]. For temporal coherence, seeds from the previous frame are retained [S2].

**Formulas:**
1.  **Isosurface Field:**
    $$f(i, j, k) = \phi(i, j, k) - \tau = 0$$
    This implicitly defines the 2D isosurface $F$ [S1].
2.  **Contour Field:**
    $$c(i, j, k) = -\nabla\phi(i, j, k) \cdot \mathbf{v}(i, j, k) = 0$$
    This defines the 2D contour surface $C$, representing locations where the surface normal is perpendicular to the view direction (silhouettes) or suggestive contours [S1, S2].
    *   $\nabla\phi$ is the surface normal vector $\mathbf{n}$ [S1].
    *   $\mathbf{v}$ is the view vector [S1].

**Algorithm Steps:**
1.  **Identify Seed Cells:** Find voxels containing at least one valid seed point for a contour loop [S1]. This is done using a randomized search strategy [S1].
2.  **Select Initial Seed:** Select an initial seed cell that contains both an isosurface intersection and a contour intersection [S2].
3.  **Trace Contour (Marching Lines):**
    *   From the current cell, determine the intersection points of the contour curve with the cell faces [S1].
    *   Move to the adjacent cell sharing the face containing one of the intersection points [S1].
    *   Repeat the tracing process in the new cell [S1].
    *   If a voxel contains more than one line segment, traverse them in an arbitrary but consistent manner to ensure complete loops are formed [S1].
4.  **Terminate Loop:** Continue tracing until the algorithm returns to the initial seed cell, closing the loop [S1].
5.  **Iterate:** Repeat steps 1-4 for all identified seed cells until all contours are extracted [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random
from typing import List, Tuple, Set, Optional, Dict

def extract_volumetric_contours(phi: List[List[List[float]]], tau: float, view_vector: Tuple[float, float, float], 
                                seeds_from_prev_frame: Optional[List[Tuple[int, int, int]]] = None) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    """
    Extracts contours from volumetric data using the Marching Lines method.
    
    Args:
        phi: 3D list of scalar values.
        tau: Threshold value for isosurface extraction.
        view_vector: 3D tuple representing view direction.
        seeds_from_prev_frame: List of seed cells from previous frame (optional).
        
    Returns:
        List of line segments (pairs of 3D points).
    """
    contours = []
    visited_cells: Set[Tuple[int, int, int]] = set()
    dims = (len(phi), len(phi[0]), len(phi[0][0]))
    
    # 1. Identify Seed Cells
    current_seeds = list(seeds_from_prev_frame) if seeds_from_prev_frame else []
    current_seeds.extend(random_seed_search(phi, tau, view_vector, visited_cells, dims))
    
    for seed_cell in current_seeds:
        if seed_cell in visited_cells:
            continue
            
        # 2. Select Initial Seed
        if not is_valid_seed(seed_cell, phi, tau, view_vector):
            continue
            
        visited_cells.add(seed_cell)
        
        # 3. Trace Contour
        loop_segments = []
        current_cell = seed_cell
        entry_point = get_entry_point(current_cell, phi, tau, view_vector)
        
        while True:
            # Trace through current cell
            segments_in_cell, exit_face_normal, exit_point = trace_cell(current_cell, phi, tau, view_vector, entry_point)
            loop_segments.extend(segments_in_cell)
            
            if exit_face_normal is None:
                break # End of line (should not happen for closed loops)
                
            # Find next cell
            next_cell = get_adjacent_cell(current_cell, exit_face_normal, dims)
            if next_cell is None or next_cell in visited_cells:
                break
                
            visited_cells.add(next_cell)
            current_cell = next_cell
            entry_point = exit_point
            
        contours.extend(loop_segments)
        
    return contours

def is_valid_seed(cell: Tuple[int, int, int], phi: List[List[List[float]]], tau: float, view_vector: Tuple[float, float, float]) -> bool:
    """Check if a cell contains both isosurface and contour intersections [G]."""
    x, y, z = cell
    f_vals = []
    c_vals = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                idx = i * 4 + j * 2 + k
                f_vals.append(phi[x + i][y + j][z + k] - tau)
                grad = compute_gradient(phi, x + i, y + j, z + k)
                c_vals.append(-(grad[0]*view_vector[0] + grad[1]*view_vector[1] + grad[2]*view_vector[2]))
    return any(f_vals[i] * f_vals[i+1] < 0 for i in range(len(f_vals)-1)) and any(c_vals[i] * c_vals[i+1] < 0 for i in range(len(c_vals)-1))

def trace_cell(cell: Tuple[int, int, int], phi: List[List[List[float]]], tau: float, view_vector: Tuple[float, float, float], 
               entry_point: Tuple[float, float, float]) -> Tuple[List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]], Optional[Tuple[float, float, float]], Tuple[float, float, float]]:
    """Trace the contour line through a single voxel [G]."""
    x, y, z = cell
    f_vals = []
    c_vals = []
    corners = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                idx = i * 4 + j * 2 + k
                corners.append((float(x + i), float(y + j), float(z + k)))
                f_vals.append(phi[x + i][y + j][z + k] - tau)
                grad = compute_gradient(phi, x + i, y + j, z + k)
                c_vals.append(-(grad[0]*view_vector[0] + grad[1]*view_vector[1] + grad[2]*view_vector[2]))
                
    # Find intersection points on the 12 edges
    edge_intersections = []
    edge_indices = [
        (0, 1), (4, 5), (1, 3), (5, 7), (0, 2), (4, 6), (2, 3), (6, 7),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    
    for idx1, idx2 in edge_indices:
        f1, f2 = f_vals[idx1], f_vals[idx2]
        c1, c2 = c_vals[idx1], c_vals[idx2]
        # Check for zero crossing in both fields
        if (f1 * f2 < 0) and (c1 * c2 < 0):
            t_f = f1 / (f1 - f2)
            t_c = c1 / (c1 - c2)
            t = (t_f + t_c) / 2.0
            pt = (corners[idx1][0] + t * (corners[idx2][0] - corners[idx1][0]),
                  corners[idx1][1] + t * (corners[idx2][1] - corners[idx1][1]),
                  corners[idx1][2] + t * (corners[idx2][2] - corners[idx1][2]))
            edge_intersections.append(pt)
            
    # Connect points to form segments within the cell
    segments = []
    if len(edge_intersections) >= 2:
        segments.append((edge_intersections[0], edge_intersections[1]))
        
    # Determine exit face based on the last segment's exit point
    exit_point = edge_intersections[-1] if edge_intersections else entry_point
    exit_face_normal = (0.0, 0.0, 0.0)
    if math.isclose(exit_point[0], x + 1): exit_face_normal = (1.0, 0.0, 0.0)
    elif math.isclose(exit_point[0], x): exit_face_normal = (-1.0, 0.0, 0.0)
    elif math.isclose(exit_point[1], y + 1): exit_face_normal = (0.0, 1.0, 0.0)
    elif math.isclose(exit_point[1], y): exit_face_normal = (0.0, -1.0, 0.0)
    elif math.isclose(exit_point[2], z + 1): exit_face_normal = (0.0, 0.0, 1.0)
    elif math.isclose(exit_point[2], z): exit_face_normal = (0.0, 0.0, -1.0)
        
    return segments, exit_face_normal if any(exit_face_normal) else None, exit_point

def get_adjacent_cell(current_cell: Tuple[int, int, int], face_normal: Tuple[float, float, float], dims: Tuple[int, int, int]) -> Optional[Tuple[int, int, int]]:
    """Determine the adjacent cell to enter based on the exit face normal [G]."""
    x, y, z = current_cell
    next_cell = (x + int(round(face_normal[0])), y + int(round(face_normal[1])), z + int(round(face_normal[2])))
    if not (0 <= next_cell[0] < dims[0] and 0 <= next_cell[1] < dims[1] and 0 <= next_cell[2] < dims[2]):
        return None
    return next_cell

def random_seed_search(phi: List[List[List[float]]], tau: float, view_vector: Tuple[float, float, float], 
                       visited: Set[Tuple[int, int, int]], dims: Tuple[int, int, int]) -> List[Tuple[int, int, int]]:
    """Randomly sample voxels to find new seeds [G]."""
    seeds = []
    for _ in range(min(100, dims[0] * dims[1] * dims[2])):
        cell = (random.randint(0, dims[0]-1), random.randint(0, dims[1]-1), random.randint(0, dims[2]-1))
        if cell not in visited and is_valid_seed(cell, phi, tau, view_vector):
            seeds.append(cell)
    return seeds

def compute_gradient(phi: List[List[List[float]]], x: int, y: int, z: int) -> Tuple[float, float, float]:
    """Compute central difference gradient [G]."""
    gx = (phi[min(x+1, len(phi)-1)][y][z] - phi[max(x-1, 0)][y][z]) / 2.0
    gy = (phi[x][min(y+1, len(phi[0])-1)][z] - phi[x][max(y-1, 0)][z]) / 2.0
    gz = (phi[x][y][min(z+1, len(phi[0][0])-1)] - phi[x][y][max(z-1, 0)]) / 2.0
    return (gx, gy, gz)

def get_entry_point(cell: Tuple[int, int, int], phi: List[List[List[float]]], tau: float, view_vector: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Return a valid entry point on the seed cell boundary [G]."""
    return (float(cell[0]) + 0.5, float(cell[1]) + 0.5, float(cell[2]) + 0.5)
```

**Parameters:**
*   $\tau$: Threshold value within the range of the data values [S1].
*   $\mathbf{v}$: View vector (unit vector from a point on the surface to the camera) [S1].

**Edge Cases and Pitfalls:**
*   **Pathological Datasets:** Datasets like a 3D Peano curve can produce isosurfaces and silhouettes of size $O(n^3)$, breaking output sensitivity [S1]. However, these are not characteristic of typical bandlimited datasets [S1].
*   **Multi-segment Voxels:** Voxels may contain more than one line segment [S1]. Traversal must be arbitrary but consistent to ensure complete loops are formed [S1].
*   **Initial Correctness:** When the user first turns the camera or dials the isosurface threshold, the picture may not be 100% "correct" immediately, but the correct picture is guaranteed to resolve soon thereafter due to temporal coherence and random seeding [S1].

## Subtopics

### Randomized Seed-and-Traverse Framework
A rendering framework that uses randomized seeding and temporal coherence to extract and render line drawings from volume data, ensuring interactive frame rates [S1]. It differs from brute-force traversal by maintaining a list of seeds from the previous frame and adding new random seeds to handle changes in viewpoint or threshold [S1]. On an aneurysm dataset animation, the 'Previous + random' strategy achieved 124 msec/frame compared to 1876 msec/frame for brute force [S1]. The 'Previous' strategy alone achieved 112 msec/frame, and 'Random' alone achieved 60 msec/frame on the same dataset [S1].

## Operating characteristics
*   **Time Complexity:** $O(m)$, where $m$ is the total length of all extracted contour loops [S1]. In typical non-pathological cases for an $n^3$ volume, $m$ is $O(n)$ [S1].
*   **Memory Complexity:** Proportional to the number of extracted line segments and seed cells [G]. Resolution-independent line geometry is generated in main memory [S1].
*   **Measured Performance:** On a $512^2 \times 256$ voxel grid, interactive frame rates are achieved without hidden surface removal [S1]. Specific timings: 124 msec/frame (Previous + random), 112 msec/frame (Previous), 60 msec/frame (Random), 1876 msec/frame (Brute force) on an aneurysm dataset [S1].
*   **Strengths:** Output-sensitive efficiency; interactive frame rates on large datasets; resolution-independent line geometry; supports suggestive contours [S1, S2].
*   **Limitations:** Not 100% correct on the first frame after a major change in viewpoint or threshold; relies on temporal coherence which may fail if the scene changes drastically [S1].
*   **When to Use:** When interactive rendering of sparse linear features (silhouettes, suggestive contours) from large volumetric data is required [S1].

## Background
The method is attributed to Burns et al. [BKR*05] [S1]. It is inspired by a randomized algorithm originally developed for silhouette extraction from meshes by Markosian et al. [1997] [S1]. The method was designed to address the need for efficient extraction of sparse linear features from volumetric data, which is important for applications ranging from medicine to scientific simulation [S1]. It contrasts with previous methods that use numerical integration for analytic implicit functions (Bremer and Hughes [1998]) or download volumes to GPU memory (Nagy and Klein [2004]) [S1].

## Sources
[S1] Line drawings from volume data, https://doi.org/10.1145/1073204.1073222, fetched 2026-10-28
[S2] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
