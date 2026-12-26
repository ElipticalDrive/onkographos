# Manual Shell Extraction

Also called: Connected Component Separation, Disjoint Mesh Isolation, Shell Extraction via Manual Traversal, findShell, Shell Extraction via Connectivity Filter, vtkPolyDataConnectivityFilter

## Overview
Manual Shell Extraction separates a polygonal isosurface mesh into its disjoint connected components (shells) to handle visual occlusion in dense volumetric datasets [S1, unofficial]. Unlike global volume rendering, this method operates on the extracted polygonal mesh to enable individual interaction, measurement, and occlusion management of specific regions [S1, unofficial]. It distinguishes itself from automated connectivity filters by allowing explicit user selection of a specific shell index after extraction [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: An isosurface mesh (`isosurfacePolydata`) containing triangles, typically generated via Marching Tetrahedra [S1, unofficial].
- Output: A subset of triangles forming a single selected shell, or the complete mesh if no selection is made [S1, unofficial].

**Data Structures:**
- `triangleIndex`: An array mapping `vtkIdType` (triangle ID) to `int` (visited flag: 0=unvisited, 1=visited) [S1, unofficial].
- `foundMeshes`: A vector of sets, `std::vector<std::set<vtkIdType>*>`, storing the IDs of triangles belonging to each discovered shell [S1, unofficial].
- `queue`: A FIFO structure used for breadth-first traversal of connected triangles [S1, unofficial].

**Algorithm Steps:**
1. Initialize `allVisited = false`, `numShells = 0`, and `foundMeshes` as an empty vector of triangle ID sets [S1, unofficial].
2. Initialize `triangleIndex` to mark all triangles in `isosurfacePolydata` as unvisited (0) [S1, unofficial].
3. Iterate through all triangle IDs in the input mesh. For each triangle ID `i`:
    a. If `triangleIndex[i]` is 0 (unvisited), call the `findShell` subroutine starting with triangle `i` [S1, unofficial].
    b. Increment `numShells` [S1, unofficial].
4. If `numShells > 1`, prompt the user for a `selectedShell` index [S1, unofficial].
5. If `selectedShell == 0`, render the complete `isosurfacePolydata` [S1, unofficial].
6. Otherwise, decrement `selectedShell` by 1, retrieve the set of triangle IDs from `foundMeshes[selectedShell]`, and construct a new `vtkPolyData` containing only those triangles [S1, unofficial].

**Subroutine: `findShell(startTriangleId)`**
1. Initialize `queue` with `startTriangleId` [S1, unofficial].
2. Initialize `shellTriangles` as an empty set [S1, unofficial].
3. While `queue` is not empty:
    a. Dequeue `currentTriangleId` [S1, unofficial].
    b. Mark `triangleIndex[currentTriangleId] = 1` [S1, unofficial].
    c. Add `currentTriangleId` to `shellTriangles` [S1, unofficial].
    d. Get the three point IDs (`p0, p1, p2`) of `currentTriangleId` from the mesh geometry [S1, unofficial].
    e. For each point ID `p` in `{p0, p1, p2}`:
        i. Find all neighbor triangles that share point `p` [S1, unofficial].
        ii. For each neighbor `neighborId`:
            - If `triangleIndex[neighborId]` is 0 (unvisited):
                - Mark `triangleIndex[neighborId] = 1` [S1, unofficial].
                - Enqueue `neighborId` [S1, unofficial].
4. Add `shellTriangles` to `foundMeshes` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def manual_shell_extraction(isosurface_polydata, user_selection_index):
    """
    Extracts a specific shell from an isosurface mesh.
    
    Args:
        isosurface_polydata: The input mesh containing triangles.
        user_selection_index: The index of the shell to extract (0 for all).
        
    Returns:
        A new polydata object containing the selected shell's triangles.
    """
    # Data structures
    num_triangles = len(isosurface_polydata.cells)
    triangle_index = [0] * num_triangles  # 0: unvisited, 1: visited
    found_meshes = []  # List of sets of triangle IDs
    num_shells = 0

    # Helper to find neighbors sharing a point
    # [G] Assumes isosurface_polydata has a precomputed adjacency: point_to_cells[point_id] -> list of tri_ids
    def get_neighbor_triangles(point_id, current_triangle_id):
        neighbors = []
        for tri_id in isosurface_polydata.point_to_cells[point_id]:
            if tri_id != current_triangle_id:
                neighbors.append(tri_id)
        return neighbors

    # Main loop to find all shells
    for i in range(num_triangles):
        if triangle_index[i] == 0:
            queue = [i]
            shell_triangles = set()
            
            while queue:
                current_tri_id = queue.pop(0)
                triangle_index[current_tri_id] = 1
                shell_triangles.add(current_tri_id)
                
                point_ids = isosurface_polydata.cells[current_tri_id].points
                for p_id in point_ids:
                    neighbor_tris = get_neighbor_triangles(p_id, current_tri_id)
                    for neighbor_id in neighbor_tris:
                        if triangle_index[neighbor_id] == 0:
                            triangle_index[neighbor_id] = 1
                            queue.append(neighbor_id)
            
            found_meshes.append(shell_triangles)
            num_shells += 1

    # User selection
    if num_shells > 1:
        # [G] Interactive prompt would occur here in a real application
        pass

    if user_selection_index == 0:
        return isosurface_polydata

    # Extract selected shell
    selected_shell_index = user_selection_index - 1
    if selected_shell_index < 0 or selected_shell_index >= len(found_meshes):
        raise ValueError("Invalid shell index")
        
    shell_tri_ids = found_meshes[selected_shell_index]
    
    # Construct new polydata
    new_points = []
    new_cells = []
    point_map = {}

    for tri_id in shell_tri_ids:
        v0, v1, v2 = isosurface_polydata.cells[tri_id].points
        coords = isosurface_polydata.cells[tri_id].coordinates
        
        new_v0 = point_map.setdefault(v0, len(new_points))
        if new_v0 == len(new_points): new_points.append(coords[v0])
        new_v1 = point_map.setdefault(v1, len(new_points))
        if new_v1 == len(new_points): new_points.append(coords[v1])
        new_v2 = point_map.setdefault(v2, len(new_points))
        if new_v2 == len(new_points): new_points.append(coords[v2])
        
        new_cells.append([new_v0, new_v1, new_v2])

    return {"points": new_points, "cells": new_cells}
```

**Parameters:**
- `user_selection_index`: Integer. 0 renders all shells. Positive integers select specific shells by index [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Infinite Loop:** If `findShell` fails to update `triangleIndex` for visited triangles, the traversal loop becomes infinite [S1, unofficial].

## Subtopics

### [Structure Isolation via Connectivity Filtering](22583-structure-isolation-via-connectivity-filtering.md)
Structure Isolation via Connectivity Filtering is a preprocessing technique that separates disconnected components of an isosurface mesh into distinct shells. It solves the problem of visual occlusion in dense volumetric datasets, where surrounding structures obscure the bounding box or details of a specific region of interest. Unlike global volume rendering, this method operates on the extracted polygonal mesh to enable individual interaction, measurement, and occlusion management of disjoint surfaces.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G] Standard BFS on a mesh with $N$ triangles and average degree $D$ runs in $O(N \cdot D)$.
- **Memory Complexity:** $O(N)$ for storing `triangleIndex` and `foundMeshes` [S1, unofficial].
- **Performance:** Performance depends on the mesh size and the number of shells [S1, unofficial]. Manual traversal avoids the overhead of VTK's connectivity filter but requires custom graph traversal code [S1, unofficial].
- **Strengths:** Allows explicit user selection of specific shells [S1, unofficial].
- **Limitations:** Requires pre-computed point-to-cell connectivity for efficient neighbor lookup [G].
- **When to Use:** When users need to interact with specific disjoint parts of an isosurface [S1, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
Manual Shell Extraction is a technique used in volume rendering to manage complex isosurfaces [S1, unofficial]. It is often implemented using VTK's `vtkPolyDataConnectivityFilter` with `SetExtractionModeToAllRegions()` and `ColorRegionsOn()` as an alternative to manual traversal [S1, unofficial]. The method is particularly useful in medical imaging and scientific visualization where dense datasets contain multiple distinct structures [S1, unofficial].

## Sources
[S1] andresbejarano/MarchingTetrahedra, https://github.com/andresbejarano/MarchingTetrahedra, fetched 2026-10-27 (unofficial)
