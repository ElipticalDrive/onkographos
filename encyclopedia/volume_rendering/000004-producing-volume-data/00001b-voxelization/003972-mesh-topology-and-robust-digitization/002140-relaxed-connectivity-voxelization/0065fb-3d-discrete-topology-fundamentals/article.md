# 3D Discrete Topology Fundamentals

Also called: Discrete Adjacency Definitions, Voxel Connectivity Types

## Overview
3D Discrete Topology provides the theoretical framework for defining topological properties, such as surface separation and connectivity, within a 3D discrete voxel grid [S1, book]. It solves the problem of "discrete disagreement," where standard continuous topology concepts fail in discrete space (e.g., 8-connected black curves can be penetrated by 8-connected white pixels without intersection) [S1, book]. It sets itself apart from general graph theory by specifically addressing the geometric adjacency constraints of cubic voxels in 3D Euclidean space to ensure robust surface representation for volume rendering and ray tracing [S1, book].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D discrete space $\Sigma$, defined as a set of integral grid points in 3D Euclidean space with Cartesian coordinates $(x, y, z)$ [S1, book]. A subset of voxels $S \subset \Sigma$ (typically "black" or opaque) and the background voxels $W = \Sigma \setminus S$ ("white" or transparent) [S1, book].
*   **Output:** Classification of connectivity (N-connected components), separation status (N-separating), and minimality of surfaces (N-minimal covers) [S1, book].

**Data Structures:**
*   **Voxel Grid:** A 3D array where each cell corresponds to a unit cubic volume centered at an integral grid point [S1, book].
*   **Voxel Values:** Mapped to a binary set $\{0, 1\}$ where $1$ represents "black" (opaque) and $0$ represents "white" (transparent) [S1, book]. Non-binary mappings to $[0, 1]$ are supported for partial coverage or variable densities, enabling 3D antialiasing [S1, book].

**Adjacency Definitions:**
Two voxels are defined as N-adjacent based on their geometric intersection [S1, book]:
1.  **6-adjacent:** Voxels share a face [S1, book]. Each voxel has 6 face-sharing neighbors [S1, book].
2.  **18-adjacent:** Voxels share an edge or a face [S1, book]. Each voxel has 12 edge-sharing and 6 face-sharing neighbors [S1, book].
3.  **26-adjacent:** Voxels share a vertex, an edge, or a face [S1, book]. Each voxel has 8 vertex-sharing, 12 edge-sharing, and 6 face-sharing neighbors [S1, book].

**Connectivity and Paths:**
*   An **N-path** is a sequence of voxels with the same value where all consecutive pairs are N-adjacent [S1, book].
*   A set $W$ is **N-connected** if there exists an N-path between every pair of voxels in $W$ [S1, book].
*   An **N-connected component** is a maximal N-connected set [S1, book].

**Separation and Minimality:**
*   **N-Separating:** A subset $S$ is N-separating in $\Sigma$ if $\Sigma - S$ is not N-connected (i.e., $\Sigma - S$ consists of at least two white N-connected components) [S1, book].
*   **N-Simple Voxel:** For an N-separating surface $W$, a voxel $p \in W$ is N-simple if $W - p$ is still N-separating [S1, book].
*   **N-Minimal Surface:** An N-separating surface is N-minimal if it contains no N-simple voxels [S1, book].
*   **Cover:** A set of voxels such that every point of the continuous surface lies in a voxel of the cover [S1, book]. A **minimal cover** has no subset that is also a cover [S1, book]. Note that a cover is not necessarily separating, and a minimal cover is not necessarily N-minimal for any N [S1, book].

**Avoiding Discrete Disagreement:**
To prevent the penetration of a closed surface by the background without intersection (discrete disagreement), "opposite" connectivity types must be used for the object and the background [S1, book]. In 3D space, 6 is "opposite" to 26 or to 18 [S1, book].

**Pseudocode:**
The following logic determines if a voxel is N-simple within an N-separating surface [S1, book].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_n_neighbors(voxel, n_adjacency_type, voxel_space_shape):
    x, y, z = voxel
    neighbors = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                nx, ny, nz = x + dx, y + dy, z + dz
                if not (0 <= nx < voxel_space_shape[0] and 0 <= ny < voxel_space_shape[1] and 0 <= nz < voxel_space_shape[2]):
                    continue
                if n_adjacency_type == 6:
                    if abs(dx) + abs(dy) + abs(dz) == 1:
                        neighbors.append((nx, ny, nz))
                elif n_adjacency_type == 18:
                    if max(abs(dx), abs(dy), abs(dz)) <= 1 and not (abs(dx) == 1 and abs(dy) == 1 and abs(dz) == 1):
                        neighbors.append((nx, ny, nz))
                elif n_adjacency_type == 26:
                    neighbors.append((nx, ny, nz))
    return neighbors

def find_n_connected_components(voxel_set, n_adjacency_type, voxel_space_shape):
    visited = set()
    components = []
    for voxel in voxel_set:
        if voxel not in visited:
            component = set()
            queue = [voxel]
            visited.add(voxel)
            while queue:
                current = queue.pop(0)
                component.add(current)
                for neighbor in get_n_neighbors(current, n_adjacency_type, voxel_space_shape):
                    if neighbor in voxel_set and neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            components.append(component)
    return components

def is_n_separating(surface_voxels, n_adjacency_type, voxel_space_shape):
    all_voxels = set()
    for x in range(voxel_space_shape[0]):
        for y in range(voxel_space_shape[1]):
            for z in range(voxel_space_shape[2]):
                all_voxels.add((x, y, z))
    background = all_voxels - surface_voxels
    if not background:
        return False
    components = find_n_connected_components(background, n_adjacency_type, voxel_space_shape)
    return len(components) >= 2

def is_n_simple(surface_voxels, n_adjacency_type, voxel_space_shape):
    if not is_n_separating(surface_voxels, n_adjacency_type, voxel_space_shape):
        return False
    all_voxels = set()
    for x in range(voxel_space_shape[0]):
        for y in range(voxel_space_shape[1]):
            for z in range(voxel_space_shape[2]):
                all_voxels.add((x, y, z))
    for p in surface_voxels:
        temp_surface = surface_voxels - {p}
        temp_background = all_voxels - temp_surface
        components = find_n_connected_components(temp_background, n_adjacency_type, voxel_space_shape)
        if len(components) >= 2:
            return True
    return False
```

## Subtopics

### [3D Discrete Topology](19654-3d-discrete-topology.md)
3D Discrete Topology is the theoretical framework for defining topological properties, such as surface separation and connectivity, within a 3D discrete voxel grid. It solves the problem of "discrete disagreement," where standard continuous topology concepts fail in discrete space (e.g., 8-connected black curves can be penetrated by 8-connected white pixels without intersection). It sets itself apart from general graph theory by specifically addressing the geometric adjacency constraints of cubic voxels in 3D Euclidean space to ensure robust surface representation for volume rendering and ray tracing.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, book]
*   **Memory Complexity:** Not given in the sources. [S1, book]
*   **Strengths:** The cover property is essential in applications that employ space subdivision for fast ray tracing [S1, book].
*   **Limitations:** Not given in the sources. [S1, book]
*   **When to use:** Not given in the sources. [S1, book]
*   **When not to use:** Not given in the sources. [S1, book]

## Background
The concept of 3D discrete topology was formalized to address the limitations of 2D discrete topology in three dimensions [S1, book]. The specific definitions of N-adjacency (6, 18, 26) and the concept of "opposite" connectivity to avoid discrete disagreement are detailed in foundational works on volume visualization [S1, book]. The text cites [94] and [43] for further details on covers and minimality, indicating a lineage of research in computational geometry and computer graphics [S1, book].

## Sources
[S1] Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
