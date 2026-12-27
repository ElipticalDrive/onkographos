# Digital Topology-Based Marching Cubes Configuration Tables

Also called: Explicit Digital Connectivity Marching Cubes, Topology-Consistent Surface Extraction

## Overview
This method generates configuration tables for isosurface extraction that explicitly incorporate digital connectivity (6-, 18-, or 26-adjacency) for both background (0-voxels) and foreground (1-voxels) to ensure topological consistency [S1, unofficial]. It solves the ambiguity and hole-filling issues inherent in standard Marching Cubes by defining connectivity classes explicitly, guaranteeing that the extracted surface is homeomorphic to the digital object's boundary rather than an approximation of a continuous iso-surface [S1, unofficial]. Unlike standard Marching Cubes, which relies on arbitrary diagonal connections or interpolation to resolve ambiguous cases, this approach constructs four distinct configuration tables based on explicit digital topology definitions [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A binary image $I$ defined on a support $E \subset \mathbb{Z}^3$, where $I(v) \in \{0, 1\}$ for all $v \in E$ [S1, unofficial]. The value 0 represents the background (exterior) and 1 represents the foreground (interior) [S1, unofficial].
*   **Parameters:** Two connectivity types, $\zeta_{bg}$ for background voxels and $\zeta_{fg}$ for foreground voxels, where $\zeta \in \{6, 18, 26\}$ [S1, unofficial].
*   **Output:** A surface mesh representing the digital boundary of the binary image, constructed using configuration tables derived from the specified connectivity constraints [S1, unofficial].

**Data Structures**
1.  **Voxel Adjacency:** Defined by coordinate differences between voxels $u, v \in \mathbb{Z}^3$:
    *   **6-adjacency (Face):** $u$ and $v$ differ in exactly 1 coordinate [S1, unofficial].
    *   **18-adjacency (Face or Edge):** $u$ and $v$ differ in 1 or 2 coordinates [S1, unofficial].
    *   **26-adjacency (Face, Edge, or Vertex):** $u$ and $v$ differ in 1, 2, or 3 coordinates [S1, unofficial].
2.  **8-Cube ($C_8$):** An ordered 8-tuple of voxels $(v_0, \dots, v_7)$ in $E$ [S1, unofficial]. If $v_0 = (i, j, k)$, the ordering is determined by coordinate increments:
    *   $v_1 = (i+1, j, k)$
    *   $v_2 = (i, j+1, k)$
    *   $v_3 = (i+1, j+1, k)$
    *   $v_4 = (i, j, k+1)$
    *   $v_5 = (i+1, j, k+1)$
    *   $v_6 = (i, j+1, k+1)$
    *   $v_7 = (i+1, j+1, k+1)$ [S1, unofficial].
3.  **Lattice Representation:** The discrete space $\mathbb{Z}^3$ is embedded into continuous space $\mathbb{R}^3$:
    *   Each voxel $v$ maps to a lattice point (0-cell) $v^\bullet \in \mathbb{R}^3$ with identical coordinates [S1, unofficial].
    *   Each 6-adjacent pair $\{u, v\}$ maps to an open segment (1-cell) $[u, v]^\bullet$ connecting $u^\bullet$ and $v^\bullet$ [S1, unofficial].
    *   Higher-dimensional cells (2-faces, 3-volumes) are constructed minimally to form a lattice representation of the space [S1, unofficial].

**Algorithm Steps**
1.  **Define Connectivity Constraints:** Select $\zeta_{bg}$ and $\zeta_{fg}$ from $\{6, 18, 26\}$ [S1, unofficial]. These define the adjacency relations for background and foreground voxels, respectively [S1, unofficial].
2.  **Construct Configuration Tables:** Generate four distinct configuration tables, each corresponding to a specific pair of connectivity choices $(\zeta_{bg}, \zeta_{fg})$ [S1, unofficial]. The tables are functions of the binary configuration of the 8 voxels in an 8-cube and the selected connectivity types [S1, unofficial]. For each of the $2^8 = 256$ possible binary configurations within an 8-cube, the table determines the surface geometry based on the explicit connectivity constraints [S1, unofficial].
3.  **Surface Extraction:** For each 8-cube in the voxel grid:
    *   Identify the binary state of the 8 voxels [S1, unofficial].
    *   Look up the corresponding entry in the selected configuration table (determined by $\zeta_{bg}$ and $\zeta_{fg}$) [S1, unofficial].
    *   Generate the surface geometry (edges and vertices) that respects the digital connectivity defined by the table [S1, unofficial].
    *   Ensure the resulting surface represents the digital surface of the binary image, avoiding holes or topological errors [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def check_adjacency(u, v, zeta):
    """Check if two voxel coordinates satisfy the given connectivity type."""
    diffs = sum(1 for a, b in zip(u, v) if a != b)
    if zeta == 6: return diffs == 1
    if zeta == 18: return diffs <= 2
    if zeta == 26: return diffs <= 3
    return False

def get_coord(idx):
    """Return (x, y, z) coordinates for a voxel index in an 8-cube."""
    return ((idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1)

def determine_connectivity_class(voxels, value, zeta):
    """Group voxels with the given value into connected components using zeta-adjacency."""
    components = []
    visited = [False] * 8
    for i in range(8):
        if voxels[i] == value and not visited[i]:
            comp = set()
            stack = [i]
            while stack:
                curr = stack.pop()
                if visited[curr]: continue
                visited[curr] = True
                comp.add(curr)
                for j in range(8):
                    if not visited[j] and voxels[j] == value:
                        if check_adjacency(get_coord(i), get_coord(j), zeta):
                            stack.append(j)
            components.append(frozenset(comp))
    return tuple(sorted(components, key=lambda c: min(c)))

def resolve_surface_patch(voxels, bg_class, fg_class, zeta_bg, zeta_fg):
    """Return edges forming the surface patch based on explicit connectivity constraints."""
    edges = []
    for i in range(8):
        for j in range(i + 1, 8):
            if voxels[i] != voxels[j]:
                u = get_coord(i)
                v = get_coord(j)
                if check_adjacency(u, v, zeta_bg) or check_adjacency(u, v, zeta_fg):
                    edges.append((u, v))
    return edges

def generate_tables(zeta_bg, zeta_fg):
    """Generate the configuration table for a specific connectivity pair."""
    tables = {}
    for config in range(256):
        voxels = [(config >> i) & 1 for i in range(8)]
        bg_class = determine_connectivity_class(voxels, 0, zeta_bg)
        fg_class = determine_connectivity_class(voxels, 1, zeta_fg)
        tables[config] = resolve_surface_patch(voxels, bg_class, fg_class, zeta_bg, zeta_fg)
    return tables

def extract_surface(image, zeta_bg, zeta_fg):
    """Extract the digital surface from a binary image using the generated tables."""
    tables = generate_tables(zeta_bg, zeta_fg)
    surface = []
    for i in range(image.width - 1):
        for j in range(image.height - 1):
            for k in range(image.depth - 1):
                c8 = [image[i+dx, j+dy, k+dz] for dx in (0,1) for dy in (0,1) for dz in (0,1)]
                config = sum(v << idx for idx, v in enumerate(c8))
                surface.extend(tables[config])
    return surface
```

**Edge Cases and Pitfalls**
*   **Ambiguity Resolution:** Standard Marching Cubes suffers from ambiguous configurations where diagonal connections are chosen arbitrarily or via interpolation, potentially creating holes or incorrect topology [S1, unofficial]. This method handles this by defining connectivity classes explicitly [S1, unofficial].
*   **Hole Filling:** The method resolves the classic "hole" problem in Marching Cubes surfaces by ensuring topological consistency through digital connectivity [S1, unofficial].
*   **Connectivity Choice:** The choice of $\zeta_{bg}$ and $\zeta_{fg}$ affects the resulting surface [S1, unofficial]. For example, 6-adjacency for background and 18- or 26-adjacency for foreground is a common configuration [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Guarantees topological consistency (homeomorphism to the digital boundary); avoids holes and topological errors; explicit control over connectivity [S1, unofficial].
*   **Limitations:** The resulting surface represents the digital boundary, not necessarily a smooth approximation of a continuous iso-surface; requires binary images; choice of connectivity parameters affects the result [S1, unofficial].
*   **When to Use:** Applications requiring topologically correct surfaces from binary data, such as geometric modeling or segmentation, where the digital nature of the input is preserved [S1, unofficial].
*   **When Not to Use:** Applications requiring smooth, continuous iso-surface approximations from scalar fields, or where the specific digital connectivity constraints do not match the data characteristics [S1, unofficial].

## Background
This method was introduced by Du et al. as a modification to the Marching Cubes algorithm [S1, unofficial]. It is based on the principles of digital topology, specifically the work of Kong and Roscoe, and builds upon earlier attempts to resolve Marching Cubes ambiguities using implicit criteria (e.g., Nielsen and Hamman's choice of 6-connectivity for background and 18/26 for foreground) [S1, unofficial]. The method explicitly incorporates digital connectivity into the configuration table calculation, ensuring that the extracted surface is homeomorphic to the digital object's boundary [S1, unofficial]. It is used in applications of 3D image reconstruction, particularly where topological correctness is critical, such as in geometric modeling and segmentation [S1, unofficial].

## Sources
[S1] Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable, https://theses.hal.science/tel-00004892v1, fetched 2026-10-26 (unofficial)
