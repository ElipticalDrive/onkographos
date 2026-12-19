# Hybrid Blocky-Smooth Voxel Meshing

Also called: Binary smooth voxels with sharp features, Dual-pass Voxel Meshing

## Overview
Hybrid Blocky-Smooth Voxel Meshing generates a triangular mesh from binary voxel data by preserving sharp, 90-degree blocky features in specific regions while smoothing others, using separate meshing passes for different material types [S1, unofficial]. It distinguishes itself from single-pass surface extraction methods by decoupling geometry generation into distinct "smooth" and "blocky" passes, thereby avoiding the combinatorial explosion of case tables required to handle mixed sharp/smooth transitions in a unified algorithm [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D grid of points where each point has a binary density value ($d \in \{0, 1\}$) and a material classification ($m \in \{\text{smooth}, \text{blocky}\}$) [S1, unofficial].
*   **Output:** A non-manifold triangular mesh representing the surface, allowing self-intersections but requiring topological continuity (no holes) [S1, unofficial].

**Data Structures:**
The voxel grid is indexed by integer coordinates $(i, j, k)$ [S1, unofficial]. Each point $P_{i,j,k}$ stores:
1.  `density`: Binary integer (0 or 1) [S1, unofficial].
2.  `material`: Enum or boolean flag indicating 'smooth' or 'blocky' type [S1, unofficial].

**Steps:**
The algorithm iterates through the voxel grid and executes two distinct passes to construct the mesh [S1, unofficial].

1.  **Smooth Pass (Marching Cubes):**
    *   For every voxel $V_{i,j,k}$, determine if it should contribute to the smooth mesh [S1, unofficial].
    *   Condition: The voxel cell is processed if at least one of its 8 corner points is classified as `smooth` [S1, unofficial].
    *   Action: Run the standard Marching Cubes algorithm on the local $2 \times 2 \times 2$ neighborhood of densities [S1, unofficial].
    *   Constraint: To maintain surface continuity ("solidity"), the smooth pass must treat any point with `density` = 1 as occupied space, regardless of its material type [S1, unofficial].

2.  **Blocky Pass (Cube Face Placement):**
    *   For every voxel $V_{i,j,k}$, determine if it should contribute to the blocky mesh [S1, unofficial].
    *   Condition: The point is processed if its own `material` is `blocky` [S1, unofficial].
    *   Action: Generate geometry by placing some of the six quads around the point to form cube faces [S1, unofficial].
    *   Constraint: The block pass ignores cases where the adjacent face is shared with a `blocky` or continuously `smooth` material, drawing only boundary faces [S1, unofficial].

**Formulas and Logic:**
Let $N_{8}(i,j,k)$ be the set of 8 points forming the corner neighborhood of voxel cell $(i,j,k)$ in a standard Marching Cubes context (indices $i, i+1$, etc.) [S1, unofficial].
The smooth pass generates geometry for cell $(i,j,k)$ if:
$$ \exists (x,y,z) \in N_{8}(i,j,k) \text{ such that } P_{x,y,z}.\text{material} = \text{smooth} $$
The blocky pass generates geometry for point $(i,j,k)$ if:
$$ P_{i,j,k}.\text{material} = \text{blocky} $$

**Parameters:**
*   **Density Threshold:** Binary. Values are strictly 0 or 1 [S1, unofficial].
*   **Material Classification:** User-defined or derived from voxel identity [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Duplication:** Without the conditional check in the smooth pass (drawing only if a smooth material is present in the neighborhood), geometry would be duplicated at boundaries where smooth and blocky materials meet [S1, unofficial].
*   **Continuity:** The smooth pass must consider all solid points (density=1) as occupied to prevent holes at the interface between smooth and blocky regions [S1, unofficial].
*   **Manifoldness:** The resulting mesh is not required to be manifold; self-crossing is permitted [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hybrid_blocky_smooth_meshing(grid_points):
    # grid_points: 3D array of shape (W, H, D)
    # Each element has .density (0 or 1) and .material ('smooth' or 'blocky')
    triangles = []
    W, H, D = grid_points.shape

    # --- Smooth Pass (Marching Cubes on cells) ---
    # Cells are defined by 8 corner points. Iterate over cells.
    for i in range(W - 1):
        for j in range(H - 1):
            for k in range(D - 1):
                # Check if any of the 8 corners is 'smooth'
                has_smooth = False
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            if grid_points[i+dx, j+dy, k+dz].material == 'smooth':
                                has_smooth = True
                                break
                        if has_smooth: break
                    if has_smooth: break

                if has_smooth:
                    # Extract densities for the 8 corners
                    # Treat density=1 as occupied regardless of material
                    cell_densities = [
                        grid_points[i, j, k].density, grid_points[i+1, j, k].density,
                        grid_points[i+1, j+1, k].density, grid_points[i, j+1, k].density,
                        grid_points[i, j, k+1].density, grid_points[i+1, j, k+1].density,
                        grid_points[i+1, j+1, k+1].density, grid_points[i, j+1, k+1].density
                    ]
                    # Standard Marching Cubes 256-case lookup table [G]
                    mc_tris = marching_cubes_lookup(cell_densities)
                    for tri in mc_tris:
                        # Convert local edge indices to world coordinates
                        triangles.append(tri_to_world(tri, i, j, k))

    # --- Blocky Pass (Cube faces on points) ---
    for i in range(W):
        for j in range(H):
            for k in range(D):
                if grid_points[i, j, k].material == 'blocky':
                    # Check 6 neighbors. Draw face if neighbor is not 'blocky' and not 'smooth'
                    # (i.e., neighbor is empty or out of bounds)
                    directions = [
                        (1, 0, 0), (-1, 0, 0),
                        (0, 1, 0), (0, -1, 0),
                        (0, 0, 1), (0, 0, -1)
                    ]
                    for dx, dy, dz in directions:
                        ni, nj, nk = i + dx, j + dy, k + dz
                        # Out of bounds or empty/different material -> draw face
                        if not (0 <= ni < W and 0 <= nj < H and 0 <= nk < D):
                            draw_cube_face(triangles, i, j, k, dx, dy, dz)
                        elif grid_points[ni, nj, nk].material not in ('blocky', 'smooth'):
                            draw_cube_face(triangles, i, j, k, dx, dy, dz)

    return triangles

def marching_cubes_lookup(densities):
    # Standard Marching Cubes 256-case lookup table [G]
    # Returns list of triangles as tuples of vertex coordinates
    # Implementation omitted for brevity; uses standard edge-intersection logic
    pass

def tri_to_world(tri, i, j, k):
    # Maps local MC edge indices to grid coordinates
    # Standard MC vertex extraction [G]
    return tri

def draw_cube_face(triangles, i, j, k, dx, dy, dz):
    # Generates 2 triangles for a unit cube face at point (i,j,k) facing (dx,dy,dz)
    # Face vertices are the 4 corners perpendicular to the normal
    base = (i, j, k)
    # Determine the two axes perpendicular to the normal
    if dx != 0:
        a, b = 0, 1
    elif dy != 0:
        a, b = 0, 2
    else:
        a, b = 1, 2
    
    v0 = (base[0] + (1 if a==0 else 0), base[1] + (1 if a==1 else 0), base[2] + (1 if a==2 else 0))
    v1 = (base[0] + (1 if b==0 else 0), base[1] + (1 if b==1 else 0), base[2] + (1 if b==2 else 0))
    v2 = (base[0] + (1 if a==0 else 0) + (1 if b==0 else 0), base[1] + (1 if a==1 else 0) + (1 if b==1 else 0), base[2] + (1 if a==2 else 0) + (1 if b==2 else 0))
    v3 = (base[0] + (1 if b==0 else 0), base[1] + (1 if b==1 else 0), base[2] + (1 if b==2 else 0))
    
    # Two triangles per quad
    triangles.append((v0, v1, v2))
    triangles.append((v0, v2, v3))
```

## Subtopics

### Marching Cubes
The standard algorithm used in the smooth pass. It interpolates vertices along edges based on density gradients [G]. Choose this when smooth, organic surfaces are required [S1, unofficial].

### Blocky Surface Extraction
The technique used in the blocky pass, generating explicit cube faces [S1, unofficial]. Choose this when performance is critical and sharp, angular geometry is desired [Link to Blocky Surface Extraction](6418-blocky-surface-extraction.md).

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as each voxel is processed a constant number of times in both passes [G]. The complexity is significantly lower than a hypothetical single-pass hybrid algorithm which would require handling $3^8 = 6561$ cases [S1, unofficial].
*   **Memory Complexity:** $O(N)$ to store the voxel grid and the output mesh [G].
*   **Performance:** The method avoids complex branching logic for mixed materials within a single pass [S1, unofficial].
*   **Strengths:** Simple implementation; avoids combinatorial explosion of case tables; allows distinct visual styles (smooth vs. blocky) in the same world [S1, unofficial].
*   **Limitations:** The mesh is not manifold; self-intersections may occur at boundaries if not carefully managed; requires binary density [S1, unofficial].
*   **When to use:** When generating voxel worlds that require both smooth terrain and blocky structures [S1, unofficial].
*   **When not to use:** When a strictly manifold mesh is required for physics or advanced rendering techniques [S1, unofficial].

## Background
The method was proposed in a 2014 Stack Overflow answer by user Canis Artorus, addressing a user's need to smooth a voxel world while retaining "blocky" cubes with 90-degree angles [S1, unofficial]. It was developed as a practical solution for game development, specifically for engines using binary voxel data, avoiding the complexity of single-pass algorithms with large case tables [S1, unofficial].

## Sources
[S1] Binary smooth voxels with sharp features, https://stackoverflow.com/questions/21368072/binary-smooth-voxels-with-sharp-features, fetched 2026-10-27 (unofficial)
