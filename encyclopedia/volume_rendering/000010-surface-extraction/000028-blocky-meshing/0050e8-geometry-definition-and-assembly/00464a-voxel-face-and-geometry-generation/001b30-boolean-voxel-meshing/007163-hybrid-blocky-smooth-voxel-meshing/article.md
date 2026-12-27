# Hybrid Blocky-Smooth Voxel Meshing

Also called: Binary smooth voxels with sharp features, Dual-pass Voxel Meshing

## Overview
Hybrid Blocky-Smooth Voxel Meshing generates a triangular mesh from binary voxel data by preserving sharp, 90-degree blocky features in specific regions while smoothing others, using separate meshing passes for different material types [S1, unofficial]. It distinguishes itself from single-pass surface extraction methods by decoupling geometry generation into distinct "smooth" and "blocky" passes, thereby avoiding the combinatorial explosion of case tables required to handle mixed sharp/smooth transitions in a unified algorithm [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D grid of voxels where each voxel has a binary density value ($d \in \{0, 1\}$) and a material classification ($m \in \{\text{smooth}, \text{blocky}\}$) [S1, unofficial].
*   **Output:** A non-manifold triangular mesh representing the surface, allowing self-intersections but requiring topological continuity (no holes) [S1, unofficial].

**Data Structures:**
The voxel grid is indexed by integer coordinates $(i, j, k)$ [G]. Each voxel $V_{i,j,k}$ stores:
1.  `density`: Binary integer (0 or 1) [S1, unofficial].
2.  `material`: Enum or boolean flag indicating 'smooth' or 'blocky' type [S1, unofficial].

**Steps:**
The algorithm iterates through the voxel grid and executes two distinct passes to construct the mesh [S1, unofficial].

1.  **Smooth Pass (Marching Cubes):**
    *   For every voxel cell $V_{i,j,k}$, determine if it should contribute to the smooth mesh [S1, unofficial].
    *   Condition: The voxel cell is processed if at least one of its 8 corner points is classified as `smooth` [S1, unofficial].
    *   Action: Run the standard Marching Cubes algorithm on the 8 corner points of the voxel cell [S1, unofficial].
    *   Constraint: To maintain surface continuity ("solidity"), the smooth pass must treat any point with `density` = 1 as occupied space, regardless of its material type [S1, unofficial].

2.  **Blocky Pass (Cube Face Placement):**
    *   For every voxel $V_{i,j,k}$, determine if it should contribute to the blocky mesh [S1, unofficial].
    *   Condition: The voxel cell is processed if its center point is classified as `blocky` [S1, unofficial].
    *   Action: Generate geometry by placing some of the six quads around the point to form cube faces [S1, unofficial].
    *   Constraint: The block pass ignores cases where the adjacent face is shared with a `blocky` material, though it may optionally ignore `smooth` materials if an extra 8-point neighborhood check is fed into the condition [S1, unofficial].

**Formulas and Logic:**
Let $N_{8}(i,j,k)$ be the set of 8 corner points defining the voxel cell $(i,j,k)$ in a standard Marching Cubes context (indices $i, i+1$, etc.) [S1, unofficial].
The smooth pass generates geometry for cell $(i,j,k)$ if:
$$ \exists (x,y,z) \in N_{8}(i,j,k) \text{ such that } V_{x,y,z}.\text{material} = \text{smooth} $$
The blocky pass generates geometry for voxel $(i,j,k)$ if:
$$ V_{i,j,k}.\text{material} = \text{blocky} $$

**Parameters:**
*   **Density Threshold:** Binary. Values are strictly 0 or 1 [S1, unofficial].
*   **Material Classification:** User-defined or derived from voxel identity [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Duplication:** Without the conditional check in the smooth pass (drawing only if a smooth material is present in the neighborhood), geometry would be duplicated at boundaries where smooth and blocky materials meet [S1, unofficial].
*   **Continuity:** The smooth pass must consider all solid points (density=1) as occupied to prevent holes at the interface between smooth and blocky regions [S1, unofficial].
*   **Manifoldness:** The resulting mesh is not required to be manifold; self-crossing is permitted [S1, unofficial].
*   **Neighbor Checks:** Ignoring `smooth` neighbors in the block pass requires feeding 8 extra points into the check, which may increase overhead compared to rendering interior faces [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hybrid_blocky_smooth_meshing(grid):
    # grid: 3D array of shape (W, H, D)
    # Each element has .density (0 or 1) and .material ('smooth' or 'blocky')
    triangles = []
    W, H, D = grid.shape

    # Standard Marching Cubes 256-case lookup table [G]
    MC_TABLE = {
        0: [], 1: [(0, 4, 7)], 2: [(0, 1, 4)], 3: [(0, 1, 4), (1, 5, 4), (1, 2, 5)],
        255: [(0, 1, 4), (0, 3, 4), (0, 4, 7), (1, 2, 5), (2, 3, 6), (3, 7, 6), (4, 5, 7), (5, 6, 7)]
    }
    EDGE_VERTS = [
        (0,1), (1,2), (3,2), (0,3), (4,5), (5,6), (7,6), (4,7),
        (0,4), (1,5), (2,6), (3,7)
    ]

    def get_vertex(edge_idx, corners):
        v1, v2 = EDGE_VERTS[edge_idx]
        d1, d2 = corners[v1].density, corners[v2].density
        if d1 == d2: return None
        t = d1 / (d1 - d2)
        return (corners[v1][0] + t*(corners[v2][0]-corners[v1][0]),
                corners[v1][1] + t*(corners[v2][1]-corners[v1][1]),
                corners[v1][2] + t*(corners[v2][2]-corners[v1][2]))

    def run_marching_cubes(i, j, k):
        corners = [grid[i+dx, j+dy, k+dz] for dx in (0,1) for dy in (0,1) for dz in (0,1)]
        config = sum(c.density << b for b, c in enumerate(corners))
        tris = MC_TABLE.get(config, [])
        for tri in tris:
            yield (get_vertex(tri[0], corners), get_vertex(tri[1], corners), get_vertex(tri[2], corners))

    # --- Smooth Pass (Marching Cubes on cells) ---
    for i in range(W - 1):
        for j in range(H - 1):
            for k in range(D - 1):
                has_smooth = any(grid[i+dx, j+dy, k+dz].material == 'smooth'
                                 for dx in (0,1) for dy in (0,1) for dz in (0,1))
                if has_smooth:
                    for tri in run_marching_cubes(i, j, k):
                        triangles.append(tri)

    # --- Blocky Pass (Cube faces on points) ---
    for i in range(W):
        for j in range(H):
            for k in range(D):
                if grid[i, j, k].material == 'blocky':
                    directions = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
                    for dx, dy, dz in directions:
                        ni, nj, nk = i+dx, j+dy, k+dz
                        # Draw face if neighbor is out of bounds, empty, or smooth
                        if not (0 <= ni < W and 0 <= nj < H and 0 <= nk < D):
                            draw_cube_face(triangles, i, j, k, dx, dy, dz)
                        elif grid[ni, nj, nk].material != 'blocky':
                            draw_cube_face(triangles, i, j, k, dx, dy, dz)

    return triangles

def draw_cube_face(triangles, i, j, k, dx, dy, dz):
    # Generates 2 triangles for a unit cube face at point (i,j,k) facing (dx,dy,dz)
    base = (i, j, k)
    # Determine the two axes perpendicular to the normal
    if dx != 0: a, b = 1, 2
    elif dy != 0: a, b = 0, 2
    else: a, b = 0, 1
    
    v0 = (base[0] + (1 if a==0 else 0), base[1] + (1 if a==1 else 0), base[2] + (1 if a==2 else 0))
    v1 = (base[0] + (1 if b==0 else 0), base[1] + (1 if b==1 else 0), base[2] + (1 if b==2 else 0))
    v2 = (base[0] + (1 if a==0 else 0) + (1 if b==0 else 0), base[1] + (1 if a==1 else 0) + (1 if b==1 else 0), base[2] + (1 if a==2 else 0) + (1 if b==2 else 0))
    v3 = (base[0] + (1 if b==0 else 0), base[1] + (1 if b==1 else 0), base[2] + (1 if b==2 else 0))
    
    # Two triangles per quad
    triangles.append((v0, v1, v2))
    triangles.append((v0, v2, v3))
```

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as each voxel is processed a constant number of times in both passes [G]. The complexity is significantly lower than a hypothetical single-pass hybrid algorithm which would require handling $3^8 = 6561$ cases [S1, unofficial].
*   **Memory Complexity:** $O(N)$ to store the voxel grid and the output mesh [G].
*   **Performance:** The method avoids complex branching logic for mixed materials within a single pass [S1, unofficial].
*   **Strengths:** Simple implementation; avoids combinatorial explosion of case tables; allows distinct visual styles (smooth vs. blocky) in the same world [S1, unofficial].
*   **Limitations:** The mesh is not manifold; self-intersections may occur at boundaries if not carefully managed; requires binary density [S1, unofficial].
*   **When to use:** When generating voxel worlds that require both smooth terrain and blocky structures [S1, unofficial].
*   **When not to use:** When a strictly manifold mesh is required, as the method allows self-intersections [S1, unofficial].

## Background
The method was proposed in a 2014 Stack Overflow answer by user Canis Artorus, addressing a user's need to smooth a voxel world while retaining "blocky" cubes with 90-degree angles [S1, unofficial]. It was developed as a practical solution for game development, specifically for engines using binary voxel data, avoiding the complexity of single-pass algorithms with large case tables [S1, unofficial].

## Sources
[S1] Binary smooth voxels with sharp features, https://stackoverflow.com/questions/21368072/binary-smooth-voxels-with-sharp-features, fetched 2026-10-27 (unofficial)
