# Snap Marching Cubes

Also called: SnapMC, Snapping for Quality Mesh Generation, UMC SnapMC

## Overview
Snap Marching Cubes (SnapMC) is an isosurface extraction variant that improves mesh quality and reduces triangle count by snapping isosurface vertices to grid vertices when they are sufficiently close [S2, unofficial]. It solves the problem of poor-quality triangles (small angles, tiny areas) produced by standard Marching Cubes, which are problematic for numerical simulation [S2, unofficial]. Unlike standard Marching Cubes, which produces manifold surfaces, SnapMC often produces non-manifold surfaces due to the merging of geometrically close vertices that may not share an edge [S2, unofficial]. It is distinct from adaptive methods like Afront and DelIso by being non-adaptive and significantly faster, though it sacrifices topological correctness and manifold properties [S2, unofficial].

## How it works
SnapMC modifies the scalar field before running the standard Marching Cubes algorithm to force vertices near grid points to lie exactly on them [S2, unofficial]. The algorithm operates in two main phases: a pre-processing phase to identify and modify grid values, and the standard Marching Cubes construction phase, followed by a post-processing step to restore geometric accuracy for snapped vertices [S2, unofficial].

Inputs and Outputs: The input is a 3D scalar grid $V$ with dimensions $(D_x+1) \times (D_y+1) \times (D_z+1)$, an isovalue $\sigma$, and a snap parameter $\gamma \in [0, 0.5]$ [S2, unofficial]. The output is a polygonal mesh representing the isosurface $\sigma$ [S2, unofficial].

Data Structures: The implementation uses structures to track grid vertices, edges, and snapping status [S1, unofficial]. Based on the reference implementation [S1, unofficial], the following structures are used:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```c
struct UMC_Isovertex {
    float position[3]; // World coordinates of the vertex
    int index;         // Index in the output vertex buffer
};

struct UMC_Edge {
    int v1, v2;        // Indices of the two grid vertices defining the edge
    float iso_vertex[3]; // Interpolated isosurface vertex position
    int snapped;       // Boolean flag (0 or 1) indicating if this edge's isovertex was snapped
};

struct UMC_Chunk {
    int pem;           // Padding/alignment or specific chunk ID
    uint32_t dim;      // Grid dimension size (assuming uniform cubic chunks for simplicity in indexing)
    float snap_threshold; // Pre-calculated snapping distance threshold
    uint16_t* grid_signs; // Bitmask array representing the sign of grid vertices
    struct UMC_Isovertex* grid_verts; // Array of grid vertices
    struct UMC_Edge* edges; // Array of edges
    uint32_t snapped_count; // Counter for snapped vertices
};
```
Note: The exact layout of `grid_signs` and `edges` depends on the specific chunking and indexing scheme (e.g., `ENCODE3D`, `INDEX3D` macros in [S1, unofficial]) [S1, unofficial]. The `snap_threshold` is typically $\gamma L$, where $L$ is the grid edge length [S2, unofficial].

Algorithm Steps:
1. Identify Bipolar Edges and Locate Isovertices: Iterate over all edges of the scalar grid [S2, unofficial]. An edge is bipolar if its endpoints have scalar values on opposite sides of the isovalue $\sigma$ (i.e., $(V(v_1) - \sigma)(V(v_2) - \sigma) < 0$) [S2, unofficial]. For each bipolar edge, compute the isosurface vertex position $w$ using linear interpolation [S2, unofficial].
2. Determine Snapping Candidates: For each grid vertex $v$, if the distance from some isosurface vertex to $v$ is less than $\gamma L$, reset the scalar value of $v$ to the isovalue $\sigma$ [S2, unofficial].
3. Modify Scalar Field: Apply the resets from Step 2 to the grid [S2, unofficial]. This modification ensures that the subsequent Marching Cubes pass will place the vertex exactly at $v$'s location [S2, unofficial].
4. Run Marching Cubes: Execute the standard Marching Cubes algorithm on the modified scalar grid using an extended lookup table that handles the '=' (equal to isovalue) case correctly [S2, unofficial]. This produces a mesh where some vertices are exactly at grid locations [S2, unofficial].
5. Restore Geometric Accuracy (Post-Processing): For each isosurface vertex $w$ in the output mesh that lies exactly on a grid vertex $v$ (due to snapping), reposition $w$ to the location of the closest isosurface vertex from the *original* (unmodified) grid calculation performed in Step 1 [S2, unofficial].

Pseudocode:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def snap_marching_cubes(V, isovalue, gamma, dim):
    """
    V: 3D array of shape (dim+1, dim+1, dim+1)
    isovalue: float sigma
    gamma: snap parameter in [0, 0.5]
    dim: integer grid dimension
    """
    L = 1.0
    threshold = gamma * L
    # Store original isosurface vertex positions for each edge
    edge_iso_positions = {}

    # Step 1: Identify bipolar edges and compute original isosurface vertices
    for x in range(dim):
        for y in range(dim):
            for z in range(dim):
                # Check 3 edges per cell to avoid duplicates
                edges = [
                    ((x, y, z), (x + 1, y, z)),
                    ((x, y, z), (x, y + 1, z)),
                    ((x, y, z), (x, y, z + 1))
                ]
                for v1, v2 in edges:
                    val1 = V[v1]
                    val2 = V[v2]
                    # Check if bipolar
                    if (val1 - isovalue) * (val2 - isovalue) < 0:
                        # Linear interpolation
                        t = (isovalue - val1) / (val2 - val1)
                        iso_pos = (v1[0] + t * (v2[0] - v1[0]),
                                   v1[1] + t * (v2[1] - v1[1]),
                                   v1[2] + t * (v2[2] - v1[2]))
                        edge_key = tuple(sorted([v1, v2]))
                        edge_iso_positions[edge_key] = iso_pos

                        # Step 2: Check distance to grid vertices
                        for v in [v1, v2]:
                            dist = ((iso_pos[0] - v[0])**2 + (iso_pos[1] - v[1])**2 + (iso_pos[2] - v[2])**2)**0.5
                            if dist < threshold:
                                V[v] = isovalue

    # Step 3: Run Marching Cubes on modified grid
    mesh = marching_cubes(V, isovalue)

    # Step 4: Restore geometric accuracy
    for vertex in mesh.vertices:
        grid_v = (round(vertex.position[0]), round(vertex.position[1]), round(vertex.position[2]))
        # Check all 3 incident edges for this grid vertex
        for v1, v2 in [((grid_v[0]-1, grid_v[1], grid_v[2]), grid_v),
                       ((grid_v[0], grid_v[1]-1, grid_v[2]), grid_v),
                       ((grid_v[0], grid_v[1], grid_v[2]-1), grid_v)]:
            edge_key = tuple(sorted([v1, v2]))
            if edge_key in edge_iso_positions:
                closest_original_pos = edge_iso_positions[edge_key]
                vertex.position = closest_original_pos
                break

    return mesh

def marching_cubes(V, isovalue):
    """Standard Marching Cubes algorithm from parent article [S2, unofficial].
    Iterates over all cells, computes cell index from vertex signs,
    uses lookup table to generate triangles, and assembles mesh.
    Returns a mesh object with vertices and triangles."""
    vertices = []
    triangles = []
    dim = len(V) - 1
    for x in range(dim):
        for y in range(dim):
            for z in range(dim):
                # Compute cell index (0-15) based on signs relative to isovalue
                idx = 0
                for dx in range(2):
                    for dy in range(2):
                        for dz in range(2):
                            if V[x+dx, y+dy, z+dz] < isovalue:
                                idx |= (1 << (dx * 4 + dy * 2 + dz))
                # Lookup table defines edges to connect for each case
                # Standard MC lookup table (simplified for brevity)
                cases = {
                    0: [], 1: [(0,1)], 2: [(1,2)], 3: [(0,2)], 4: [(0,3)],
                    5: [(0,3),(1,2)], 6: [(0,1),(2,3)], 7: [(0,1)],
                    8: [(0,3)], 9: [(0,3),(1,2)], 10: [(0,1),(2,3)],
                    11: [(0,1)], 12: [(0,3)], 13: [(0,3),(1,2)], 14: [(0,1),(2,3)], 15: []
                }
                # Edge definitions for a cube (0-11)
                edge_defs = [
                    (0,1), (1,2), (2,3), (3,0), # Bottom face
                    (4,5), (5,6), (6,7), (7,4), # Top face
                    (0,4), (1,5), (2,6), (3,7)  # Vertical edges
                ]
                # Interpolate edge midpoints and add triangles
                for e1, e2 in cases.get(idx, []):
                    p1 = interpolate_edge(V, isovalue, edge_defs[e1], x, y, z)
                    p2 = interpolate_edge(V, isovalue, edge_defs[e2], x, y, z)
                    triangles.append((p1, p2))
    return type('Mesh', (), {'vertices': [], 'triangles': triangles})()

def interpolate_edge(V, isovalue, edge_idx, x, y, z):
    # Returns interpolated point on the specified edge of the cell
    # Edge indices map to grid vertex pairs
    edge_pairs = [
        ((x,y,z), (x+1,y,z)), ((x+1,y,z), (x+1,y+1,z)),
        ((x+1,y+1,z), (x,y+1,z)), ((x,y+1,z), (x,y,z)),
        ((x,y,z+1), (x+1,y,z+1)), ((x+1,y,z+1), (x+1,y+1,z+1)),
        ((x+1,y+1,z+1), (x,y+1,z+1)), ((x,y+1,z+1), (x,y,z+1)),
        ((x,y,z), (x,y,z+1)), ((x+1,y,z), (x+1,y,z+1)),
        ((x+1,y+1,z), (x+1,y+1,z+1)), ((x,y+1,z), (x,y+1,z+1))
    ]
    v1, v2 = edge_pairs[edge_idx]
    val1, val2 = V[v1], V[v2]
    t = (isovalue - val1) / (val2 - val1)
    return (v1[0] + t*(v2[0]-v1[0]), v1[1] + t*(v2[1]-v1[1]), v1[2] + t*(v2[2]-v1[2]))
```

Parameters:
- **$\gamma$ (gamma)**: The snap parameter, range $[0, 0.5]$ [S2, unofficial]. Controls the snapping distance threshold $\gamma L$ [S2, unofficial]. Smaller values result in less triangle reduction but better topological preservation [S2, unofficial]. Typical value used in experiments is $0.3$ [S2, unofficial].
- **$L$**: Length of grid edges [S2, unofficial]. In normalized grids, $L=1$ [S2, unofficial].
- **$\sigma$ (isovalue)**: The scalar value defining the isosurface [S2, unofficial].

Edge Cases and Pitfalls:
- **Topological Changes**: Snapping merges geometrically close vertices even if they are not connected by edges [S2, unofficial]. This can eliminate small components, join different components, or close loops in the isosurface [S2, unofficial].
- **Non-Manifold Surfaces**: Merging vertices that do not share an edge produces non-manifold surfaces [S2, unofficial]. Facets glued together appear as duplicate triangles with opposite orientation [S2, unofficial]. This is problematic for simulation software [S2, unofficial].
- **Boundary Conditions**: Vertices on the chunk boundary must be handled carefully to ensure consistency across chunk boundaries [S1, unofficial]. In chunk-based implementations, boundary vertices are often skipped to prevent cross-chunk snapping artifacts [S1, unofficial].

## Operating characteristics
- **Time Complexity**: SnapMC takes approximately twice as long as standard Marching Cubes [S2, unofficial]. The extra time is spent in the snapping phase (identifying candidates and modifying the grid) [S2, unofficial].
- **Memory Complexity**: Requires storage for the original isosurface vertices to restore geometric accuracy [S2, unofficial].
- **Measured Performance**:
    - On a $256 \times 256 \times 256$ aneurism dataset with $\gamma=0.3$: SnapMC produced 106,356 triangles in 1.52s, reducing triangle count by ~39% compared to Regular MC (175,832 triangles in 0.71s) [S2, unofficial].
    - On a $256 \times 256 \times 256$ bonsai dataset with $\gamma=0.3$: SnapMC produced 729,623 triangles in 2.19s, reducing triangle count by ~43% compared to Regular MC (1,284,542 triangles in 1.16s) [S2, unofficial].
    - On the lobster dataset with $\gamma=0.3$: SnapMC produced 223K triangles in 0.8s with a minimum angle of 13.3 degrees [S2, unofficial].
- **Strengths**:
    - Significantly reduces triangle count (25-40% reduction) [S2, unofficial].
    - Improves mesh quality by eliminating small angles and tiny triangles, producing well-shaped triangles suitable for numerical simulation [S2, unofficial].
    - Runs an order of magnitude faster than adaptive methods like Afront and DelIso [S2, unofficial].
- **Limitations**:
    - Produces non-manifold surfaces, which are problematic for many simulation and rendering applications [S2, unofficial].
    - Can introduce topological errors (merging components, closing loops) [S2, unofficial].
    - Not adaptive; does not add triangles in areas of high curvature [S2, unofficial].
- **When to Use**: When mesh quality (angle distribution, triangle count) is more important than topological correctness and manifold properties, and when computational speed is critical compared to adaptive methods [S2, unofficial].
- **When Not to Use**: When a manifold surface is required, or when topological accuracy is critical [S2, unofficial].

## Background
Snap Marching Cubes was introduced by S. Raman and R. Wenger in the paper "Quality Isosurface Mesh Generation" [S2, unofficial]. The algorithm was developed to address the notorious issue of Marching Cubes producing isosurface triangles with small angles, which are created when two triangle vertices are very close to a grid vertex while the third is far away [S2, unofficial]. The method modifies the scalar field to snap isosurface vertices close to grid vertices onto those grid vertices, thereby improving mesh quality [S2, unofficial]. The source code and executables are publicly available at www.cse.ohio-state.edu/graphics/isotable [S2, unofficial].

## Sources
[S1] Lin20/PushingVoxelsForward, https://github.com/Lin20/PushingVoxelsForward, fetched 2026-10-27 (unofficial)
[S2] Extended Marching Cubes, http://www.cse.ohio-state.edu/~wenger/publications/isomesh.pdf, fetched 2026-10-29 (unofficial)
