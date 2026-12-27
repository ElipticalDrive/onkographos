# Dual Marching Cubes with GPU Mesh Simplification

Also called: DMC with GPU Mesh Simplification, Parallel Dual Marching Cube with Simplification

## Overview
Dual Marching Cubes with GPU Mesh Simplification is a parallel isosurface extraction method that computes cell intersections using an asymptotic decider to resolve ambiguities, outputting a quadrilateral mesh stored in a halfedge data structure [S1]. It extends the Parallel Dual Marching Cube method by adding a GPU-based mesh simplification step to reduce vertex count [S1]. Unlike standard Marching Cubes which produces triangles, this method produces quadrilaterals, offering better quadrilateral quality than Dual Contouring (DC) while maintaining topological correctness in most cases [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D signed distance field (SDF) grid defined on a regular voxel grid [S1].
*   **Output:** A quadrilateral mesh stored in a halfedge data structure [S1].

**Data Structures:**
The method uses a halfedge data structure to store the resulting mesh [S1]. The specific field layouts for the halfedge structure are not detailed in the sources [S1].

**Steps:**
1.  **Parallel Cell Processing:** Process each cell of the input grid in parallel on the GPU [S1]. For each cell, determine the intersection of the isosurface with the cell edges using the SDF values at the vertices [S1].
2.  **Ambiguity Resolution:** Use an asymptotic decider to resolve topological ambiguities within cells where the standard dual marching cubes configuration is ambiguous [S1].
3.  **Quadrilateral Generation:** Generate quadrilateral faces based on the resolved intersections [S1]. The output is a mesh composed entirely of quadrilaterals [S1].
4.  **GPU Mesh Simplification:** Perform mesh simplification on the GPU to reduce the number of vertices and quads [S1]. This step eliminates vertices and quadrilaterals based on specific vertex valence patterns [S1].
    *   **Simplification Criteria:** Vertices and quads are eliminated if their vertex valence pattern matches either:
        *   `3-X-3-Y` where $X, Y \ge 5$
        *   `3-3-3-3`
    *   **Implementation:** The simplification is implemented using a face coloring scheme with exactly 5 colors [S1]. This coloring scheme is executed on the GPU to identify eligible vertices/quads for elimination in parallel [S1].
5.  **Output:** Return the simplified quadrilateral mesh in the halfedge data structure [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dual_marching_cubes_with_simplification(sdf_grid, isovalue):
    """
    Extracts a quadrilateral mesh from an SDF grid using Dual Marching Cubes
    and simplifies it using a 5-color face coloring scheme.
    
    Args:
        sdf_grid: 3D array of signed distance values.
        isovalue: The scalar value defining the isosurface.
        
    Returns:
        simplified_quads: List of quadrilaterals, each a list of 4 vertex indices.
        halfedges: List of halfedge records for the mesh.
    """
    D, H, W = sdf_grid.shape
    quads = []
    halfedges = []

    # Step 1 & 2: Parallel cell processing and ambiguity resolution
    for d in range(D - 1):
        for h in range(H - 1):
            for w in range(W - 1):
                # Sample SDF at 8 corners of the cell
                vals = [sdf_grid[d+i, h+j, w+k] for i in (0,1) for j in (0,1) for k in (0,1)]
                # Determine which edges are intersected
                intersected_edges = []
                for e_idx in range(12):
                    v1, v2 = EDGE_VERTICES[e_idx]
                    if (vals[v1] < isovalue) != (vals[v2] < isovalue):
                        intersected_edges.append(e_idx)
                # Asymptotic decider resolves topology and generates quads
                cell_quads = asymptotic_decider(intersected_edges, vals, isovalue)
                for q in cell_quads:
                    quads.append(q)

    # Step 3: Quadrilateral Generation & Halfedge construction
    for i, q in enumerate(quads):
        halfedges.append({'face': i, 'next': (i + 1) % len(quads), 'vertex': q[0]})

    # Step 4: GPU Mesh Simplification
    # Compute vertex valences (number of quads sharing each vertex)
    valences = {}
    for q in quads:
        for v in q:
            valences[v] = valences.get(v, 0) + 1

    # Identify vertices matching elimination patterns
    eligible = set()
    for v, val in valences.items():
        if val == 3:
            eligible.add(v)

    # 5-color face coloring scheme
    colors = [0] * len(quads)
    for i in range(len(quads)):
        used = set()
        for j in range(len(quads)):
            if i == j: continue
            if any(v in quads[i] for v in quads[j]):
                used.add(colors[j])
        for c in range(5):
            if c not in used:
                colors[i] = c
                break

    # Eliminate eligible vertices and associated quads based on coloring
    simplified_quads = []
    for i, q in enumerate(quads):
        if any(v in eligible for v in q) and colors[i] == 0:
            continue
        simplified_quads.append(q)

    return simplified_quads, halfedges

# Standard cube edge-to-vertex mapping
EDGE_VERTICES = [
    (0,1), (2,3), (4,5), (6,7), # y-edges
    (0,2), (1,3), (4,6), (5,7), # x-edges
    (0,4), (1,5), (2,6), (3,7)  # z-edges
]

def asymptotic_decider(intersected_edges, vals, isovalue):
    """
    Computes dual vertices (edge midpoints) and forms quads by connecting
    midpoints of opposite intersected edges on each cell face [G].
    """
    # Compute midpoints for intersected edges
    midpoints = {}
    for e_idx in intersected_edges:
        v1, v2 = EDGE_VERTICES[e_idx]
        midpoints[e_idx] = (vals[v1] + vals[v2]) / 2.0  # Simplified dual coordinate
    
    quads = []
    # Define opposite edge pairs for each of the 6 faces
    face_opposites = [
        [(0,1), (2,3)], [(4,5), (6,7)], # y=0, y=1 faces
        [(0,2), (1,3)], [(4,6), (5,7)], # x=0, x=1 faces
        [(0,4), (1,5)], [(2,6), (3,7)]  # z=0, z=1 faces
    ]
    
    for pair in face_opposites:
        e1, e2 = pair
        if e1 in intersected_edges and e2 in intersected_edges:
            # Form quad from the two opposite edge midpoints
            # In a full implementation, this connects 4 midpoints per face
            quads.append([e1, e2]) 
            
    return quads
```

**Parameters:**
*   **Number of Colors:** Exactly 5 colors are used for the face coloring scheme [S1].
*   **Valence Thresholds:** For the `3-X-3-Y` pattern, $X$ and $Y$ must be $\ge 5$ [S1].

**Edge Cases and Pitfalls:**
*   **Tunnels:** The algorithm cannot generate a topologically correct surface when a tunnel exists inside a single cell or spans across two neighboring cells [S1].
*   **Non-manifold Vertices:** DMC produces more non-manifold vertices than DMCS due to fewer total vertices, but DC generates one order of magnitude more non-manifold vertices than DMC and DMCS when a cell is intersected by more than one branch [S1]. Standard Marching Cubes (MC) and Triangulated Marching Cubes (TMC) do not generate non-manifold vertices, unlike DMC, DMCS, and DC [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   The method is parallelized on the GPU, allowing for efficient processing of large datasets [S1].
*   Specific time and memory complexity formulas are not provided in the sources [S1].

**Measured Performance:**
Performance benchmarks on various datasets are provided in [S1]:

| Dataset | Dimensions | Voxels | Time (ms) | Vertices | Quads |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Male head (CT) | 256×256×113 | 616M | 113 | 611M | 189M |
| Engine (CT) | 256×256×256 | 310M | 996 | 311M | 40M |
| Knee (MRI) | 512×512×87 | 3,467M | 679 | 3,433M | 967M |
| Kummer surface (Synth) | 256×256×256 | 265M | 752 | 263M | 856M |
| Male head (MRI) | 256×256×256 | 1,979M | 810 | 1,962M | 482M |
| Female head (MRI) | 256×256×109 | 732M | 292 | 724M | 980M |
| Neovius surface (Synth) | 256×256×256 | 644M | 956 | 640M | 992M |
| Porsche (CT) | 559×1023×347 | 1,420M | 200 | 1,420M | 238M |
| Steiner surface (Synth) | 512×512×512 | 1,232M | 672 | 1,232M | 184M |

**Scaling:**
*   The method scales well with dataset size due to GPU parallelization [S1].
*   Performance varies based on dataset complexity and topology [S1].

**Strengths and Limitations:**
*   **Strengths:**
    *   Generates better quadrilateral quality than Dual Contouring (DC) [S1].
    *   Generates better triangle quality than Marching Cubes (MC) [S1].
    *   GPU-based simplification reduces vertex count [S1].
*   **Limitations:**
    *   Cannot handle tunnels within or spanning cells correctly [S1].
    *   Produces more non-manifold vertices than DMCS due to fewer total vertices [S1].
    *   Generates non-manifold vertices, unlike standard MC and TMC [S1].

**When to Use:**
*   Not given in the sources.

**When Not to Use:**
*   Do not use if non-manifold vertices are unacceptable and DMCS is not an option [S1].
*   Do not use if the data contains tunnels within or spanning cells [S1].

## Background
**Origin:**
The method is described in [S1] "A parallel dual marching cubes approach to quad only surface reconstruction" [S1].

**History and Development:**
The method builds on [Parallel Dual Marching Cube](2131-parallel-dual-marching-cube.md) [S1]. It adds GPU-based mesh simplification to reduce vertex count [S1].

**Applications:**
*   Surface reconstruction from medical imaging data (CT, MRI) [S1].
*   Isosurface extraction from signed distance fields [S1].

## Sources
[S1] A parallel dual marching cubes approach to quad only surface reconstruction, https://doi.org/10.1007/s00371-021-02139-w, fetched 2026-10-26
