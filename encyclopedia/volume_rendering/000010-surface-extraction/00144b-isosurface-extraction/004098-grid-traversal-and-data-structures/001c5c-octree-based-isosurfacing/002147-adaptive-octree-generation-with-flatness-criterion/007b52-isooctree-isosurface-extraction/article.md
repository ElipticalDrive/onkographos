# IsoOctree Isosurface Extraction

Also called: Mesh-simplification isosurface extraction

## Overview
IsoOctree is an isosurface extraction method designed for mesh simplification contexts. It computes the Euclidean Distance Transform (EDT) of an input mesh, adapts an octree to sample the transform more finely near the surface, and extracts the zero-crossing isosurface [S1, unofficial]. It distinguishes itself from sibling methods by relying on the EDT of the input geometry rather than a scalar field defined on a grid, allowing for adaptive refinement based on surface proximity and curvature [S1, unofficial].

## How it works
**Inputs:** A polygonal mesh defined by a vertex list and a polygon list (triangles or quads), maximum octree depth, flatness criterion, and output flags [S1, unofficial].
**Outputs:** A polygonal representation (default), a manifold triangle mesh, or a standard triangle mesh [S1, unofficial].

**Data Structures:**
*   **OctNode:** Contains a pointer to the parent (`OctNode* parent`), a pointer to children (`OctNode* children`), and generic node data (`NodeData nodeData`) [S1, unofficial].
*   **OctNode::Neighbors:** A 3x3x3 array of `OctNode` pointers (`OctNode* neighbors[3][3][3]`) storing neighbor references, along with a `NodeIndex` (`NodeIndex nIndex`) [S1, unofficial].
*   **MarchingCubes::caseTable:** Static array of $2^8 = 256$ elements. Each element is a `std::vector<std::vector<int>>` representing the topology of the isosurface for each of the 256 cube configurations [S1, unofficial].
*   **MarchingCubes::fullCaseMap:** Static array of $2^{14} = 16384$ integers. Maps full case indices (considering face orientations) to standard case indices [S1, unofficial].
*   **MarchingCubes::fullCaseTable:** Static array of $2^{14} = 16384$ elements. Each element is a `std::vector<std::vector<std::vector<int>>>` representing the topology for full cases [S1, unofficial].

**Steps:**
1.  **Compute EDT:** Calculate the Euclidean Distance Transform of the input mesh [S1, unofficial].
2.  **Adapt Octree:** Refine the octree based on the EDT data, sampling more finely near the surface. Refinement can be restricted to high-curvature regions via parameters [S1, unofficial].
3.  **Extract Isosurface:** Compute the zero-crossing isosurface using the adapted octree [S1, unofficial].
4.  **Output:** Write the result. By default, output is a polygonal representation [S1, unofficial].
5.  **Triangulation (Optional):** If the triangulation flag is enabled, compute the minimal area triangulation to obtain a triangulated output [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def iso_octree_extract(vertices, polygons, max_depth, flatness, output_mode='polygonal', triangulate=False):
    # 1. Compute Euclidean Distance Transform (EDT)
    # Note: Implementation details for EDT are not provided in the source.
    # The source assumes the input mesh is watertight with properly oriented triangles.
    edt_data = compute_edt(vertices, polygons)

    # 2. Initialize Octree and Mesh Info
    octree = Octree(max_depth=max_depth)
    mesh_info = MeshInfo()
    
    # 3. Set Mesh Data and Transform
    # The source uses a 'setConforming' function which computes translation and scale
    # to normalize the mesh.
    translate, scale = compute_transform(vertices)
    mesh_info.set(vertices, polygons, width=1.1, translate=translate, scale=scale)

    # 4. Adapt Octree to EDT
    # Refine nodes based on flatness and EDT values
    octree.adapt(edt_data, flatness=flatness)

    # 5. Extract Isosurface
    # Compute zero-crossing isosurface
    # Uses Marching Cubes topology tables (caseTable, fullCaseTable)
    isosurface = extract_zero_crossing(octree, edt_data)

    # 6. Output Generation
    if output_mode == 'polygonal':
        return isosurface.to_polygonal()
    elif output_mode == 'manifold':
        return isosurface.to_manifold_triangle_mesh()
    elif output_mode == 'standard':
        return isosurface.to_standard_triangle_mesh()
    
    if triangulate:
        return minimal_area_triangulation(isosurface)

    return isosurface
```

**Parameters:**
*   `max_depth`: Maximum depth of the octree. Not given in the sources.
*   `flatness`: Criterion for refinement. Not given in the sources.
*   `width`: Scaling factor for mesh info. Default 1.1 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The EDT construction assumes the input mesh is watertight with properly oriented triangles. If not, spurious disconnected surface patches may be generated [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources.
**Measured Performance:** Not given in the sources.
**Strengths:** Supports adaptive refinement near the surface and high-curvature regions. Provides multiple output modes (polygonal, manifold, standard) [S1, unofficial].
**Limitations:** Requires a watertight, properly oriented input mesh. Relies on EDT computation which can be expensive for large meshes.
**When to use:** When mesh simplification is the goal and the input is a clean polygonal mesh.
**When not to use:** When the input mesh is not watertight or when a scalar field on a grid is already available.

## Background
IsoOctree is an implementation of isosurface extraction in the context of mesh simplification. It is based on the work of Misha Kazhdan [S1, unofficial]. The method was ported to Unix by Max Jiang [S1, unofficial].

## Sources
[S1] GitHub - maxjiang93/IsoOctree: IsoOctree (Unix Port for Misha Kazhdan's ..., https://github.com/maxjiang93/IsoOctree, fetched 2026-11-16 (unofficial)
