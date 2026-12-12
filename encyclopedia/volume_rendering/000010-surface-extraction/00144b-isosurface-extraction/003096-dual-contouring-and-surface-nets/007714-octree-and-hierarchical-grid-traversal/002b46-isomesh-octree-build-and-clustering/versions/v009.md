# Isomesh Octree Build and Clustering

Also called: Voxel Level of Detail with Dual Contouring

## Overview
Isomesh Octree Build and Clustering is a hierarchical surface extraction method that generates a triangular mesh from an implicit function defined over an octree structure [S1, S2, unofficial]. It solves the problem of efficient surface extraction in sparse or hierarchical domains by recursively building an octree, clustering vertices at each node level using Disjoint Set Union (DSU) and Quadratic Error Function (QEF) solvers, and merging geometric primitives while preserving material properties and minimizing reconstruction error [S1, unofficial]. Unlike standard dual contouring which operates on a fixed grid, this method adapts resolution locally via octree subdivision and treats branches at depth $X$ above the leaves as new leaves to generate coarser levels of detail, effectively creating a multi-resolution mesh [S2, unofficial]. It sets itself apart from its siblings by explicitly handling the "skirt" (boundary) recalculation separately from the main mesh body to minimize LOD update overhead, and by using DSU to merge vertices across different subdivision levels [S1, S2, unofficial].

## How it works
The method consists of three main phases: Grid Filling, Octree Build, and Clustering/Mesh Generation [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- An implicit function $f(\mathbf{p})$ and its gradient $\nabla f(\mathbf{p})$ [G].
- A grid size `size` (must be $\ge 2$, a power of two, and $\le 1024$) [S1, unofficial].
- A global scale `m_globalScale` and half-size `m_halfSize` [S1, unofficial].

**Outputs:**
- A hierarchical octree where each node contains a list of vertices (`m_vertices`) with position, normal, material, error, and QEF state [S2, unofficial].
- A final `Mesh` object containing the extracted triangles [G].

### Data Structures
**UniformGrid:**
- `m_mat`: A raw array of `Material` with layout `Material[(size + 1) * (size + 1) * (size + 1)]` [S1, unofficial].
- Indexing is Z-major: `idx = ((y + m_halfSize) * (m_size + 1) + (x + m_halfSize)) * (m_size + 1) + (z + m_halfSize)` [S1, unofficial].
- `m_edgeX`, `m_edgeY`, `m_edgeZ`: Storage for Hermite data (intersection points and normals) on grid edges [S1, unofficial].

**Octree Node:**
- `m_vertices`: A vector of vertex structures. Each vertex contains:
  - `m_position`: `glm::vec3`
  - `m_normal`: `glm::vec3`
  - `m_material`: `Material`
  - `m_error`: float (QEF error)
  - `m_qef`: QEF state
  - `m_parent`: Pointer to parent vertex (for clustering)
  - `m_surfaceIdx`: Index into the DSU vertex list
- `m_vertexMask`: 8-bit integer indicating which corners are non-empty [S1, unofficial].
- `m_isLeaf`: Boolean flag [G].

**Disjoint Set Union (DSU):**
- Used to merge vertices that are topologically equivalent across different octree levels or adjacent cells [S1, unofficial].
- `getSetLeader(i)`: Returns the representative of the set containing index `i` [G].

### Step-by-Step Method
#### 1. Grid Filling
Populate the uniform grid with material data and Hermite edge intersections [S1, unofficial].
1. **Compute Cell Materials:** Iterate $y, x, z$ from `-m_halfSize` to `m_halfSize`. Compute global position $\mathbf{p} = \text{localToGlobal}(x, y, z)$. Evaluate $v = f(\mathbf{p})$. If $v > 0$, set `m_mat[idx] = Material::Empty`. Else, set `m_mat[idx] = f.material(\mathbf{p}, v)` [S1, unofficial].
2. **Detect Edge Intersections:** For each axis (X, Y, Z), iterate over the relevant range of cells [S1, unofficial].
   - For X-axis: Iterate $y, z$ from `-m_halfSize` to `m_halfSize`, and $x$ from `-m_halfSize` to `m_halfSize - 1` [S1, unofficial].
   - Get values $v_1 = \text{values}[\text{idx}_1]$ and $v_2 = \text{values}[\text{idx}_2]$ [S1, unofficial].
   - If $\text{sign}(v_1) \neq \text{sign}(v_2)$ (where $\text{sign}(v) = (v \le 0.0)$):
     - Compute intersection point $\mathbf{p}_{int}$ along the edge using linear interpolation or root finding: $p_x = \text{solver.findAlongX}(x_0, p_y, p_z, x_1, v_1, v_2, f)$ [S1, unofficial].
     - Compute gradient $\mathbf{n} = \nabla f(\mathbf{p}_{int})$ [S1, unofficial].
     - Compute offset $o = (p_x - x_0) / \text{m\_gridStep}$ [S1, unofficial].
     - Determine material at the solid endpoint [S1, unofficial].
     - Store Hermite data: `m_edgeX.addEdge(x, y, z, \mathbf{n}, o, 0, \text{sign}_1, \text{mat})` [S1, unofficial].
   - Repeat for Y and Z axes using `findAlongY`/`findAlongZ` and respective edge storages [S1, unofficial].

#### 2. Octree Build
Recursively subdivide the grid and construct leaf nodes [S1, unofficial].
1. **Build Node (`buildNode`):**
   - If `size == 1`, call `buildLeaf(node, min_corner)` [S1, unofficial].
   - Else:
     - Call `node->subdivide()` to create 8 children [S1, unofficial].
     - `child_size = size / 2`.
     - For $i$ from 0 to 7:
       - `child_min_corner = min_corner + child_size * kCellCornerOffset[i]` [S1, unofficial].
       - Recursively call `buildNode(node->child(i), child_min_corner, child_size)` [S1, unofficial].

2. **Build Leaf (`buildLeaf`):**
   - Get `corners = args.grid.materialsOfCell(args.grid.pointToIndex(min_corner))` [S1, unofficial].
   - Compute `vertex_mask`: Set bit $i$ if `corners[i] != Material::Empty` [S1, unofficial].
   - Set `node->setCorners(corners)` and `node->setVertexMask(vertex_mask)` [S1, unofficial].
   - Initialize local solvers and accumulators:
     - `solver[4]`: Array of QEF solvers.
     - `filter[4]`: Array of material filters.
     - `avg_normal[4]`: Accumulators for normals.
     - `corner_used[8]`: Boolean array, initialized to false [S1, unofficial].
   - **Process Edges:** Iterate $i$ from 0 to 11 (12 edges) [S1, unofficial].
     - `idx = kMdcEdgeSetIndex[vertex_mask][i]`. If `idx < 0`, continue [S1, unofficial].
     - Get `storage` from `storages[kCellEdgeDirection[i]]` [S1, unofficial].
     - Calculate `edge_pos = min_corner + kCellCornerOffset[kCellEdgeEndpoint[i][0]]` [S1, unofficial].
     - Find edge iterator `iter = storage.findEdge(edge_pos.x, edge_pos.y, edge_pos.z)` [S1, unofficial].
     - Get `point = iter->surfacePoint()` and `normal = iter->surfaceNormal()` [S1, unofficial].
     - **Accumulate QEF:** Call `solver[idx].addPlane(point, normal)` and `avg_normal[idx] += normal` [S1, unofficial].
     - **Accumulate Material:**
       - `mat = iter->solidEndpointMaterial()` [S1, unofficial].
       - Determine `corner_idx`: If `iter->isLesserEndpointSolid()`, `corner_idx = kCellEdgeEndpoint[i][0]`, else `corner_idx = kCellEdgeEndpoint[i][1]` [S1, unofficial].
       - If `!corner_used[corner_idx]`: Call `filter[idx].add(mat)` and set `corner_used[corner_idx] = true` [S1, unofficial].
   - **Solve Vertices:**
     - `surface_cnt = max(idx + 1)` from the loop [S1, unofficial].
     - Resize `node->m_vertices` to `surface_cnt` [S1, unofficial].
     - `lower_bound = min_corner`, `upper_bound = min_corner + size` [S1, unofficial].
     - For $i$ from 0 to `surface_cnt - 1`:
       - `point = solver[i].solve(lower_bound, upper_bound)` [S1, unofficial].
       - Set `node->m_vertices[i].m_position = point` [S1, unofficial].
       - Set `node->m_vertices[i].m_normal = glm::normalize(avg_normal[i])` [S1, unofficial].
       - Set `node->m_vertices[i].m_material = filter[i].select()` [S1, unofficial].
       - Set `node->m_vertices[i].m_error = solver[i].eval(point)` [S1, unofficial].
       - Set `node->m_vertices[i].m_qef = solver[i].state()` [S1, unofficial].

#### 3. Clustering and Mesh Generation
Merge vertices across the octree hierarchy to handle different LOD levels and ensure continuity [S1, unofficial].
1. **Cell Clustering (`clusterCell`):**
   - If `node->isLeaf()`, return [S1, unofficial].
   - Recursively call `clusterCell` on all 8 children with `sub_size = size / 2` and `sub_pos = min_corner + sub_size * kCellCornerOffset[i]` [S1, unofficial].
   - Initialize `DSU dsu` and `VertexArray vertices` [S1, unofficial].
   - Call `callSubClusterFace(0)`, `callSubClusterFace(1)`, `callSubClusterFace(2)` [S1, unofficial].
   - Call `callSubClusterEdge(0)`, `callSubClusterEdge(1)`, `callSubClusterEdge(2)` [S1, unofficial].

2. **Edge/Face Clustering Logic:**
   - In `clusterEdge` and `clusterFace`, iterate children using lookup tables `kEdgeProcChildTable[D]` or `kFaceProcChildTable[D]` [S1, unofficial].
   - If a child `n` is subdivided:
     - Get specific child `sub[i] = n->child(k...[i][1])` and set `all_leaves = false` [S1, unofficial].
   - Else `sub[i] = n` [S1, unofficial].
   - If `all_leaves`: Call `clusterEdgeLeaves<D>(nodes, dsu, vertices)` and return [S1, unofficial].
   - Otherwise: Call `callSubClusterEdge(D)` or `callSubClusterFace(D)` [S1, unofficial].

3. **Vertex Merging in Cell:**
   - After sub-clustering, map DSU sets to new indices [S1, unofficial].
   - Initialize `set_idx` vector of size `dsu.size()` with `kBadIndex` [S1, unofficial].
   - For $i$ from 0 to `dsu.size() - 1`:
     - `leader = dsu.getSetLeader(i)` [S1, unofficial].
     - If `set_idx[leader] == kBadIndex`: Set `set_idx[leader] = new_cnt` and increment `new_cnt` [S1, unofficial].
     - Set `set_idx[i] = set_idx[leader]` [S1, unofficial].
   - Resize `node->m_vertices` to `new_cnt` [S1, unofficial].

4. **Solving Clustered Vertices:**
   - Initialize `solver` vector of size `new_cnt` with copies of `orig_solver` [S1, unofficial].
   - Initialize `filter` and `avg_normal` vectors of size `new_cnt` [S1, unofficial].
   - For each vertex `v` in `vertices`:
     - `idx = set_idx[v->m_surfaceIdx]` [S1, unofficial].
     - Set `v->m_surfaceIdx = kBadIndex` [S1, unofficial].
     - Call `solver[idx].merge(v->m_qef)` [S1, unofficial].
     - `avg_normal[idx] += v->m_normal` [S1, unofficial].
     - `filter[idx].add(v->m_material)` [S1, unofficial].
     - Set `v->m_parent = &node->m_vertices[idx]` [S1, unofficial].

5. **Final Vertex Assignment:**
   - For $i$ from 0 to `new_cnt - 1`:
     - `point = solver[i].solve(lower_bound, upper_bound)` [S1, unofficial].
     - Set `node->m_vertices[i].m_position = point` [S1, unofficial].
     - Set `node->m_vertices[i].m_normal = glm::normalize(avg_normal[i])` [S1, unofficial].
     - Set `node->m_vertices[i].m_material = filter[i].select()` [S1, unofficial].
     - Set `node->m_vertices[i].m_error = solver[i].eval(point)` [S1, unofficial].
     - Set `node->m_vertices[i].m_qef = solver[i].state()` [S1, unofficial].

6. **Contour Generation:**
   - Scale `epsilon` by $1 / (\text{m\_globalScale} \times \text{m\_globalScale})$ to get `scaled_epsilon` [S1, unofficial].
   - Create `Mesh mesh` [S1, unofficial].
   - Call `addVerticesToMesh(&m_root, mesh, scaled_epsilon)` [S1, unofficial].
   - Call `cellProc(&m_root, mesh)` to generate triangles based on corner encodings of leaf nodes [S1, unofficial].
   - Set global position and scale on mesh [S1, unofficial].
   - Return mesh [S1, unofficial].

### Formulas
- **QEF Minimization:** Vertices are placed by minimizing $Q(\mathbf{x}) = \sum_i (\mathbf{n}_i \cdot (\mathbf{x} - \mathbf{p}_i))^2$, the sum of squared distances to nearby tangent planes [S2, unofficial].
- **Frustum Culling Test:** For each bounding sphere of a mesh, test against 6 planes (top, bottom, left, right, near, far) extracted from the camera's projection matrix. The test involves 6 dot products, additions, and comparisons per sphere [S2, unofficial].

### Parameters
- `size`: Grid dimension. Must be $\ge 2$, a power of two, and $\le 1024$ [S1, unofficial].
- `epsilon`: Threshold for contour generation, scaled by global scale [S1, unofficial].

### Edge Cases and Pitfalls
- **LOD Stitching:** Stitching polygons between different levels of detail is difficult and requires handling specific cases with extra triangles to ensure mesh continuity [S2, unofficial].
- **Skirt Recalculation:** Changing the LOD on one chunk can cause tiny changes in the edges of up to six other meshes. To avoid full recalculation, the main mesh is stored separately from the "skirt" (border), which is recalculated only when the chunk or its six relevant neighbors change [S2, unofficial].
- **Frustum Culling False Positives:** False positives (meshes incorrectly culled) are unacceptable as they cause meshes to disappear from the view. False negatives are acceptable [S2, unofficial].

## Subtopics

### [Octree Mesh Construction](10109-octree-mesh-construction.md)
Generates an isotopic triangular mesh by placing vertices at edge midpoints and connecting them into closed chains per cell. It ensures topological correctness regardless of irregular subdivision but requires careful vertex connection. Choose this when strict isotopy is required over adaptive LOD optimization.

## Operating characteristics
- **Time Complexity:** Building the octree is $O(N)$ where $N$ is the number of grid cells. Clustering involves DSU operations which are nearly constant time on average. Recalculating only the skirt is significantly faster than recalculating the whole mesh, minimizing LOD update overhead [S2, unofficial].
- **Memory Complexity:** The uniform grid stores $(size+1)^3$ materials. The octree stores vertices and QEF states. VBO indexing optimization reduces graphics card memory usage, as the index array does not change when Hermite data changes, allowing partial recalculation for small terrain changes [S2, unofficial].
- **Performance:** The method allows loading more terrain before performance hits a bottleneck due to LOD [S2, unofficial]. Frustum culling reduces draw calls by avoiding rendering meshes outside the camera's view [S2, unofficial].
- **Strengths:** Adaptive resolution, efficient LOD updates via skirt separation, VBO indexing benefits, and frustum culling.
- **Limitations:** Complex implementation due to DSU and hierarchical clustering. Stitching between LODs is non-trivial. False positives in culling must be avoided.
- **When to use:** Voxel games or terrain rendering where LOD is critical and the scene changes dynamically.
- **When not to use:** Static scenes where simple dual contouring suffices, or when strict isotopy is required without hierarchical optimization.

## Background
The method originates from the "Isomesh" project by Svenny [S1, unofficial] and was popularized in the context of voxel games by Parker Lawrence's "Voxel Level of Detail" portfolio [S2, unofficial]. It addresses the limitation of standard dual contouring in voxel games, where developers forfeit direct control over LOD. By treating octree branches as leaves at coarser levels, it enables multi-resolution mesh generation [S2, unofficial]. The technique is used in voxel engines to balance visual fidelity and performance by reducing triangle counts for distant objects while maintaining detail near the player [S2, unofficial].

## Sources
[S1] Svenny/isomesh, https://github.com/Svenny/isomesh, fetched 2026-10-27 (unofficial)
[S2] Voxel Level of Detail | Parker Lawrence portfolio, https://legalian.github.io/voxel/2018/03/12/voxel-level-of-detail.html, fetched 2026-10-27 (unofficial)
