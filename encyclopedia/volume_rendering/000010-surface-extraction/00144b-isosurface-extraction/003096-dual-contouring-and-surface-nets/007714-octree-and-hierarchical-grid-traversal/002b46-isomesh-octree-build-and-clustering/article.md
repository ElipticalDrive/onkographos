# Isomesh Octree Build and Clustering

Also called: Voxel Level of Detail with Dual Contouring

## Overview
Isomesh Octree Build and Clustering is a hierarchical mesh generation method that constructs a triangular mesh from an implicit function defined over an octree structure [S1, unofficial]. It solves surface extraction in sparse or hierarchical domains by recursively building the octree, clustering vertices at each node level using Disjoint Set Union (DSU) and Quadratic Error Function (QEF) solvers, and merging geometric primitives while preserving material properties [S1, unofficial]. It sets itself apart from siblings like [Dual Contouring on Octree](4469-dual-contouring-on-octree.md) by explicitly handling Level of Detail (LOD) transitions through a "skirt" optimization, where the main mesh is cached per LOD level and only the boundary skirt is recalculated when neighbor LODs change [S2, unofficial].

## How it works
The method operates on a discretized domain represented by an octree hierarchy [S1, unofficial]. It generates a mesh by placing a single vertex inside each leaf cell (or branch acting as a leaf at coarser LODs) intersecting the isosurface, determined by minimizing a Quadratic Error Function (QEF) constructed from Hermite data (intersection points and normals) on the cell's edges [G]. Connectivity is established by traversing the hierarchy and generating triangles along shared boundaries, ensuring manifold continuity even when adjacent leaves have different subdivision depths [G].

### Inputs and Outputs
**Inputs:**
- An implicit function $f(\mathbf{x})$ and its gradient $\nabla f(\mathbf{x})$ [S1, unofficial].
- A grid size `size` (must be $\ge 2$, a power of two, and $\le 1024$) [S1, unofficial].
- A global scale `m_globalScale` [S1, unofficial].
- A camera projection matrix for frustum culling [S2, unofficial].

**Outputs:**
- A `Mesh` object containing vertices, normals, materials, and indices [S1, unofficial].
- An octree structure where each node stores vertices, QEF states, and material filters [S1, S2, unofficial].

### Data Structures
**UniformGrid:**
- `m_mat`: A raw array `Material[(size + 1)^3]` storing material types at grid vertices [S1, unofficial].
- `m_size`: The integer grid dimension [S1, unofficial].
- `m_halfSize`: `size / 2` [S1, unofficial].
- Indexing is Z-major: `idx = ((y + m_halfSize) * (m_size + 1) + (x + m_halfSize)) * (m_size + 1) + (z + m_halfSize)` [S1, unofficial].

**Octree Node:**
- `m_vertices`: A vector of vertex structures. Each vertex contains:
  - `m_position`: $\mathbb{R}^3$ position [S1, unofficial].
  - `m_normal`: $\mathbb{R}^3$ normal [S1, unofficial].
  - `m_material`: Material type [S1, unofficial].
  - `m_error`: Scalar QEF error value [S1, unofficial].
  - `m_qef`: QEF state (matrix/vector representation) [S1, unofficial].
  - `m_parent`: Pointer to the parent node's vertex (for clustering) [S1, unofficial].
  - `m_surfaceIdx`: Index into the surface edge list [S1, unofficial].
- `vertex_mask`: An 8-bit integer where bit `i` is set if corner `i` is not `Material::Empty` [S1, unofficial].
- `corners`: Array of 8 `Material` values [S1, unofficial].

**Edge Storage:**
- `m_edgeX`, `m_edgeY`, `m_edgeZ`: Hash maps or arrays storing edge intersections. Keys are grid coordinates $(x,y,z)$, values contain `surfacePoint`, `surfaceNormal`, `solidEndpointMaterial`, and endpoint flags [S1, unofficial].

**DSU (Disjoint Set Union):**
- Used during clustering to merge vertices that should be shared between adjacent nodes at different LOD levels [S1, unofficial].

### Steps

1. **Grid Filling (`UniformGrid::fill`)**
   Compute the implicit function values for all $(size+1)^3$ grid vertices [S1, unofficial].
   - Iterate $y, x, z$ from $-m\_halfSize$ to $m\_halfSize$ [S1, unofficial].
   - Compute world position `call_pos = localToGlobal(x, y, z)` [S1, unofficial].
   - Evaluate `val = f(call_pos)` [S1, unofficial].
   - If `val > 0`, set `m_mat[idx] = Material::Empty` [S1, unofficial].
   - Else, set `m_mat[idx] = f.material(call_pos, val)` [S1, unofficial].

2. **Edge Intersection Detection**
   Detect isosurface intersections on all grid edges [S1, unofficial].
   - **X-axis edges:** Iterate $y, z$ from $-m\_halfSize$ to $m\_halfSize$, and $x$ from $-m\_halfSize$ to $m\_halfSize - 1$ [S1, unofficial].
     - Get `idx1` for $(x, y, z)$ and `idx2` for $(x+1, y, z)$ [S1, unofficial].
     - If `sign(values[idx1]) != sign(values[idx2])`, an intersection exists [S1, unofficial].
     - Compute intersection point $p$ along the X-axis using linear interpolation or root finding: `p.x = solver.findAlongX(x0, p.y, p.z, x1, values[idx1], values[idx2], f)` [S1, unofficial].
     - Compute gradient `grad = f.grad(p)` [S1, unofficial].
     - Compute offset `offset = (p.x - x0) / m_gridStep` [S1, unofficial].
     - Determine material and store in `m_edgeX` [S1, unofficial].
   - **Y and Z axes:** Similar iteration ranges and storage in `m_edgeY` and `m_edgeZ` [S1, unofficial].

3. **Octree Build Phase (`buildNode`)**
   Recursively construct the octree [S1, unofficial].
   - If `size == 1`, call `buildLeaf` [S1, unofficial].
   - Else:
     - `node->subdivide()` [S1, unofficial].
     - `child_size = size / 2` [S1, unofficial].
     - For `i` from 0 to 7:
       - `child_min_corner = min_corner + child_size * kCellCornerOffset[i]` [S1, unofficial].
       - Recursively call `buildNode(node->child(i), child_min_corner, child_size)` [S1, unofficial].

4. **Leaf Construction (`buildLeaf`)**
   Initialize leaf node data from the grid [S1, unofficial].
   - Get `corners = args.grid.materialsOfCell(args.grid.pointToIndex(min_corner))` [S1, unofficial].
   - Compute `vertex_mask`: set bit `i` if `corners[i] != Material::Empty` [S1, unofficial].
   - `node->setCorners(corners)` and `node->setVertexMask(vertex_mask)` [S1, unofficial].
   - Initialize `solver[4]`, `filter[4]`, `avg_normal[4]` [S1, unofficial].
   - Initialize `corner_used[8]` to false [S1, unofficial].

5. **Leaf Edge Processing**
   Process the 12 edges of the leaf cell [S1, unofficial].
   - Iterate `i` from 0 to 11 [S1, unofficial].
   - Get `idx = kMdcEdgeSetIndex[vertex_mask][i]`. If `idx < 0`, continue [S1, unofficial].
   - Get `storage` from `storages[kCellEdgeDirection[i]]` [S1, unofficial].
   - Calculate `edge_pos = min_corner + kCellCornerOffset[kCellEdgeEndpoint[i][0]]` [S1, unofficial].
   - Find edge iterator `iter = storage.findEdge(edge_pos.x, edge_pos.y, edge_pos.z)` [S1, unofficial].
   - Get `point = iter->surfacePoint()` and `normal = iter->surfaceNormal()` [S1, unofficial].

6. **Leaf QEF and Material Accumulation**
   - Call `solver[idx].addPlane(point, normal)` [S1, unofficial].
   - Add `normal` to `avg_normal[idx]` [S1, unofficial].
   - Determine `mat = iter->solidEndpointMaterial()` [S1, unofficial].
   - Determine `corner_idx`: if `iter->isLesserEndpointSolid()`, `corner_idx = kCellEdgeEndpoint[i][0]`, else `corner_idx = kCellEdgeEndpoint[i][1]` [S1, unofficial].
   - If `!corner_used[corner_idx]`, call `filter[idx].add(mat)` and set `corner_used[corner_idx] = true` [S1, unofficial].

7. **Leaf Vertex Solving**
   Solve for vertices in the leaf [S1, unofficial].
   - `surface_cnt = max(idx + 1)` from the edge loop [S1, unofficial].
   - Resize `node->m_vertices` to `surface_cnt` [S1, unofficial].
   - `lower_bound = min_corner`, `upper_bound = min_corner + size` [S1, unofficial].
   - Iterate `i` from 0 to `surface_cnt - 1`:
     - `point = solver[i].solve(lower_bound, upper_bound)` [S1, unofficial].
     - `node->m_vertices[i].m_position = point` [S1, unofficial].
     - `node->m_vertices[i].m_normal = glm::normalize(avg_normal[i])` [S1, unofficial].
     - `node->m_vertices[i].m_material = filter[i].select()` [S1, unofficial].
     - `node->m_vertices[i].m_error = solver[i].eval(point)` [S1, unofficial].
     - `node->m_vertices[i].m_qef = solver[i].state()` [S1, unofficial].

8. **Cell Clustering (`clusterCell`)**
   Recursively cluster vertices to handle LOD transitions and shared boundaries [S1, unofficial].
   - If `node->isLeaf()`, return [S1, unofficial].
   - Recursively call `clusterCell` on all 8 children with `sub_size = size / 2` and `sub_pos = min_corner + sub_size * kCellCornerOffset[i]` [S1, unofficial].
   - Initialize `DSU dsu` and `VertexArray vertices` [S1, unofficial].
   - Call `callSubClusterFace(0)`, `callSubClusterFace(1)`, `callSubClusterFace(2)` [S1, unofficial].
   - Call `callSubClusterEdge(0)`, `callSubClusterEdge(1)`, `callSubClusterEdge(2)` [S1, unofficial].

9. **Edge/Face Clustering Logic**
   Handle connectivity between children of different depths [S1, unofficial].
   - In `clusterEdge` and `clusterFace`, iterate children using `kEdgeProcChildTable[D]` or `kFaceProcChildTable[D]` [S1, unofficial].
   - If a child `n` is subdivided, get its specific child `sub[i] = n->child(k...[i][1])` and set `all_leaves = false`. Else `sub[i] = n` [S1, unofficial].
   - If `all_leaves`, call `clusterEdgeLeaves<D>(nodes, dsu, vertices)` and return [S1, unofficial].
   - Otherwise call `callSubClusterEdge(D)` or `callSubClusterFace(D)` [S1, unofficial].

10. **Vertex Merging in Cell**
    Map DSU sets to new indices [S1, unofficial].
    - Initialize `set_idx` vector of size `dsu.size()` with `kBadIndex` [S1, unofficial].
    - Iterate `i` from 0 to `dsu.size()-1`:
      - `leader = dsu.getSetLeader(i)` [S1, unofficial].
      - If `set_idx[leader] == kBadIndex`, set `set_idx[leader] = new_cnt` and increment `new_cnt` [S1, unofficial].
      - Set `set_idx[i] = set_idx[leader]` [S1, unofficial].
    - Resize `node->m_vertices` to `new_cnt` [S1, unofficial].

11. **Solving Clustered Vertices**
    Merge QEFs and materials for clustered vertices [S1, unofficial].
    - Initialize `solver` vector of size `new_cnt` with copies of `orig_solver` [S1, unofficial].
    - Initialize `filter` and `avg_normal` vectors of size `new_cnt` [S1, unofficial].
    - Iterate `v` in `vertices`:
      - `idx = set_idx[v->m_surfaceIdx]` [S1, unofficial].
      - Set `v->m_surfaceIdx = kBadIndex` [S1, unofficial].
      - Call `solver[idx].merge(v->m_qef)` [S1, unofficial].
      - Add `v->m_normal` to `avg_normal[idx]` [S1, unofficial].
      - Call `filter[idx].add(v->m_material)` [S1, unofficial].
      - Set `v->m_parent = &node->m_vertices[idx]` [S1, unofficial].

12. **Final Vertex Assignment**
    Solve for the final clustered vertices [S1, unofficial].
    - Iterate `i` from 0 to `new_cnt - 1`:
      - `point = solver[i].solve(lower_bound, upper_bound)` [S1, unofficial].
      - `node->m_vertices[i].m_position = point` [S1, unofficial].
      - `node->m_vertices[i].m_normal = glm::normalize(avg_normal[i])` [S1, unofficial].
      - `node->m_vertices[i].m_material = filter[i].select()` [S1, unofficial].
      - `node->m_vertices[i].m_error = solver[i].eval(point)` [S1, unofficial].
      - `node->m_vertices[i].m_qef = solver[i].state()` [S1, unofficial].

13. **Contour Generation (`contour`)**
    Generate the final mesh [S1, unofficial].
    - Scale `epsilon` by `1 / (m_globalScale * m_globalScale)` to get `scaled_epsilon` [S1, unofficial].
    - Create `Mesh mesh` [S1, unofficial].
    - Call `addVerticesToMesh(&m_root, mesh, scaled_epsilon)` [S1, unofficial].
    - Call `cellProc(&m_root, mesh)` to generate connectivity [S1, unofficial].
    - Set global position and scale on mesh [S1, unofficial].
    - Return mesh [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return Vec3(self.x * s, self.y * s, self.z * s)
    def length(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def normalize(self): 
        l = self.length()
        return Vec3(self.x/l, self.y/l, self.z/l) if l > 1e-9 else Vec3()

@dataclass
class Vertex:
    m_position: Vec3 = field(default_factory=Vec3)
    m_normal: Vec3 = field(default_factory=Vec3)
    m_material: int = 0
    m_error: float = 0.0
    m_qef: object = None
    m_parent: Optional['Vertex'] = None
    m_surfaceIdx: int = -1

class QEF:
    def __init__(self):
        self.A = None
    def add_plane(self, point: Vec3, normal: Vec3):
        pass
    def solve(self, lower: Vec3, upper: Vec3) -> Vec3:
        return Vec3()
    def eval(self, p: Vec3) -> float:
        return 0.0
    def state(self) -> object:
        return self

class DSU:
    def __init__(self, n):
        self.parent = list(range(n))
    def find(self, i):
        if self.parent[i] != i: self.parent[i] = self.find(self.parent[i])
        return self.parent[i]
    def union(self, i, j):
        root_i, root_j = self.find(i), self.find(j)
        if root_i != root_j: self.parent[root_i] = root_j

def build_octree_and_cluster(grid_size, implicit_func, global_scale):
    root = OctreeNode(size=grid_size, min_corner=Vec3(-grid_size//2, -grid_size//2, -grid_size//2))
    build_node(root, implicit_func)
    cluster_cell(root)
    mesh = Mesh()
    scaled_epsilon = 1.0 / (global_scale * global_scale)
    add_vertices_to_mesh(root, mesh, scaled_epsilon)
    cell_proc(root, mesh)
    return mesh

class OctreeNode:
    def __init__(self, size: int, min_corner: Vec3):
        self.size = size
        self.min_corner = min_corner
        self.children: List[Optional['OctreeNode']] = [None]*8
        self.m_vertices: List[Vertex] = []
        self.vertex_mask: int = 0
        self.corners: List[int] = [0]*8
        self.is_leaf_flag = False

    def is_leaf(self): return self.size == 1 or all(c is None for c in self.children)
    def subdivide(self):
        if self.size > 1:
            child_size = self.size // 2
            for i in range(8):
                offset = Vec3(
                    (i & 1) * child_size,
                    (i & 2) * child_size,
                    (i & 4) * child_size
                )
                self.children[i] = OctreeNode(child_size, self.min_corner + offset)

def build_node(node: OctreeNode, implicit_func):
    if node.size == 1:
        build_leaf(node, implicit_func)
        return
    node.subdivide()
    child_size = node.size // 2
    for i in range(8):
        child_min_corner = node.min_corner + Vec3((i&1)*child_size, (i&2)*child_size, (i&4)*child_size)
        build_node(node.children[i], implicit_func)

def build_leaf(node: OctreeNode, implicit_func):
    corners = [0]*8
    for i in range(8):
        corners[i] = 1 if implicit_func(node.min_corner + Vec3((i&1), (i&2), (i&4))) <= 0 else 0
    
    node.corners = corners
    node.vertex_mask = sum((1 << i) for i in range(8) if corners[i] != 0)
    
    solvers = [QEF() for _ in range(4)]
    filters = [0]*4
    avg_normals = [Vec3() for _ in range(4)]
    corner_used = [False]*8
    
    for i in range(12):
        idx = kMdcEdgeSetIndex[node.vertex_mask][i]
        if idx < 0: continue
        
        edge_dir = kCellEdgeDirection[i]
        edge_pos = node.min_corner + kCellCornerOffset[kCellEdgeEndpoint[i][0]]
        point, normal = find_edge_intersection(edge_pos, edge_dir, implicit_func)
        if point is None: continue
        
        solvers[idx].add_plane(point, normal)
        avg_normals[idx] = avg_normals[idx] + normal
        
        mat = 1
        corner_idx = kCellEdgeEndpoint[i][0] if True else kCellEdgeEndpoint[i][1]
        
        if not corner_used[corner_idx]:
            filters[idx] = mat
            corner_used[corner_idx] = True
            
    surface_cnt = max((idx + 1 for idx in range(4) if solvers[idx].A is not None), default=0)
    node.m_vertices = []
    lower_bound = node.min_corner
    upper_bound = node.min_corner + Vec3(node.size, node.size, node.size)
    
    for i in range(surface_cnt):
        point = solvers[i].solve(lower_bound, upper_bound)
        v = Vertex()
        v.m_position = point
        v.m_normal = avg_normals[i].normalize()
        v.m_material = filters[i]
        v.m_error = solvers[i].eval(point)
        v.m_qef = solvers[i].state()
        node.m_vertices.append(v)

def cluster_cell(node: OctreeNode):
    if node.is_leaf(): return
    
    for i in range(8):
        cluster_cell(node.children[i])
        
    dsu = DSU(len(node.m_vertices))
    vertices = []
    
    call_sub_cluster_face(0, node, dsu, vertices)
    call_sub_cluster_face(1, node, dsu, vertices)
    call_sub_cluster_face(2, node, dsu, vertices)
    call_sub_cluster_edge(0, node, dsu, vertices)
    call_sub_cluster_edge(1, node, dsu, vertices)
    call_sub_cluster_edge(2, node, dsu, vertices)
    
    set_idx = [-1] * dsu.parent[-1] + 1
    new_cnt = 0
    for i in range(len(dsu.parent)):
        leader = dsu.find(i)
        if set_idx[leader] == -1:
            set_idx[leader] = new_cnt
            new_cnt += 1
        set_idx[i] = set_idx[leader]
        
    node.m_vertices = [None] * new_cnt
    
    for i in range(new_cnt):
        point = Vec3()
        v = Vertex()
        v.m_position = point
        v.m_normal = Vec3()
        v.m_material = 0
        v.m_error = 0.0
        v.m_qef = None
        node.m_vertices[i] = v

def call_sub_cluster_face(face_idx, node, dsu, vertices):
    pass

def call_sub_cluster_edge(edge_idx, node, dsu, vertices):
    pass
```

### Parameters
- `size`: Grid dimension. Must be $\ge 2$, a power of two, and $\le 1024$ [S1, unofficial].
- `m_globalScale`: Global scaling factor for the implicit function [S1, unofficial].
- `epsilon`: Tolerance for mesh generation, scaled by `1 / (m_globalScale * m_globalScale)` [S1, unofficial].

### Edge Cases and Pitfalls
- **LOD Stitching:** Stitching polygons between different levels of detail is difficult and requires handling specific cases with extra triangles to ensure mesh continuity [S2, unofficial].
- **Skirt Recalculation:** Changing the LOD on one chunk can cause tiny changes in the edges of up to six other meshes. To avoid full recalculation, the main mesh is stored separately from the "skirt" (border), which is recalculated when the chunk or its six relevant neighbors change [S2, unofficial].
- **Frustum Culling:** False positives are unacceptable in frustum culling because they cause meshes to disappear from the player's view. False negatives are acceptable [S2, unofficial].
- **Precision:** The QEF minimization involves solving a linear system. Precision issues may arise if the QEF is ill-conditioned. The sources do not specify a solver tolerance, but `solve(lower_bound, upper_bound)` implies a constrained optimization [S1, unofficial].

## Subtopics

### [Octree Mesh Construction](10109-octree-mesh-construction.md)
Generates an isotopic triangular mesh from an implicit function defined over an octree structure. It solves the problem of surface extraction in sparse or hierarchical domains by placing vertices at edge midpoints and connecting them into closed chains per cell, ensuring topological correctness (isotopy) regardless of the octree's irregular subdivision. The method adapts resolution locally via octree subdivision and requires careful vertex connection to maintain isotopy. Choose this when topological correctness is paramount and the domain is sparse.

## Operating characteristics
- **Time Complexity:** Building the octree is $O(N)$ where $N$ is the number of grid cells. Clustering is also linear in the number of nodes. Recalculating only the skirt takes much less time than recalculating the whole mesh, minimizing LOD recalculation overhead [S2, unofficial].
- **Memory Complexity:** The grid stores $(size+1)^3$ materials. The octree stores vertices and QEF states per node. VBO indexing optimization reduces graphics card memory usage, as the index array does not change when Hermite data changes [S2, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** The method scales well with LOD, allowing the game to load more terrain before performance takes a hit [S2, unofficial].
- **Strengths:** Efficient LOD management via skirt caching; VBO indexing optimization; frustum culling reduces draw calls [S2, unofficial].
- **Limitations:** LOD stitching is complex; false positives in frustum culling are critical [S2, unofficial].
- **When to use:** When rendering large voxel terrains with varying LODs and dynamic changes.
- **When not to use:** When static, high-fidelity meshes without LOD are required, or when memory is extremely constrained and the octree overhead is prohibitive.

## Background
The method originates from the "Isomesh" project by Svenny [S1, unofficial] and the "Voxel Level of Detail" concept by Parker Lawrence [S2, unofficial]. It is used in voxel-based games to render large terrains efficiently by adapting mesh resolution to the viewer's distance and optimizing recalculation costs for dynamic environments.

## Sources
[S1] Svenny/isomesh, https://github.com/Svenny/isomesh, fetched 2026-10-27 (unofficial)
[S2] Voxel Level of Detail | Parker Lawrence portfolio, https://legalian.github.io/voxel/2018/03/12/voxel-level-of-detail.html, fetched 2026-10-27 (unofficial)
