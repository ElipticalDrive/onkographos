# Adaptive Voxelization of Unstructured Grids

Also called: Geresim, Geresim-Spike, Hierarchical 3D Texture Mapping for Unstructured Grids, Hierarchical 3D Voxelization, Octree-based Voxelization, Spike

## Overview
Adaptive Voxelization of Unstructured Grids converts large, out-of-core unstructured grids (tetrahedral or hexahedral meshes) into a hierarchical 3D texture (voxel octree) to enable interactive volume rendering on standard PC hardware [S2]. Unlike uniform grid approaches that suffer from undersampling or excessive memory consumption, this method partitions model space using an adaptive octree to preserve data at higher resolutions only where needed [S2]. It leverages 3D texture mapping acceleration and differs from multi-triangulation approaches by relying on structured grid hierarchies [S1, unofficial][S2].

## How it works
The method consists of a CPU-based preprocessing stage to build the octree and a GPU-based rendering stage [S1, unofficial][S2].

### Inputs and Outputs
*   **Input:** Unstructured grid (tetrahedral or hexahedral) or structured grid [S2]. For hexahedral inputs, cells are sliced into 5 tetrahedra [S2].
*   **Output:** A voxel octree where each node contains a texture brick (scalar field/gradient texture and stencil texture) [S2].

### Data Structures

**Tetrahedron File Format**
Flat, unindexed binary file. Each tetrahedron is stored as 56 bytes:
*   4 vertices.
*   Each vertex: 3 × 32-bit float (x, y, z) + 1 × 16-bit float (scalar value) [S2].

**Octree Node Structure**
*   **Spatial Extent:** Bounding box of the node [S2].
*   **Texture Brick:** Fixed resolution $r$ (e.g., $4 \times 4$ in 2D examples, general $r$ in 3D) [S2].
    *   **Usable Domain:** Texture coordinates from $1/(2r)$ to $(2r-1)/(2r)$ [S2].
    *   **Overlap:** Neighboring bricks share 1 texel of overlap to ensure continuity [S2].
    *   **Content:** Scalar field/gradient texture and a 1-bit-per-voxel stencil texture (0 for null, 1 for data) [S2].

**Cell Index Texture (Geresim-Spike variant)**
*   **Format:** `R32UI` 3D texture [S1, unofficial].
*   **Content:** Stores the index of the unstructured cell corresponding to each voxel in a coarse grid [S1, unofficial].

### Algorithm Steps

#### 1. Tetrahedralization (Preprocess Stage 1)
If the input is a structured grid (e.g., hexahedral), convert it to tetrahedra [S2].
*   For convex hexahedral cells, slice off tetrahedra from corners until one remains, or use a template to break each cell into 5 tetrahedra [S2].
*   Write tetrahedra to a flat, unindexed file [S2].

#### 2. Octree Construction (Preprocess Stage 2)
Top-down recursive construction. The function `Process(Node N, Tetrahedra File FN)` operates as follows [S2]:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Helper definitions for self-contained pseudocode
class Node:
    def __init__(self, idx, extent): self.idx, self.extent = idx, extent

class TetFile:
    def __init__(self): self.data = []
    def write_extent(self, ext): pass
    def write(self, tet): self.data.append(tet)
    def read_all(self): return self.data
    def close(self): self.data = []

def intersects_box_tet(box, tet):
    # Separating Axis Theorem: test 25 axes (3 box face normals, 4 tet face normals, 18 edge cross products)
    # Return True if overlap found, False if separated on any axis
    pass

def sample_leaf_voxels(node, tet_file):
    # Voxel-order resampling: load tets, interpolate scalar values into regular grid
    pass

def convolve_3d(data, kernel):
    # Standard 3D convolution operation
    pass

def normalize_3d(data):
    # Standard normalization operation
    pass

def write_to_file(path, data):
    # Standard file I/O operation
    pass

def Process(node, tet_file):
    extent = node.extent
    children = [Node(i, extent) for i in range(8)]
    child_files = [TetFile() for _ in range(8)]
    for child, f in zip(children, child_files):
        f.write_extent(child.extent)
        
    node.recursion_needed = False
    
    for tet in tet_file.read_all():
        for i, child in enumerate(children):
            if intersects_box_tet(child.extent, tet):
                child_files[i].write(tet)
                if tet.needs_resolution > node.resolution:
                    node.recursion_needed = True
                    
    if not node.recursion_needed:
        for f in child_files: f.close()
        node.voxel_grid = sample_leaf_voxels(node, tet_file)
    else:
        tet_file.close()
        for i, child in enumerate(children):
            child.voxel_grid = Process(child, child_files[i])
            
    return node.voxel_grid
```

**Tetrahedron-Cell Overlap Test**
To determine if a tetrahedron intersects a node's bounding box, extend the Separating Axis Theorem [S2]. Test 25 axes:
1.  3 axes orthogonal to cell faces.
2.  4 axes orthogonal to tetrahedron faces.
3.  18 cross products of cell edges (3) and tetrahedron edges (6) [S2].
Exit early if any axis proves no overlap [S2].

**Termination Criteria**
Recursion stops when scalar-field homogeneity or tetrahedra size thresholds are reached [S2]. A zero-error threshold ensures no two vertices lie in the same voxel, but degenerate (nearly flat) tetrahedra are excluded from this computation to remain feasible [S2].

#### 3. Node Sampling (Preprocess Stage 3)
For leaf nodes, resample tetrahedra into a regular grid of voxels [S2].
*   Use a voxel-order algorithm [S2].

#### 4. Node Filtering (Preprocess Stage 4)
Bottom-up, level-by-level filtering to produce voxel grids for interior nodes from their children [S2]. Two stages [S2]:

**Stage 1: Merge Children**
*   Apply a 3x3 box filter (or Gaussian) to merge 8 children into the parent [S2].
*   **Border Continuity:** Load 7 adjacent nodes (in 2D quadtree analogy) or 26 neighbors (in 3D) to maintain overlapping borders [S2]. If a neighbor does not exist at the same level, load a special null data node [S2].
*   **Internal Border Fix:** If only a portion of a node's octants subdivides, copy border data from existing siblings into the node being merged to prevent discontinuities at internal child boundaries [S2].

**Stage 2: Compute Gradients**
*   Apply a gradient filter kernel [S2].
*   Use central difference for interior voxels; forward/backward difference at boundaries [S2].
*   Normalize the output [S2].

**Pseudocode for Filtering** [S2]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def Filter(node, stage):
    B = []
    O = []
    
    if stage == "MERGE_CHILDREN":
        for child in node.children:
            B.append(child.data)
            for neighbor in child.adjacent_nodes:
                B.append(neighbor.data)
        K = [[1/9 for _ in range(3)] for _ in range(3)] # 3x3 box filter
    else: # COMPUTE_GRADIENT
        B.append(node.data)
        for neighbor in node.neighbors_26:
            B.append(neighbor.data)
        K = [[-1, 0, 1]] # Central difference kernel representation
        
    O = convolve_3d(B, K)
    O = normalize_3d(O)
    write_to_file(node.output_filename, O)
    del B, O
```

#### 5. Padding and Stencil (Preprocess Stage 5)
To prevent striping artifacts at data boundaries [S2]:
1.  **Stencil:** Create a 1-bit-per-voxel texture (0 for null, 1 for data) [S2].
2.  **Padding:** Extend discontinuity outward from real data by one texel by replicating boundary data [S2].
3.  **Stencil Growth:** At boundaries, grow the texture by averaging neighboring non-null voxels [S2].
4.  **Rendering:** Use a 3D stencil test to clip the replicated data so it is never rendered, but is used for linear interpolation near boundaries [S2].

#### 6. Rendering (Geresim-Spike Variant)
For the specific Geresim-Spike implementation [S1, unofficial]:
1.  **Coarse Grid:** CPU precomputes an $8^3$ coarse grid mapping tiles to cell AABBs [S1, unofficial].
2.  **Cell Index Texture:** For each $32^3$ voxel, perform linear inverse-trilinear interpolation at the cell center to find local coordinates $(u,v,w)$ [S1, unofficial]. Store cell indices in an `R32UI` 3D texture [S1, unofficial].
3.  **GPU Fragment Shader:**
    *   Ray-march through the 3D texture of cell indices [S1, unofficial].
    *   Sample per-cell 8-corner data from a 2D `RGBA32F` texture [S1, unofficial].
    *   Compute trilinear scalar value and analytic gradient [S1, unofficial].
    *   Use the analytic gradient as a pseudo-normal for Blinn-Phong shading [S1, unofficial].
    *   Composite results front-to-back [S1, unofficial].
    *   Cell-by-cell look is achieved because the trilinear gradient is constant within a cell but discontinuous at cell faces [S1, unofficial].

### Parameters
*   **Coarse Grid Resolution:** $8^3$ (Geresim-Spike) [S1, unofficial].
*   **Voxel Sampling Resolution:** $32^3$ per tile (Geresim-Spike) [S1, unofficial].
*   **Brick Resolution:** Fixed resolution $r$ (e.g., 4 in 2D examples) [S2].
*   **Target Frame Rate:** User-specified, typically >10 fps [S2].

### Edge Cases and Pitfalls
*   **Micro-cells:** Cell-by-cell look yields ~35% voxel coverage in Geresim-Spike; the rest are micro-cells too small to hit the grid or fall on boundaries where linear approximation fails [S1, unofficial].
*   **Degenerate Tetrahedra:** Nearly flat tetrahedra are excluded from the zero-error constraint to ensure feasibility [S2].
*   **Striping Artifacts:** Naïve filling of non-data voxels with zero-scalar data causes discontinuities. Linear interpolation displays this as striping along the model boundary. Solved by padding and stenciling [S2].
*   **Internal Border Discontinuity:** In adaptive sparse octrees, merging children can create incorrect borders if children lack neighbors at their depth. Fixed by copying border from existing siblings [S2].

## Subtopics

### [Octree-based Regular Grid Hierarchy](7295-octree-based-regular-grid-hierarchy.md)
Converts unstructured grids into a hierarchy of regular grids stored in an octree for texture-based LOD rendering. Solves memory consumption by managing resampling out-of-core. Chosen when structured grid hierarchies are preferred over multi-triangulation.

## Operating characteristics
*   **Time Complexity:** Preprocessing is top-down recursive with bottom-up filtering [S2]. Rendering is interactive, dependent on frame rate management [S2].
*   **Memory Complexity:** Out-of-core processing [S2]. RAM usage is low (< 5 MB for tested datasets) despite handling data larger than main memory (up to 9 GB voxel data) [S2].
*   **Performance:** Interactive rates >10 fps for datasets ranging from 1,700 to 6,000,000 tetrahedra on standard PC hardware (NVIDIA Geforce4, OpenGL 3D texturing) [S2].
*   **Strengths:** Handles large out-of-core datasets; leverages standard 3D texture hardware; adaptive resolution preserves quality where needed [S2].
*   **Limitations:** Requires preprocessing; striping artifacts if padding/stenciling is omitted; discontinuities at internal borders if not handled correctly [S2].

## Background
Originated in the early 2000s for interactive visualization of large unstructured grids [S2]. The method was implemented on Windows PCs using NVIDIA Geforce4 accelerators [S2]. It builds upon the texture octree data structure from [LaMar et al. 1999] and differs from [Weiler et al. 2000] by using a hierarchical arrangement of constant-resolution bricks rather than a uniform grid of multi-resolution bricks [S2].

## Sources
[S1] Amory0709/geresim-spike, https://github.com/Amory0709/geresim-spike, fetched 2026-10-27 (unofficial)
[S2] Interactive Visualization of Unstructured Grids Using Hierarchical 3D Texture Mapping, https://web.eecs.umich.edu/~jjcorso/pubs/leven02unstructgrid.pdf, fetched 2026-10-27
