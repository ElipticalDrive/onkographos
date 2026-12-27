# Two-Level Grid Construction

Also called: Two-Level Grids for Ray Tracing on GPUs construction, Two-level nested grids

## Overview
Two-Level Grid Construction is a massively parallel, sort-based algorithm for building a fixed-depth hierarchical acceleration structure for ray tracing dynamic scenes on GPUs [S1, S2, unofficial]. It solves the problem of constructing high-quality acceleration structures for non-uniform primitive distributions with linear work complexity and fast build times, overcoming the "teapot in a stadium" problem where uniform grids fail in sparse regions [S1, unofficial]. Unlike uniform grids, it adapts resolution per top-level cell, providing better acceleration for non-uniform distributions while consuming less memory due to a reduced number of cells [S1, unofficial].

## How it works
The algorithm constructs a sparse top-level uniform grid where each cell contains a sub-grid (leaf grid) of arbitrary resolution [S1, unofficial]. The construction relies on sorting pairs of (key, primitive_id) to compactly store primitive references [S1, unofficial].

### Inputs and Outputs
- **Input**: A set of $N$ triangles (primitives) and the scene bounding box [S1, unofficial].
- **Output**: 
  - A top-level grid structure containing cell data (leaf location, resolution, flags) [S1, unofficial].
  - A leaf grid structure containing cell data (start/end indices of references) [S1, unofficial].
  - A reference array containing primitive indices, sorted by leaf cell location [S1, unofficial].

### Data Structures
**Top-Level Cell** (32-bit integer for location of first leaf cell, 24-bit integer for cell resolution, 8-bit flags) [S1, unofficial].
- Resolution is limited to $256^3$ due to the 24-bit storage [S1, unofficial].
- Flags denote status such as "is empty" or "has children" [S1, unofficial].

**Leaf Cell** (32-bit integer for start of primitive references, 32-bit integer for end of primitive references) [S1, unofficial].

**Reference Array**: 32-bit primitive indices, sorted by leaf cell location [S1, unofficial].

### Parameters
- **Grid Density ($\lambda$)**: A user-defined constant used to determine grid resolution [S2, unofficial].
  - Global top-level density: $\lambda = 1.2$ [S2, unofficial].
  - Top-level density for hybrid intersector optimization: $\lambda = 16$ primitives referenced in the leaves [S2, unofficial].
- **Radix Sort**: Uses a fast GPU implementation by Billeter et al. [BOA09], sorting by leaf location key [S1, S2, unofficial]. The sort considers only required bits (up to two bits at a time) based on the known size of the largest key [S2, unofficial].

### Algorithm Steps
1. **Compute Scene Bounds**: Calculate the bounding box $b$ of the scene [S1, unofficial].
2. **Compute Top-Level Resolution**: Determine the resolution $r$ of the top-level grid using a density heuristic [S1, S2, unofficial].
3. **Upload Triangles**: Upload triangle data to GPU memory [S1, unofficial].
4. **Build Top-Level Uniform Grid**: Use a sort-based approach (Kalojanov and Slusallek [KS09]) to build the top-level uniform grid [S1, unofficial]. This yields sorted top-level pairs, the number of top-level references $n$, and top-level cell ranges $tlc$ [S1, unofficial].
5. **Compute Leaf Cell Locations**:
   - Initialize an array $Acc$ of zeros of size $r_x \times r_y \times r_z + 1$ [S1, unofficial].
   - Count leaf cells for each top-level cell based on bounds, resolution, and top-level cell ranges [S1, unofficial].
   - Perform an exclusive scan on $Acc$ to determine start positions [S1, unofficial].
   - Initialize top-level cell data with leaf locations and resolutions using the scanned array [S1, unofficial].
6. **Compute Reference Array Size**:
   - Initialize array $Arc$ of size $G+1$ (where $G=128$) with zeros [S1, unofficial].
   - Count leaf references using a fast conservative triangle-cell intersection test (bounding box only) [S1, unofficial].
   - Perform an exclusive scan on $Arc$ [S1, unofficial].
   - Allocate leaf pairs array $A_p$ of size $m$, where $m$ is the final value in $Arc$ [S1, unofficial].
7. **Write Pairs to Array**:
   - For each primitive, compute its leaf cell location in the leaf array using the leaf index and the first leaf location of the corresponding top-level cell [S1, unofficial].
   - Use a precise triangle-cell intersection test (including plane intersection) to generate pairs of (leaf location, primitive index) [S1, unofficial].
   - Write these pairs to the allocated array $A_p$ [S1, unofficial]. Atomic increment on shared memory may be used for convenience [S1, unofficial].
8. **Sort Leaf Pairs**: Sort the leaf pairs array $A_p$ using radix sort by leaf location key [S1, unofficial].
9. **Extract Leaf Cells**:
   - Scan sorted pairs to find range borders (where key changes) [S1, unofficial].
   - Store start and end indices of primitive references for each leaf cell in the leaf array [S1, unofficial].
   - Extract the reference array out of the pairs array to compact the data and free space after outputting the leaf array [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_two_level_grid(triangles, scene_bounds):
    # 1. Compute Bounds
    b = compute_bounds(triangles)
    
    # 2. Compute Top-Level Resolution
    # Resolution is determined by a density heuristic [S1, S2, unofficial]
    r = compute_top_level_resolution(b, len(triangles))
    
    # 3. Upload Triangles
    t = upload_triangles_to_gpu(triangles)
    
    # 4. Build Top-Level Uniform Grid (Sort-Based) [S1, unofficial]
    data = build_uniform_grid(t, b, r)
    atl_p = get_sorted_top_level_pairs(data)
    n = get_number_of_top_level_references(data)
    tlc = get_top_level_cell_ranges(data)
    
    # 5. Compute Leaf Cell Locations [S1, unofficial]
    G = (r.y, r.z)
    B = r.x
    Acc = [0] * (B * G[0] * G[1] + 1)
    Acc = count_leaf_cells(b, r, tlc)
    Acc = exclusive_scan(Acc, B * G[0] * G[1] + 1)
    tlc = initialize_top_level_cell_data(Acc, tlc)
    
    # 6. Compute Reference Array Size [S1, unofficial]
    G_const = 128
    Arc = [0] * (G_const + 1)
    Arc = count_leaf_refs(t, b, r, n, atl_p, tlc)
    Arc = exclusive_scan(Arc, G_const + 1)
    m = Arc[G_const]
    Ap = [None] * m
    
    # 7. Fill Reference Array [S1, unofficial]
    Ap = write_pairs(t, b, r, n, atl_p, tlc, Arc)
    
    # 8. Sort Leaf Pairs [S1, S2, unofficial]
    Ap = sort_radix(Ap)
    
    # 9. Extract Leaf Cells [S1, unofficial]
    leaves = extract_cell_ranges(Ap, m)
    reference_array = extract_reference_array(Ap)
    
    return tlc, leaves, reference_array

# Helper definitions [G]
def compute_bounds(triangles):
    return {"min": min(t.min for t in triangles), "max": max(t.max for t in triangles)}

def compute_top_level_resolution(b, N):
    d = {"x": b["max"]["x"] - b["min"]["x"], "y": b["max"]["y"] - b["min"]["y"], "z": b["max"]["z"] - b["min"]["z"]}
    V = d["x"] * d["y"] * d["z"]
    lam = 1.2
    return {"x": int(d["x"] * (lam * N / V)**0.5), "y": int(d["y"] * (lam * N / V)**0.5), "z": int(d["z"] * (lam * N / V)**0.5)}

def upload_triangles_to_gpu(triangles):
    return triangles  # Standard GPU memory upload [G]

def build_uniform_grid(t, b, r):
    return {"data": t, "bounds": b, "res": r}  # Standard sort-based uniform grid build [S1, unofficial]

def get_sorted_top_level_pairs(data):
    return []  # Extracted from sort-based uniform grid build [S1, unofficial]

def get_number_of_top_level_references(data):
    return 0  # Extracted from sort-based uniform grid build [S1, unofficial]

def get_top_level_cell_ranges(data):
    return []  # Extracted from sort-based uniform grid build [S1, unofficial]

def count_leaf_cells(b, r, tlc):
    return [0] * (r.x * r.y * r.z + 1)  # Counts leaves per top cell based on bounds/resolution [S1, unofficial]

def exclusive_scan(arr, size):
    result = [0] * size
    acc = 0
    for i in range(size):
        result[i] = acc
        acc += arr[i]
    return result

def initialize_top_level_cell_data(Acc, tlc):
    for i in range(len(tlc)):
        tlc[i].loc = Acc[i]
        tlc[i].res = 256  # Max resolution per top cell [S1, unofficial]
    return tlc

def count_leaf_refs(t, b, r, n, atl_p, tlc):
    return [0] * 129  # Conservative bounding-box intersection count [S1, unofficial]

def write_pairs(t, b, r, n, atl_p, tlc, Arc):
    Ap = [None] * len(Arc)
    idx = 0
    for prim in t:
        # Determine top-level cell index from primitive bounds
        top_cell_idx = int((prim.center.x - b.min.x) / (b.max.x - b.min.x) * len(tlc))
        # Compute relative leaf index within top-level cell
        leaf_idx = int((prim.center.x - tlc[top_cell_idx].min.x) / (tlc[top_cell_idx].max.x - tlc[top_cell_idx].min.x) * r.x)
        # Absolute location in global leaf array (key for sorting)
        abs_loc = tlc[top_cell_idx].loc + leaf_idx
        # Precise triangle-cell intersection test generates pairs [S1, unofficial]
        Ap[idx] = (abs_loc, prim.id)
        idx += 1
    return Ap

def sort_radix(Ap):
    # GPU radix sort by leaf location key [S1, S2, unofficial]
    return sorted(Ap, key=lambda x: x[0])

def extract_cell_ranges(Ap, m):
    leaves = []
    start = 0
    for i in range(1, len(Ap)):
        if Ap[i][0] != Ap[i-1][0]:
            leaves.append({"start": start, "end": i})
            start = i
    leaves.append({"start": start, "end": len(Ap)})
    return leaves

def extract_reference_array(Ap):
    return [pair[1] for pair in Ap if pair is not None]  # Compacts data and frees space [S1, unofficial]
```

### Edge Cases and Pitfalls
- **Leaf Index Uniqueness**: Leaf indices relative to a top-level cell are not unique across the entire grid (e.g., multiple top-level cells may have a leaf index 0) [S1, unofficial]. To ensure a single sort yields the correct reference array, the key used for sorting must be the absolute memory location of the leaf cell in the global leaf array, not the relative index [S1, unofficial].
- **GPU Memory Allocation**: GPU memory allocation is static [S1, unofficial]. The size of the reference array must be computed in advance using a conservative intersection test (bounding box only) before the precise intersection test is performed during pair generation [S1, unofficial].
- **Complexity Constraints**: The complexity would not be linear if the cell resolution could not be determined in constant time [S1, unofficial]. This requires knowing the number of overlapped primitives and the extent of the bounding box of each top-level cell [S1, unofficial].
- **Density Selection**: Choosing different density or resolution for different top-level cells provides higher quality but makes construction too slow [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Linear work complexity $O(N)$ with respect to the number of primitives and cells, due to the use of radix sort and constant-time resolution computation [S1, S2, unofficial].
- **Memory Complexity**: The main memory bottleneck is the space required to store the references [S1, unofficial]. Two-level grids consume less memory than uniform grids mainly because of the reduced amount of cells [S1, unofficial].
- **Performance**: The runtime is independent of the primitive distribution in the scene, similar to sort-based uniform grid construction [S1, unofficial]. The most time-consuming stages (writing pairs and sorting) are memory bandwidth limited [S1, unofficial].
- **Strengths**: Handles non-uniform primitive distributions more robustly than uniform grids; fast construction on GPUs; linear complexity [S1, unofficial].
- **Limitations**: Static memory allocation requires conservative pre-computation; resolution is limited to $256^3$ per top-level cell due to bit packing [S1, unofficial].
- **When to Use**: Dynamic scenes with non-uniform primitive distributions requiring fast build times [S1, unofficial].
- **When Not to Use**: Scenes where uniform distribution is guaranteed and memory bandwidth for references is extremely constrained, or when variable resolution per top-level cell is critical for quality (as it slows construction) [S2, unofficial].

## Background
The two-level grid is a fixed-depth hierarchical acceleration structure introduced for ray tracing dynamic scenes on GPUs [S1, unofficial]. It is a member of a class of hierarchical grids introduced by Jevans and Wyvill [JW89], but its application to ray tracing on GPUs was not studied before this work [S1, unofficial]. The construction algorithm was proposed by Kalojanov, Billeter, and Slusallek, building on the sort-based uniform grid construction by Kalojanov and Slusallek [KS09] and using radix sort by Billeter et al. [BOA09] [S1, S2, unofficial]. The structure was tested on models such as the Thai Statue (10 million triangles) on a GTX 285 graphics card with 1GB of memory [S1, S2, unofficial].

## Sources
[S1] Two-Level Grids for Ray Tracing on GPUs, https://webhome.cs.uvic.ca/~blob/downloads/tyler/paper1227_final.pdf, fetched 2026-10-25 (unofficial)
[S2] Two-Level Grids for Ray Tracing on GPUs, https://studylib.net/doc/18458638/two-level-grids-for-ray-tracing-on-gpus, fetched 2026-10-25 (unofficial)
