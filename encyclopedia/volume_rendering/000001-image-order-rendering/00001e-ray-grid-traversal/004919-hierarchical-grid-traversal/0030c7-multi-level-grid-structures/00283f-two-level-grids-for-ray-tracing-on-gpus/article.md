# Two-Level Grids for Ray Tracing on GPUs

Also called: Nested Grids, Two-Level Grid, Two-Level Grids for Ray Tracing, Two-Level Nested Grid

## Overview
Two-Level Grids for Ray Tracing on GPUs is a fixed-depth hierarchical acceleration structure designed to handle non-uniform primitive distributions more robustly than uniform grids, specifically addressing the "teapot in a stadium problem" where uniform grids fail to eliminate intersection candidates in sparse regions [S1, S2, unofficial]. It consists of a sparse top-level grid where each occupied cell points to a sub-grid (leaf grid) of arbitrary resolution, allowing for variable density adaptation while maintaining a simple traversal logic that treats each leaf as a uniform grid [S1, S2, unofficial]. Unlike other hierarchical methods that may require complex pointer chasing or variable-depth traversal, this method uses a flat, sorted reference array for leaves, enabling parallel construction on GPUs [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   $t$: Array of triangle primitives [S1, S2, unofficial].
*   $b$: Bounding box of the scene [S1, S2, unofficial].
*   $r$: Top-level grid resolution $(r_x, r_y, r_z)$ [S1, S2, unofficial].

**Outputs:**
*   A two-level grid structure comprising:
    1.  **Top-Level Cells Array:** Metadata for each top-level cell [S1, S2, unofficial].
    2.  **Leaf Array:** Start/end indices into the Reference Array for each leaf cell [S1, S2, unofficial].
    3.  **Reference Array:** Contiguous blocks of primitive IDs for each leaf cell [S1, S2, unofficial].

### Data Structures
The structure relies on three main arrays [S1, unofficial]:

1.  **Top-Level Cells Array:**
    *   One entry per top-level cell [S1, S2, unofficial].
    *   Each entry uses two 32-bit values [S1, S2, unofficial]:
        *   **Lower 32 bits:** Index of the first leaf cell in the Leaf Array [S1, S2, unofficial].
        *   **Upper 32 bits:** Lower 24 bits store the cell resolution (limiting resolution to $256^3$), upper 8 bits store flags (e.g., 'is empty', 'has children') [S1, S2, unofficial].

2.  **Leaf Array:**
    *   Stores pairs of integers $(start, end)$ for each leaf cell [S1, S2, unofficial].
    *   $start$: Index into the Reference Array where primitives for this leaf begin [S1, S2, unofficial].
    *   $end$: Index into the Reference Array where primitives for this leaf end (exclusive) [S1, S2, unofficial].
    *   If a leaf is empty, $start = end$ [S1, S2, unofficial].

3.  **Reference Array:**
    *   A single contiguous array storing primitive IDs [S1, S2, unofficial].
    *   Primitives are referenced once for each leaf cell they overlap [S1, S2, unofficial].
    *   References for the same leaf cell are stored contiguously, ordered by the sorted leaf cell index [S1, S2, unofficial].

### Construction Algorithm
The construction is data-parallel and sort-based, following Algorithm 1 from [S1, S2, unofficial].

1.  **Compute Scene Bounds and Top-Level Resolution:**
    *   Compute bounding box $b$ of all primitives $t$ [S1, S2, unofficial].
    *   Determine top-level resolution $r = (r_x, r_y, r_z)$ [S1, S2, unofficial].

2.  **Build Top-Level Uniform Grid:**
    *   Upload triangles $t$ to GPU [S2, unofficial].
    *   Build a temporary uniform grid using the sort-based approach by Kalojanov and Slusallek [KS09] [S1, S2, unofficial].
    *   Determine all triangle-cell overlaps and store as pairs $(CellIndex, PrimitiveID)$ [S1, S2, unofficial].
    *   Sort these pairs by $CellIndex$ [S1, S2, unofficial].
    *   Extract sorted top-level pairs $Atl_p$ [S1, S2, unofficial].
    *   Get number of top-level references $n$ and top-level cell ranges $tlc$ [S1, S2, unofficial].

3.  **Compute Leaf Cell Locations:**
    *   Define grid dimension $G = (r_y, r_z)$ and block size $B = r_x$ [S2, unofficial].
    *   Initialize accumulator array $Acc$ of size $r_x \cdot r_y \cdot r_z + 1$ with zeros [S1, S2, unofficial].
    *   Count leaf cells per top-level cell: $Acc \leftarrow COUNT\_LEAF\_CELLS(b, r, tlc)$ [S1, S2, unofficial].
    *   Perform exclusive scan on $Acc$: $Acc \leftarrow EXCLUSIVE\_SCAN(Acc, r_x \cdot r_y \cdot r_z + 1)$ [S1, S2, unofficial].
    *   Initialize top-level cell ranges with scan results: $tlc \leftarrow INITIALIZE(Acc, tlc)$ [S1, S2, unofficial]. This step maps each top-level cell to the starting index of its leaf cells in the global leaf array [S1, unofficial].

4.  **Compute Reference Array Size:**
    *   Set grid dimension $G = 128$ and block size $B = 256$ [S2, unofficial].
    *   Initialize accumulator array $Arc$ of size $G + 1$ with zeros [S1, S2, unofficial].
    *   Count leaf references per top-level cell: $Arc \leftarrow COUNT\_LEAF\_REFS(t, b, r, n, Atl_p, tlc)$ [S1, S2, unofficial]. This uses a fast conservative triangle-cell intersection test (bounding box only) [S1, S2, unofficial].
    *   Perform exclusive scan on $Arc$: $Arc \leftarrow EXCLUSIVE\_SCAN(Arc, G + 1)$ [S1, S2, unofficial].
    *   Get total size $m \leftarrow Arc[G]$ [S1, S2, unofficial].
    *   Allocate leaf pairs array $Ap$ of size $m$ [S1, S2, unofficial].

5.  **Fill Reference Array:**
    *   Write pairs $(LeafLocation, PrimitiveID)$ to $Ap$ [S1, S2, unofficial].
    *   $LeafLocation$ is the global memory location in the leaf array, computed from the leaf index relative to the top-level cell and the start index of the top-level cell's leaves [S1, S2, unofficial].
    *   Use a more precise triangle-cell intersection test (including plane intersection) when generating these pairs [S1, S2, unofficial].
    *   Invalid intersections are written with a dummy cell index that is discarded during sorting [S1, S2, unofficial].

6.  **Sort Reference Array:**
    *   Sort $Ap$ by $LeafLocation$ [S1, S2, unofficial].
    *   Use an improved radix sort by Billeter et al. [BOA09] with two- and four-way splits, sorting only on the required bits (up to two bits at a time) based on the known maximum key size [S1, S2, unofficial].

7.  **Extract Leaf Cells:**
    *   Extract leaf cell ranges from sorted $Ap$: $leaves \leftarrow EXTRACT\_CELL\_RANGES(Ap, m)$ [S1, S2, unofficial].
    *   Check in parallel for range borders (neighboring pairs with different keys) to determine start and end indices for each leaf cell in the Reference Array [S1, S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_two_level_grid(triangles, scene_bounds, top_level_res):
    # Step 1: Compute bounds and resolution
    b = scene_bounds
    rx, ry, rz = top_level_res

    # Step 2: Build Top-Level Uniform Grid
    # [G] Standard sort-based uniform grid construction (Kalojanov & Slusallek [KS09])
    data = build_temp_uniform_grid(triangles, b, top_level_res)
    atl_p = get_sorted_top_level_pairs(data)
    n = get_number_of_top_level_references(data)
    tlc = get_top_level_cell_ranges(data)

    # Step 3: Compute Leaf Cell Locations
    G = (ry, rz)
    B = rx
    acc_size = rx * ry * rz + 1
    acc = [0] * acc_size
    acc = count_leaf_cells(b, top_level_res, tlc)
    acc = exclusive_scan(acc, acc_size)
    tlc = initialize_leaf_locations(acc, tlc)

    # Step 4: Compute Reference Array Size
    G_ref = 128
    B_ref = 256
    arc_size = G_ref + 1
    arc = [0] * arc_size
    arc = count_leaf_refs(triangles, b, top_level_res, n, atl_p, tlc)
    arc = exclusive_scan(arc, arc_size)
    m = arc[G_ref]
    ap = [None] * m

    # Step 5: Fill Reference Array
    ap = write_pairs(triangles, b, top_level_res, n, atl_p, tlc, arc)

    # Step 6: Sort Reference Array
    ap = radix_sort(ap)

    # Step 7: Extract Leaf Cells
    leaf_array = extract_cell_ranges(ap, m)
    reference_array = ap

    return tlc, leaf_array, reference_array

# Helper definitions
def build_temp_uniform_grid(triangles, bounds, res):
    # [G] Assigns triangles to top-level cells and returns intermediate data structure
    pass

def get_sorted_top_level_pairs(data):
    # [G] Returns list of (cell_index, primitive_id) sorted by cell_index
    pass

def get_number_of_top_level_references(data):
    # [G] Returns length of sorted pairs array
    pass

def get_top_level_cell_ranges(data):
    # [G] Returns start/end indices for each top-level cell in the sorted pairs array
    pass

def count_leaf_cells(bounds, res, tlc):
    # [G] Counts leaf cells per top-level cell based on resolution
    pass

def exclusive_scan(arr, size):
    # [G] Standard inclusive/exclusive prefix sum
    pass

def initialize_leaf_locations(acc, tlc):
    # [G] Updates tlc with scan results to map top-level cells to leaf array offsets
    pass

def count_leaf_refs(triangles, bounds, res, n, atl_p, tlc):
    # [G] Conservative bounding-box overlap count per top-level cell
    pass

def write_pairs(triangles, bounds, res, n, atl_p, tlc, arc):
    # [G] Generates (global_leaf_location, primitive_id) pairs using precise intersection test
    pass

def radix_sort(arr):
    # [G] Multi-pass radix sort on the first element of each pair
    pass

def extract_cell_ranges(sorted_arr, size):
    # [G] Scans sorted array to find boundaries where keys change
    pass
```

### Parameters and Edge Cases
*   **Leaf Resolution Limit:** The 24-bit resolution field limits each top-level cell's leaf grid to a maximum resolution of $256^3$ [S1, S2, unofficial].
*   **GPU Memory Constraints:** The reference array size must be computed conservatively (using bounding box tests) before precise generation to ensure sufficient space, as dynamic allocation is not available on GPUs [S1, S2, unofficial].
*   **Leaf Index Uniqueness:** Leaf indices relative to a top-level cell are not unique across the entire structure [S1, unofficial]. Therefore, the global memory location in the leaf array must be used as the sort key for leaf pairs [S1, unofficial].
*   **Invalid Intersections:** During reference generation, invalid intersections are written with a dummy cell index that is discarded during the sorting stage [S1, S2, unofficial].

## Subtopics

### [Two-Level Grid Construction](5226-two-level-grid-construction.md)
A massively parallel, sort-based algorithm for building the structure, solving the problem of constructing high-quality acceleration structures for non-uniform primitive distributions with linear work complexity. Choose it when dynamic scenes require fast rebuilds without uniform grid sparsity failures.

### [Two-Level Grid Ray Traversal](6252-two-level-grid-ray-traversal.md)
A ray-grid traversal algorithm that modifies the standard DDA to step through top-level cells and then treat each top cell as a uniform grid for leaf traversal, reusing decision variables between levels. Choose it when SIMD-friendly coherence is prioritized over pointer-chasing overhead.

### [Dual-grid Parallel Framework](23331-dual-grid-parallel-framework.md)
A distributed-memory method for evaluating direction-dependent integrals by decoupling ray emission locations from the spatial domain used for accumulation, using a recursively refined contribution grid for ray walking. Choose it when source and contribution domains require independent decomposition for load balancing.

## Operating characteristics
*   **Time Complexity:** Construction is linear with respect to the number of primitives and cells, dominated by the sorting step [S1, unofficial]. Traversal is efficient due to the uniform grid nature of leaf cells [S1, S2, unofficial].
*   **Memory Complexity:** Memory usage is proportional to the number of primitives and leaf cells [S1, S2, unofficial]. The conservative pre-allocation of the reference array may lead to some overallocation [S1, S2, unofficial].
*   **Measured Performance:** On a GTX 470, the implementation traced 24 million primary rays/sec for the Conference scene and 22 million for the Fairy scene [S2, unofficial]. This is inferior to state-of-the-art approaches for static scenes like Aila and Laine [AL09], which reported 142 million and 75 million rays/sec respectively for the same scenes [S2, unofficial].
*   **Strengths:** Handles non-uniform primitive distributions robustly, avoiding the "teapot in a stadium problem" [S1, S2, unofficial]. Efficient parallel construction on GPUs [S1, unofficial].
*   **Limitations:** Inferior traversal performance compared to optimized static scene accelerators [S2, unofficial]. Limited leaf resolution due to 24-bit field [S1, S2, unofficial].
*   **When to Use:** Dynamic scenes or scenes with highly non-uniform primitive distributions where uniform grids perform poorly [S1, S2, unofficial].
*   **When Not to Use:** Static scenes where higher-performance accelerators like BVHs or optimized uniform grids are available [S2, unofficial].

## Background
The two-level grid is a fixed-depth hierarchical acceleration structure for ray tracing dynamic scenes, consisting of a sparse top-level grid where each cell contains a sub-grid (leaf grid) of arbitrary resolution [S1, S2, unofficial]. It handles non-uniform primitive distributions more robustly than uniform grids [S1, S2, unofficial]. The structure is a member of a class of hierarchical grids introduced by Jevans and Wyvill [JW89] [S1, unofficial]. Its application to ray tracing on GPUs was studied by Kalojanov, Billeter, and Slusallek [S1, S2, unofficial]. The construction algorithm builds upon the sort-based uniform grid construction by Kalojanov and Slusallek [KS09] and uses an improved radix sort by Billeter et al. [BOA09] [S1, S2, unofficial].

## Sources
[S1] Two-Level Grids for Ray Tracing on GPUs, https://studylib.net/doc/18458638/two-level-grids-for-ray-tracing-on-gpus, fetched 2026-10-25 (unofficial)
[S2] Two-Level Grids for Ray Tracing on GPUs, https://www.readkong.com/page/two-level-grids-for-ray-tracing-on-gpus-8829848, fetched 2026-10-25 (unofficial)
