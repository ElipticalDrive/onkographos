# Two-Level Grids for Ray Tracing on GPUs

Also called: Nested Grids, Two-Level Grid, Two-Level Grids for Ray Tracing, Two-Level Nested Grid

## Overview
Two-Level Grids for Ray Tracing on GPUs is a fixed-depth hierarchical acceleration structure designed to handle non-uniform primitive distributions more robustly than uniform grids, specifically addressing the "teapot in a stadium problem" where uniform grids fail to eliminate intersection candidates in sparse regions [S1, S2, unofficial]. It consists of a sparse top-level grid where each occupied cell contains a sub-grid (leaf grid) of arbitrary resolution, allowing for variable resolution adaptation per top-level cell while consuming less memory than a single high-resolution uniform grid [S1, unofficial]. Unlike building each top-level cell independently, it uses a single sort to construct the entire leaf level [S1, unofficial].

## How it works
**Inputs:** Triangle mesh primitives $t$, scene bounding box $b$, top-level resolution $r$ [S1, S2, unofficial].
**Outputs:** Reference Array, Leaf Array, Top-Level Cells Array [S1, S2, unofficial].

### Data Structures
The structure uses three main arrays [S1, S2, unofficial]:

1. **Top-Level Cells Array:** One entry per top-level cell [S1, S2, unofficial]. Each entry is a 64-bit value composed of:
   * Bits 0–31: 32-bit integer storing the index of the first leaf cell in the Leaf Array [S2, unofficial].
   * Bits 32–55: 24-bit integer storing the resolution of the sub-grid (limiting sub-grid resolution to $256^3$) [S2, unofficial].
   * Bits 56–63: 8-bit flags (e.g., 'is empty', 'has children') [S1, S2, unofficial].
2. **Leaf Array:** Stores start and end indices into the Reference Array for each leaf cell. Each entry is a pair of 32-bit integers `[start, end)` [S1, S2, unofficial].
3. **Reference Array:** A single flat array storing pairs of `(leaf_cell_index, primitive_reference)`. Each primitive is referenced as many times as the number of leaf cells it overlaps. References to primitives intersecting the same leaf cell are stored contiguously [S1, S2, unofficial].

### Construction Algorithm
The construction is data-parallel and sort-based [S1, S2, unofficial].

1. **Compute Bounds and Resolution:**
   * Compute the bounding box of all primitives: $b \leftarrow \text{COMPUTE BOUNDS}(t)$ [S2, unofficial].
   * Compute the top-level grid resolution: $r \leftarrow \text{COMPUTE TOP LEVEL RESOLUTION}(b)$ [S1, S2, unofficial].
   * Upload triangle data to GPU memory: $t \leftarrow \text{UPLOAD TRIANGLES}(t)$ [S2, unofficial].

2. **Build Top-Level Grid:**
   * Build a temporary uniform grid for top-level initialization: $\text{data} \leftarrow \text{BUILD UNIFORM GRID}(t, b, r)$ [S1, S2, unofficial]. This uses the sort-based approach by Kalojanov and Slusallek [KS09] to determine triangle-cell overlaps [S1, unofficial].
   * Get sorted top-level pairs (cell index, primitive ID): $\text{Atl}_p \leftarrow \text{GET SORTED TOP-LEVEL PAIRS}(\text{data})$ [S1, S2, unofficial].
   * Get the number of top-level references: $n \leftarrow \text{GET NUMBER OF TOP-LEVEL REFERENCES}(\text{data})$ [S1, S2, unofficial].
   * Get top-level cell ranges: $\text{tlc} \leftarrow \text{GET TOP-LEVEL CELL RANGES}(\text{data})$ [S1, S2, unofficial].

3. **Compute Leaf Cell Locations:**
   * Define grid dimensions $G_{\text{leaf}} = (r_y, r_z)$ and block size $B = r_x$ [S2, unofficial].
   * Initialize an accumulator array $\text{Acc}$ of size $r_x \cdot r_y \cdot r_z + 1$ with zeros [S1, S2, unofficial].
   * Count leaf cells per top-level cell: $\text{Acc} \leftarrow \text{COUNT LEAF CELLS}(b, r, \text{tlc})$ [S1, S2, unofficial].
   * Perform exclusive scan on $\text{Acc}$: $\text{Acc} \leftarrow \text{EXCLUSIVE SCAN}(\text{Acc}, r_x \cdot r_y \cdot r_z + 1)$ [S1, S2, unofficial].
   * Initialize top-level cell ranges with scan results: $\text{tlc} \leftarrow \text{INITIALIZE}(\text{Acc}, \text{tlc})$ [S1, S2, unofficial]. This sets the location of the first leaf cell for each top-level cell [S1, S2, unofficial].

4. **Compute Reference Array Size:**
   * Initialize an accumulator array $\text{Arc}$ of size $G_{\text{ref}}+1$ (where $G_{\text{ref}}=128$) with zeros [S2, unofficial].
   * Count leaf references per top-level cell: $\text{Arc} \leftarrow \text{COUNT LEAF REFS}(t, b, r, n, \text{Atl}_p, \text{tlc})$ [S1, S2, unofficial]. This uses a fast conservative triangle-cell intersection test (bounding box only) [S1, unofficial].
   * Perform exclusive scan on $\text{Arc}$: $\text{Arc} \leftarrow \text{EXCLUSIVE SCAN}(\text{Arc}, G_{\text{ref}}+1)$ [S1, S2, unofficial].
   * Get total size $m \leftarrow \text{Arc}[G_{\text{ref}}]$ [S1, S2, unofficial].
   * Allocate leaf pairs array $\text{Ap}$ of size $m$ [S1, S2, unofficial].

5. **Fill and Sort Reference Array:**
   * Write pairs $(\text{Leaf Location}, \text{Prim ID})$ to $\text{Ap}$: $\text{Ap} \leftarrow \text{WRITE PAIRS}(t, b, r, n, \text{Atl}_p, \text{tlc}, \text{Arc})$ [S1, S2, unofficial].
     * The leaf location is computed from the leaf index and the location of the first leaf for the corresponding top-level cell [S1, unofficial].
     * Uses a more precise intersection test (including plane intersection) when generating pairs [S1, unofficial].
     * Invalid intersections are written with a dummy cell index that is discarded during sorting [S1, unofficial].
   * Sort $\text{Ap}$: $\text{Ap} \leftarrow \text{SORT}(\text{Ap})$ [S1, S2, unofficial].
     * Uses an improved radix sort by Billeter et al. [BOA09] with two- and four-way splits [S1, unofficial].
     * Sorts only on the required bits (up to two bits at a time) based on the known maximum key size [S1, unofficial].

6. **Extract Leaf Cells:**
   * Extract leaf cell ranges from sorted $\text{Ap}$: $\text{leaves} \leftarrow \text{EXTRACT CELL RANGES}(\text{Ap}, m)$ [S1, S2, unofficial].
   * Check in parallel for range borders (neighboring pairs with different keys) to determine start and end indices for the Leaf Array [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_two_level_grid(triangles, scene_bounds):
    # 1. Initialization
    b = compute_bounds(triangles)  # Compute bounding box of all primitives [S2, unofficial]
    r = compute_top_level_resolution(b)  # Compute top-level grid resolution [S1, S2, unofficial]
    t = upload_to_gpu(triangles)  # Upload triangle data to GPU memory [S2, unofficial]
    
    # 2. Top-Level Grid Construction
    data = build_uniform_grid(t, b, r)  # Build temporary uniform grid using sort-based approach [S1, S2, unofficial]
    atl_p = get_sorted_top_level_pairs(data)  # Get sorted pairs of (top_cell_index, primitive_id) [S1, S2, unofficial]
    n = get_number_of_top_level_references(data)  # Get number of top-level references [S1, S2, unofficial]
    tlc = get_top_level_cell_ranges(data)  # Get top-level cell ranges [S1, S2, unofficial]
    
    # 3. Compute Leaf Cell Locations
    G_leaf = (r.y, r.z)
    B = r.x
    acc = [0] * (r.x * r.y * r.z + 1)  # Initialize accumulator array with zeros [S1, S2, unofficial]
    acc = count_leaf_cells(b, r, tlc)  # Count how many leaf cells each top-level cell contains [S1, S2, unofficial]
    acc = exclusive_scan(acc, r.x * r.y * r.z + 1)  # Exclusive scan to get start indices [S1, S2, unofficial]
    tlc = initialize_leaf_locations(acc, tlc)  # Update top-level cell ranges with leaf locations [S1, S2, unofficial]
    
    # 4. Compute Reference Array Size
    G_ref = 128
    arc = [0] * (G_ref + 1)  # Initialize accumulator array of size G_ref+1 with zeros [S2, unofficial]
    arc = count_leaf_refs(t, b, r, n, atl_p, tlc)  # Count references per top-level cell using conservative test [S1, S2, unofficial]
    arc = exclusive_scan(arc, G_ref + 1)  # Exclusive scan to get total size [S1, S2, unofficial]
    m = arc[G_ref]  # Get total size [S1, S2, unofficial]
    ap = [None] * m  # Allocate reference array [S1, S2, unofficial]
    
    # 5. Fill Reference Array
    # Write (global_leaf_index, primitive_id) pairs using precise intersection test [S1, unofficial]
    ap = write_pairs(t, b, r, n, atl_p, tlc, arc)
    
    # 6. Sort and Extract
    ap = radix_sort(ap)  # Sort by global_leaf_index using improved radix sort [S1, unofficial]
    leaves = extract_cell_ranges(ap, m)  # Extract start/end indices for leaf array [S1, S2, unofficial]
    
    return ap, leaves, tlc

# Helper functions (definitions not provided in the sources)
def compute_bounds(triangles): pass  # Not given in the sources.
def compute_top_level_resolution(b): pass  # Not given in the sources.
def upload_to_gpu(triangles): pass  # Not given in the sources.
def build_uniform_grid(t, b, r): pass  # Not given in the sources.
def get_sorted_top_level_pairs(data): pass  # Not given in the sources.
def get_number_of_top_level_references(data): pass  # Not given in the sources.
def get_top_level_cell_ranges(data): pass  # Not given in the sources.
def count_leaf_cells(b, r, tlc): pass  # Not given in the sources.
def exclusive_scan(arr, size): pass  # Not given in the sources.
def initialize_leaf_locations(acc, tlc): pass  # Not given in the sources.
def count_leaf_refs(t, b, r, n, atl_p, tlc): pass  # Not given in the sources.
def write_pairs(t, b, r, n, atl_p, tlc, arc): pass  # Not given in the sources.
def radix_sort(arr): pass  # Not given in the sources.
def extract_cell_ranges(ap, m): pass  # Not given in the sources.
```

### Edge Cases and Pitfalls
* **GPU Memory Constraints:** Dynamic memory allocation is not supported on the target GPUs. The size of the reference array must be computed conservatively (using bounding box tests) before precise generation to ensure sufficient space [S1, unofficial].
* **Leaf Index Uniqueness:** Leaf indices relative to a top-level cell are not unique across the entire structure (e.g., multiple top-level cells may have a leaf index 0). Therefore, the global memory location in the leaf array must be used as the sort key for leaf pairs, not the local leaf index [S1, unofficial].
* **Resolution Limit:** The 24-bit resolution field limits the sub-grid resolution to $256^3$. This is an implementation-specific limitation [S1, S2, unofficial].

## Subtopics

### [Two-Level Grid Construction](5226-two-level-grid-construction.md)
A massively parallel, sort-based algorithm for building the structure. It solves the problem of constructing high-quality acceleration structures for non-uniform primitive distributions with linear work complexity. It sets itself apart by using a single sort for the entire leaf level, overcoming the "teapot in a stadium" problem.

### [Two-Level Grid Ray Traversal](6252-two-level-grid-ray-traversal.md)
A ray-grid traversal algorithm that modifies the standard DDA to step through top-level cells and then treat each top cell as a uniform grid for leaf traversal. It sets itself apart by reusing decision variables between levels to minimize computational overhead and maintaining SIMD-friendly coherence.

### [Dual-grid Parallel Framework](23331-dual-grid-parallel-framework.md)
A distributed-memory method for evaluating direction-dependent integrals. It sets itself apart by decoupling ray emission locations from the spatial domain used for accumulation, allowing independent decomposition of source and contribution domains.

## Operating characteristics
* **Time Complexity:** Construction has linear work complexity with respect to the number of primitives and cells, dominated by the sorting step [S1, unofficial].
* **Memory Complexity:** Memory usage is proportional to the number of primitives and the number of leaf cells. It consumes less memory than a single high-resolution uniform grid for non-uniform scenes [S1, unofficial].
* **Performance:** On a GTX 470, the implementation traced 24 million primary rays/sec for the Conference scene and 22 million for the Fairy scene [S2, unofficial]. This is inferior to state-of-the-art approaches for static scenes (e.g., Aila and Laine [AL09]), which reported 142 million and 75 million rays/sec respectively on the same hardware [S2, unofficial].
* **Strengths:** Handles non-uniform primitive distributions robustly; efficient construction on GPUs using sort-based methods; reduced memory footprint compared to uniform grids for sparse scenes [S1, S2, unofficial].
* **Limitations:** Inferior traversal performance compared to optimized static scene structures (like BVHs); resolution limited to $256^3$ per sub-grid due to bit-packing; requires conservative pre-allocation of memory [S1, S2, unofficial].
* **When to use:** Dynamic scenes where fast construction is critical and primitive distribution is non-uniform [S1, S2, unofficial].
* **When not to use:** Static scenes where maximum traversal performance is required and construction time is less critical [S1, S2, unofficial].

## Background
The two-level grid was introduced by Kalojanov, Billeter, and Slusallek in 2010 [S1, S2, unofficial]. It is a member of the class of hierarchical grids introduced by Jevans and Wyvill [JW89] [S1, unofficial]. The application of this specific structure to ray tracing on GPUs was not studied before this work [S1, unofficial]. The construction algorithm generalizes the sort-based uniform grid construction proposed by Kalojanov and Slusallek [KS09] and uses an improved radix sort by Billeter et al. [BOA09] [S1, S2, unofficial].

## Sources
[S1] Two-Level Grids for Ray Tracing on GPUs, https://studylib.net/doc/18458638/two-level-grids-for-ray-tracing-on-gpus, fetched 2026-10-25 (unofficial)
[S2] Two-Level Grids for Ray Tracing on GPUs, https://www.readkong.com/page/two-level-grids-for-ray-tracing-on-gpus-8829848, fetched 2026-10-25 (unofficial)
