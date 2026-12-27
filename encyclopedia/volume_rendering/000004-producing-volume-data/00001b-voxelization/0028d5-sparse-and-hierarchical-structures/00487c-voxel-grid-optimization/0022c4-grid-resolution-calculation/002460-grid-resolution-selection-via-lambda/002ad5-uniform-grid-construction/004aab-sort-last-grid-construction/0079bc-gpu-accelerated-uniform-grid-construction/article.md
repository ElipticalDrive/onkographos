# GPU-Accelerated Uniform Grid Construction

Also called: PUC, Parallel Uniform Grid Construction

## Overview
A data-parallel algorithm for rapidly rebuilding Uniform Grids on GPUs for dynamic scenes [S1, unofficial]. It solves the problem of concurrent memory writes and buffer overlaps by computing buffer sizes beforehand, avoiding serialization [S1, unofficial]. It trades off ray-traversal performance for faster structure rebuild times compared to hierarchical structures like BVH or kd-trees [S1, unofficial].

## How it works
**Inputs:** Scene primitives, scene bounding box, and grid resolution parameters [S1, unofficial].
**Outputs:** Grid data (contiguous primitive lists) and an index array mapping cell IDs to list start positions [S1, unofficial].

**Data Structures:**
1. **Grid Data:** A contiguous array of `(cell ID, primitive ID)` pairs [S1, unofficial].
2. **Index Array:** An array where `Index[cell_id]` stores the starting offset in the Grid Data array for that cell's primitive list [S1, unofficial].

**Steps:**
1. **Pass 1 (Compute Overlaps):** Each thread, assigned to a single primitive, computes all grid cells that the primitive overlaps [S1, unofficial]. The thread writes these overlaps as contiguous `(cell ID, primitive ID)` pairs into a temporary buffer [S1, unofficial]. This results in pairs sorted by primitive ID, avoiding concurrent writes to the same memory location [S1, unofficial].
2. **Pass 2 (Sort):** Perform a key-value sort on the temporary buffer [S1, unofficial]. The key is the `cell ID`, and the value is the `primitive ID` [S1, unofficial]. This reorders the pairs so that all pairs with the same `cell ID` are contiguous [S1, unofficial].
3. **Pass 3 (Count Primitives per Cell):** Compute the number of primitives contained by each cell in parallel [S1, unofficial].
4. **Pass 4 (Compute Indices):** Perform a parallel-prefix-sum (scan) operation on the cell counts computed in Pass 3 [S1, unofficial]. The result generates the start indices for each cell's buffer in the final Grid Data array [S1, unofficial]. `Index[cell_id]` is the sum of counts of all preceding cells [S1, unofficial].
5. **Pass 5 (Write Final Data):** Using the computed indices, scatter the sorted `(cell ID, primitive ID)` pairs from Pass 2 into the final Grid Data array at the correct offsets [S1, unofficial]. This step relies on the pre-computed indices to avoid overlap [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_uniform_grid(primitives, grid_bounds, k):
    # Compute grid dimensions from resolution formula [S1, unofficial]
    P = len(primitives)
    V = grid_bounds.volume
    dx, dy, dz = grid_bounds.diagonal
    Nx = int(round(dx * (k * P / V) ** (1/3)))
    Ny = int(round(dy * (k * P / V) ** (1/3)))
    Nz = int(round(dz * (k * P / V) ** (1/3)))
    num_cells = Nx * Ny * Nz

    # Pass 1: Compute overlaps and write pairs sorted by primitive ID
    temp_buffer = []
    for prim_id, prim in enumerate(primitives):
        # [G] Standard AABB-to-grid cell overlap computation
        cells = compute_overlapping_cells(prim, grid_bounds, Nx, Ny, Nz)
        for cell_id in cells:
            temp_buffer.append((cell_id, prim_id))

    # Pass 2: Sort by cell ID
    temp_buffer.sort(key=lambda pair: pair[0])

    # Pass 3: Count primitives per cell
    cell_counts = [0] * num_cells
    for cell_id, _ in temp_buffer:
        cell_counts[cell_id] += 1

    # Pass 4: Compute indices via parallel-prefix-sum (scan)
    indices = [0] * num_cells
    current_offset = 0
    for i in range(num_cells):
        indices[i] = current_offset
        current_offset += cell_counts[i]

    # Pass 5: Write final data using computed indices
    final_grid_data = [None] * len(temp_buffer)
    scatter_offsets = indices[:]
    for cell_id, prim_id in temp_buffer:
        final_grid_data[scatter_offsets[cell_id]] = (cell_id, prim_id)
        scatter_offsets[cell_id] += 1

    return final_grid_data, indices

def compute_overlapping_cells(prim, grid_bounds, Nx, Ny, Nz):
    # [G] Standard axis-aligned bounding box to uniform grid cell mapping
    min_x, min_y, min_z = prim.min_corner
    max_x, max_y, max_z = prim.max_corner
    cell_min_x = int((min_x - grid_bounds.origin.x) / grid_bounds.cell_size.x)
    cell_max_x = int((max_x - grid_bounds.origin.x) / grid_bounds.cell_size.x)
    cell_min_y = int((min_y - grid_bounds.origin.y) / grid_bounds.cell_size.y)
    cell_max_y = int((max_y - grid_bounds.origin.y) / grid_bounds.cell_size.y)
    cell_min_z = int((min_z - grid_bounds.origin.z) / grid_bounds.cell_size.z)
    cell_max_z = int((max_z - grid_bounds.origin.z) / grid_bounds.cell_size.z)
    # Clamp to grid bounds
    cell_min_x = max(0, min(cell_min_x, Nx - 1))
    cell_max_x = max(0, min(cell_max_x, Nx - 1))
    cell_min_y = max(0, min(cell_min_y, Ny - 1))
    cell_max_y = max(0, min(cell_max_y, Ny - 1))
    cell_min_z = max(0, min(cell_min_z, Nz - 1))
    cell_max_z = max(0, min(cell_max_z, Nz - 1))
    cells = []
    for z in range(cell_min_z, cell_max_z + 1):
        for y in range(cell_min_y, cell_max_y + 1):
            for x in range(cell_min_x, cell_max_x + 1):
                cells.append(z * Nx * Ny + y * Nx + x)
    return cells
```

**Grid Resolution Formula:**
The grid resolution is determined by [S1, unofficial]:

$$N_x = d_x \sqrt[3]{\frac{kP}{V}}$$
$$N_y = d_y \sqrt[3]{\frac{kP}{V}}$$
$$N_z = d_z \sqrt[3]{\frac{kP}{V}}$$

Where:
* $N_x, N_y, N_z$: Number of grid cells in each dimension [S1, unofficial].
* $P$: Total number of primitives in the scene [S1, unofficial].
* $V$: Total volume of the grid [S1, unofficial].
* $d_x, d_y, d_z$: Components of the diagonal of the grid bounding box [S1, unofficial].
* $k$: User-defined constant to determine grid density (sparse or dense) [S1, unofficial].

**Parameters:**
* $k$: User-defined constant. Typical values are not specified in the sources [S1, unofficial].

**Pitfalls:**
* **Concurrent Writes:** If multiple threads write to the same memory position, performance degrades due to serialization [S1, unofficial]. Avoided by writing to separate positions initially (sorted by primitive ID) [S1, unofficial].
* **Buffer Overlap:** Consecutive buffers must not overlap [S1, unofficial]. Avoided by computing all buffer sizes beforehand via a scan operation, reserving sufficient memory space for each buffer [S1, unofficial].

## Operating characteristics
* **Time Complexity:** Not given in the sources [S1, unofficial].
* **Memory Complexity:** Requires storage for the grid data (proportional to the number of overlaps) and the index array (proportional to the number of cells) [S1, unofficial].
* **Strengths:** Scalable with scene size; achieves faster rebuild times than state-of-the-art CPU implementations [S1, unofficial].
* **Limitations:** Ray-traversal performance is lower than hierarchical structures like BVH or kd-trees due to the simpler uniform grid structure [S1, unofficial].
* **When to use:** Dynamic scenes requiring frequent grid rebuilds; interactive visualization with shadows and reflections [S1, unofficial].
* **When not to use:** Not given in the sources [S1, unofficial].

## Background
Originated by Paulo Ivson, Leonardo Duarte, and Waldemar Celes from PUC-Rio [S1, unofficial]. The paper "GPU-Accelerated Uniform Grid Construction for Ray Tracing Dynamic Scenes" describes the technique [S1, unofficial]. It addresses the need for efficient acceleration structure rebuilding in dynamic scenes on GPUs, contrasting with hierarchical approaches that are efficient for traversal but complex to construct [S1, unofficial].

## Sources
[S1] GPU-Accelerated Uniform Grid Construction for Ray ..., https://bib-di.inf.puc-rio.br/ftp/pub/docs/techreports/09_14_ivson.pdf, fetched 2026-10-25 (unofficial)
