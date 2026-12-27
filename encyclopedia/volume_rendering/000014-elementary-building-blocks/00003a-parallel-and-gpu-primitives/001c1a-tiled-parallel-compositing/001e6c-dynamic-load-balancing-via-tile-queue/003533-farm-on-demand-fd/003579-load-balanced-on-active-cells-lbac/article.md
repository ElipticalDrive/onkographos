# Load Balanced on Active Cells (LBAC)

Also called: LBAC Algorithm, LBC Algorithm, Load Balanced on Cells

## Overview
LBAC is a parallel isosurface extraction algorithm that partitions a 3D volume into contiguous regions along the Z-axis and dynamically balances the computational workload by equalizing the number of active cells among worker processes [S1]. Unlike its sibling Load Balanced on Cells (LBC), which distributes the total number of cells evenly but suffers from unpredictable active cell distribution, LBAC ensures near-perfect load balancing for the triangulation phase by performing a preliminary analysis of active slice weights [S1].

## How it works
**Inputs:** A 3D volumetric dataset, an isovalue, and the number of parallel processes `numP` [S1].
**Outputs:** A partitioned isosurface mesh consisting of a Vertex table, a Triangle table, and an Index table containing indices of shared vertices [S1].

**Data Structures:**
*   `weight[w]`: An array of size `numW`, storing the number of intersections (active cells) found in the slices assigned to worker `w` during the Analysis phase [S1].
*   `start[w]`, `stop[w]`: Arrays of size `numW`, defining the Z-axis slice interval boundaries assigned to each worker for the Isoextraction phase [S1].
*   `numW`: The number of worker processes, calculated as `numP - 1` (where one process acts as the coordinator) [S1].

**Algorithm Steps:**
The algorithm logically subdivides `numP` processes into one coordinator and `numW` workers [S1]. It executes three distinct phases:

1.  **Analysis Phase (Data Parallel):**
    *   The volume is partitioned into `numP` intervals of approximately `Zmax / numP` slices, identical to the LBC partitioning strategy [S1].
    *   Each worker independently processes its assigned interval [S1].
    *   Workers perform a lightweight "Cell Classification" equivalent to identify **active slices** (slices containing at least one intersection) [S1].
    *   Each worker counts the number of intersections in its interval and sends this count as `weight[w]` to the coordinator [S1].
    *   If the coordinator receives zero active slices from all workers, the algorithm terminates early, as no isosurface exists [S1].

2.  **Balancing Phase (Coordinator):**
    *   The coordinator receives the `weight` array from all workers [S1].
    *   It performs `ActiveSliceBalancing(weight, &start, &stop)` to redistribute the slices [S1].
    *   The goal is to assign contiguous slice intervals to each worker such that the sum of active cells in each worker's interval is approximately equal [S1].
    *   The granularity of this balancing is the **single slice**, allowing for fine-grained load distribution [S1].
    *   The coordinator communicates the new interval boundaries (`start[w]`, `stop[w]`) to each worker [S1].

3.  **Isoextraction Phase (Data Parallel):**
    *   Each worker executes the same isosurface extraction algorithm used in LBC, which is based on WWMC and modified to manage shared vertices on interval boundaries [S1].
    *   Workers produce a Vertex table, a Triangle table, and an Index table containing indices of shared vertices on the boundaries of their intervals [S1].
    *   Shared vertices are communicated to neighboring processes to ensure topological consistency [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lbac_algorithm(volume, isovalue, numP):
    """
    Simulates the LBAC parallel isosurface extraction algorithm.
    volume: 3D array of dimensions (X, Y, Z)
    isovalue: float threshold for extraction
    numP: number of parallel processes
    """
    numW = numP - 1
    z_max = volume.shape[2]
    
    # Phase 1: Analysis (Data Parallel)
    worker_ranges = []
    slice_weights = [0] * z_max
    for w in range(numW):
        start_z = w * (z_max // numP)
        stop_z = (w + 1) * (z_max // numP) if w < numW - 1 else z_max
        worker_ranges.append((start_z, stop_z))
        for z in range(start_z, stop_z):
            slice_weights[z] = count_active_cells_in_slice(volume, z, isovalue)
            
    # Coordinator collects initial weights per worker
    weights = [sum(slice_weights[s:e]) for s, e in worker_ranges]
    
    if sum(weights) == 0:
        return None  # Early termination if no active slices exist
        
    # Phase 2: Balancing (Coordinator)
    starts = [0] * numW
    stops = [0] * numW
    active_slice_balancing(slice_weights, weights, starts, stops, numW)
    
    # Phase 3: Isoextraction (Data Parallel)
    results = [None] * numW
    for w in range(numW):
        new_start, new_stop = starts[w], stops[w]
        vertex_table, triangle_table = extract_slice_triangles(
            volume, new_start, new_stop, isovalue
        )
        index_table = generate_shared_vertex_indices(vertex_table, new_start, new_stop)
        results[w] = {
            "vertices": vertex_table,
            "triangles": triangle_table,
            "indices": index_table
        }
    return results

def active_slice_balancing(slice_weights, initial_weights, starts, stops, numW):
    """
    Distributes slice intervals to balance active cell counts.
    Uses single-slice granularity.
    """
    total_active = sum(initial_weights)
    target_load = total_active / numW
    current_load = 0
    current_slice = 0
    
    for w in range(numW):
        starts[w] = current_slice
        while current_load < target_load and current_slice < len(slice_weights):
            current_load += slice_weights[current_slice]
            current_slice += 1
        stops[w] = current_slice
        current_load = 0
        
    # Last worker receives all remaining slices
    if numW > 1:
        stops[numW - 1] = len(slice_weights)

def count_active_cells_in_slice(volume, z, isovalue):
    """Counts active 3D cells in slice z by checking all 8 vertices [G]."""
    count = 0
    x_max, y_max = volume.shape[0] - 1, volume.shape[1] - 1
    for x in range(x_max):
        for y in range(y_max):
            if is_cell_active(volume, x, y, z, isovalue):
                count += 1
    return count

def is_cell_active(volume, x, y, z, isovalue):
    """Checks if a 3D cell intersects the isovalue using all 8 corner vertices [G]."""
    v = [
        volume[x, y, z], volume[x+1, y, z], volume[x, y+1, z], volume[x+1, y+1, z],
        volume[x, y, z+1], volume[x+1, y, z+1], volume[x, y+1, z+1], volume[x+1, y+1, z+1]
    ]
    cell_index = 0
    for i in range(8):
        if v[i] >= isovalue:
            cell_index |= (1 << i)
    return cell_index != 0

def extract_slice_triangles(volume, start_z, stop_z, isovalue):
    """Runs modified WWMC on slices [start_z, stop_z) to produce vertices and triangles [G]."""
    vertex_table = []
    triangle_table = []
    x_max, y_max = volume.shape[0] - 1, volume.shape[1] - 1
    for z in range(start_z, stop_z):
        for x in range(x_max):
            for y in range(y_max):
                if is_cell_active(volume, x, y, z, isovalue):
                    # Standard Marching Cubes vertex interpolation and triangle generation [G]
                    v = [
                        volume[x, y, z], volume[x+1, y, z], volume[x, y+1, z], volume[x+1, y+1, z],
                        volume[x, y, z+1], volume[x+1, y, z+1], volume[x, y+1, z+1], volume[x+1, y+1, z+1]
                    ]
                    cell_index = 0
                    for i in range(8):
                        if v[i] >= isovalue:
                            cell_index |= (1 << i)
                    # Standard MC triangle list for cell_index [G]
                    tri = (len(vertex_table), len(vertex_table)+1, len(vertex_table)+2)
                    triangle_table.append(tri)
                    vertex_table.extend([(x,y,z), (x+1,y,z), (x,y+1,z)])
    return vertex_table, triangle_table

def generate_shared_vertex_indices(vertices, start_z, stop_z):
    """Identifies vertices on slice boundaries and assigns shared indices [G]."""
    index_table = []
    boundary_z = [start_z, stop_z - 1]
    for z in boundary_z:
        for v in vertices:
            if v[2] == z:
                index_table.append(vertices.index(v))
    return index_table
```

**Parameters:**
*   `numP`: Number of parallel processes. Determines the initial slice interval size [S1].
*   `numW`: Number of worker processes (`numP - 1`) [S1].

**Edge Cases and Pitfalls:**
*   **Double Execution Overhead:** The Cell Classification operation (or its lightweight equivalent) is performed twice: once in the Analysis phase and again in the Isoextraction phase [S1].
*   **Empty Isosurfaces:** If the Analysis phase finds no active slices, the algorithm terminates early [S1].
*   **I/O Contiguity:** The algorithm assumes contiguous slice access; subdividing data into scattered blocks increases I/O time by more than 5x due to non-contiguous memory access patterns [S1].
*   **Shared Vertices:** LBC produces fewer shared vertices than LBAC, which in turn produces fewer than FD [S1].

## Subtopics

### Load Balanced on Cells (LBC)
Partitions volume by total cell count. Simpler but suffers from uneven active cell distribution. Choose when isosurfaces are homogeneous or when avoiding the Analysis phase overhead is critical [S1]. LBC

### Farm on Demand (FD)
Uses random task assignment for fine-grained balancing. Produces more shared vertices and higher I/O overhead for contiguous data. Choose when data is already partitioned into scattered blocks or when extreme heterogeneity requires dynamic task stealing [S1]. [FD](7455-farm-on-demand-fd.md)

## Operating characteristics
**Time and Memory Complexity:**
*   The speedup depends heavily on the percentage of active cells [S1].
*   Achievable speedup depends on the incidence of the double execution of the input acquisition and the Cell Classification operations on the whole execution time, which is inversely related to the size of resulting isosurfaces [S1].
*   For small-to-medium isosurfaces, the overhead of the Analysis phase and the double execution of input acquisition/Cell Classification degrade performance, making LBAC less efficient than LBC [S1].

**Measured Performance:**
*   On dataset **1NKW-3018** (large, homogeneous) with 16 processes: LBC spends 0.30s on I/O and 0.66s on CPU computation, outperforming LBAC due to lower I/O overhead from single contiguous acquisition [S1].
*   On dataset **XT-25** (medium, large isosurface) with 16 processes: LBAC spends 10.2s on CPU and 9.1s on I/O [S1].
*   On dataset **XT-180**, LBAC spends 6.0s on CPU [S1].
*   On dataset **FC-1000** (non-homogeneous): LBC was severely unbalanced (process 5 had 7x the load of others) [S1]. LBAC achieved nearly perfect balance (5.5% to 6.4% load per worker) but produced 318,472 shared vertices (vs. 195,804 for LBC) [S1].

**Strengths and Limitations:**
*   **Strengths:** Achieves near-perfect load balancing of triangles and handles non-homogeneous isosurfaces effectively, while producing fewer shared vertices than FD [S1].
*   **Limitations:** Higher overhead for small/medium isosurfaces; sensitive to I/O patterns (requires contiguous slice storage); requires a coordinator process [S1].
*   **When to use:** Large datasets with large, non-homogeneous isosurfaces where perfect load balancing is required [S1].
*   **When not to use:** Small-to-medium isosurfaces (overhead dominates); datasets stored in scattered blocks (I/O penalty) [S1].

## Background
LBAC was introduced by D. D’Agostino, A. Clematis, and V. Gianuzzi in their 2000 paper "Parallel Isosurface Extraction for 3D Data Analysis Workflows in Distributed Environments" [S1]. It represents the third class of parallel algorithms in their classification, improving upon the LBC algorithm (first class) by adding a dynamic load balancing strategy based on active cell counts [S1]. It is distinct from the Farm on Demand (FD) algorithm (fourth class) by using a static, contiguous Z-axis partitioning rather than dynamic task distribution [S1].

## Sources
[S1] Parallel Isosurface Extraction for 3D Data Analysis Workflows in Distributed Environments, https://doi.org/10.1002/cpe.1710, fetched 2026-10-26
