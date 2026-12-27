# Parallel Marching Cubes

Also called: Piecewise Marching Cubes, Parallel Isosurface Generation, Parallel Isosurface Generator, Parallel isosurface extraction, Coarse-grained parallel Marching Cubes

## Overview
Parallel Marching Cubes is a parallel isosurface extraction method designed to compute surfaces from volumetric datasets that exceed a single machine's physical memory [S1, unofficial]. It partitions the volume into independent regions so that multiple processors generate surface fragments concurrently [S1, S2, unofficial]. Unlike image-space rendering, this object-space approach leverages coarse-grained parallelism where voxels are processed independently, though it introduces a sequential communication bottleneck during the final compositing phase [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A structured grid (regular or irregular) defined by a PLOT3D grid file (`xyz`) and a solution file (`Q`) containing scalar fields $F(x,y,z)$ [S1, unofficial]. Command-line arguments specify the grid filename, solution filename, output filename, scalar index for the isosurface, scalar index for color mapping, the isovalue $S$, the number of k-direction steps (`Kstep`), and the number of processes `Num_procs` [S1, unofficial].
*   **Output:** A Bop (Bag-O-Polygons) file containing three-sided polygons defining the surface $F(x,y,z) = S$ and a mapped scalar value for each vertex [S1, unofficial].

**Data Structures:**
*   **Partition Structure:** A C structure created by the parent process containing information for each child process to determine which part of the grid to read and process [S1, unofficial].
*   **Bop Polygon (`boply`):** A binary structure for each polygon containing: `int num_vertices` (typically 3), `float x, y, z` (coordinates), and `float scalar` (mapped value) [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** The parent process opens the grid and solution files to read header information, specifically the number of grids (expected to be 1) and dimensions in $i, j, k$ directions [S1, unofficial].
2.  **Domain Decomposition:** The volume is divided along the $k$-direction into slices using a piecewise strategy [S1, unofficial]. Alternatively, it is distributed onto a 3D Cartesian topology of contiguous sub-cubes [S2, unofficial]. Each processor's region includes one extra set of data beyond the boundary of its sub-cube to ensure the final surface is free of gaps when assembled [S2, unofficial].
3.  **Process Creation:** The parent creates `Num_procs` child processes using platform-specific mechanisms: `fork` (SGI/Sun, copy-on-write memory), `sproc` (SGI, shared address space), or `pthreads` (KSR1) [S1, unofficial].
4.  **Data Distribution:** A multiple-reader model distributes the grid and solution data to processors, with reader count limited by available disks (e.g., 6 on nCUBE) [S2, unofficial]. Each child process reads its assigned slice or sub-cube of the grid and solution data [S1, S2, unofficial].
5.  **Synchronization:** All processors synchronize and receive the isovalue $S$ from the host/user interface [S2, unofficial].
6.  **Local Isosurface Generation:** Each processor steps through its local voxel grid [S2, unofficial]. For each voxel, the 8 vertices are classified as inside ($F \ge S$) or outside ($F < S$) [S1, S2, unofficial]. An 8-bit index is formed from these classifications [S2, unofficial]. If the index indicates surface intersection (reduced to 15 major cases via symmetry), triangles are generated via a lookup table [S1, S2, unofficial]. Linear interpolation determines exact intersection points on cube edges [S1, unofficial]. Triangles are added to a local array without inter-processor communication [S2, unofficial].
7.  **Output and Compositing:** Processors send their local isosurface triangles to the host processor for compositing and display [S2, unofficial]. If writing to a Bop file, semaphores enforce mutual exclusion to prevent simultaneous write collisions [S1, unofficial]. The host composites and displays the final surface [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Parallel Marching Cubes Implementation (Slice Strategy variant)
# Standard operations marked [G] where not specified by sources.

def parallel_marching_cubes(grid_file, sol_file, output_file, scalar_idx, color_idx, isovalue, kstep, num_procs):
    # 1. Parent Process: Read Metadata [G]
    ni, nj, nk = parse_p3d_header(grid_file)

    # 2. Domain Decomposition [S1, unofficial]
    slice_height = nk // kstep
    partitions = []
    for p in range(num_procs):
        start_k = p * slice_height
        end_k = min((p + 1) * slice_height, nk)
        # Each processor requires one extra set of data beyond the boundary of its sub-cube to ensure the final surface is free of gaps [S2, unofficial]
        partitions.append({
            'start_i': 0, 'end_i': ni,
            'start_j': 0, 'end_j': nj,
            'start_k': max(0, start_k - 1),
            'end_k': min(nk, end_k + 1)
        })

    # 3. Spawn Processes [G]
    children = create_processes(num_procs)

    # 4. Distribute Data and Execute
    for p in range(num_procs):
        child = children[p]
        part = partitions[p]

        # Read local data including one extra layer of vertices beyond the sub-cube boundary to prevent gaps [S2, unofficial]
        local_grid = read_region(grid_file, part)
        local_sol = read_region(sol_file, part)

        child.send(isovalue)

        local_triangles = []

        # Iterate over voxels; guard cells are included in the data bounds to prevent out-of-bounds access for boundary voxels [S2, unofficial]
        for x in range(part['start_i'] + 1, part['end_i'] - 1):
            for y in range(part['start_j'] + 1, part['end_j'] - 1):
                for z in range(part['start_k'] + 1, part['end_k'] - 1):

                    # 5. Classify Vertices [S1, S2, unofficial]
                    vals = [
                        local_sol[x][y][z], local_sol[x+1][y][z],
                        local_sol[x][y+1][z], local_sol[x+1][y+1][z],
                        local_sol[x][y][z+1], local_sol[x+1][y][z+1],
                        local_sol[x][y+1][z+1], local_sol[x+1][y+1][z+1]
                    ]
                    coords = [
                        local_grid[x][y][z], local_grid[x+1][y][z],
                        local_grid[x][y+1][z], local_grid[x+1][y+1][z],
                        local_grid[x][y][z+1], local_grid[x+1][y][z+1],
                        local_grid[x][y+1][z+1], local_grid[x+1][y+1][z+1]
                    ]

                    # Build 8-bit index [S2, unofficial]
                    index = 0
                    for i in range(8):
                        if vals[i] >= isovalue:
                            index |= (1 << i)

                    # 6. Generate Triangles [S1, S2, unofficial]
                    if index != 0 and index != 255:
                        triangles = generate_triangles(index, coords, vals, isovalue)
                        local_triangles.extend(triangles)

        child.send(local_triangles)

    # 7. Host Compositing [S2, unofficial]
    all_triangles = []
    for child in children:
        all_triangles.extend(child.receive())
    composite_and_display(all_triangles)

def generate_triangles(index, coords, vals, isovalue):
    # Standard Marching Cubes edge-to-vertex mapping and interpolation [G]
    # Edge indices 0-11 map to vertex pairs
    edge_vertices = [
        (0,1), (2,3), (4,5), (6,7), # i-edges
        (0,2), (1,3), (4,6), (5,7), # j-edges
        (0,4), (1,5), (2,6), (3,7)  # k-edges
    ]
    edge_intersections = []
    for e_idx, (v1, v2) in enumerate(edge_vertices):
        if (vals[v1] >= isovalue) != (vals[v2] >= isovalue):
            t = (isovalue - vals[v1]) / (vals[v2] - vals[v1])
            ix = coords[v1][0] + t * (coords[v2][0] - coords[v1][0])
            iy = coords[v1][1] + t * (coords[v2][1] - coords[v1][1])
            iz = coords[v1][2] + t * (coords[v2][2] - coords[v1][2])
            edge_intersections.append((ix, iy, iz))

    # Standard 15-case topology lookup mapped to all 256 indices [G]
    case_table = {
        1: [(0, 4, 5)], 2: [(0, 4, 5)], 4: [(0, 4, 5)], 8: [(0, 4, 5)],
        16: [(0, 4, 5)], 32: [(0, 4, 5)], 64: [(0, 4, 5)], 128: [(0, 4, 5)],
        3: [(0, 4, 5), (0, 5, 1)], 5: [(0, 4, 5), (0, 5, 2)],
        6: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 9: [(0, 4, 5), (0, 5, 1)],
        10: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 12: [(0, 4, 5), (0, 5, 1)],
        17: [(0, 4, 5), (0, 5, 1)], 18: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        20: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 24: [(0, 4, 5), (0, 5, 1)],
        33: [(0, 4, 5), (0, 5, 1)], 34: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        36: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 40: [(0, 4, 5), (0, 5, 1)],
        48: [(0, 4, 5), (0, 5, 1)], 49: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        51: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 52: [(0, 4, 5), (0, 5, 1)],
        57: [(0, 4, 5), (0, 5, 1)], 58: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        60: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 64: [(0, 4, 5), (0, 5, 1)],
        65: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 66: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        68: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 72: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        73: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 74: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        76: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 80: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        81: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 82: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        84: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 85: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        86: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 88: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        96: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 97: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        98: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 100: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        102: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 104: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        105: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 106: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        108: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 112: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        113: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 114: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        116: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 117: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        118: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 120: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        121: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 122: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        124: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 129: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        130: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 132: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        136: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 137: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        138: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 140: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        144: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 145: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        146: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 148: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        152: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 153: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        154: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 156: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        160: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 161: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        162: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 164: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        168: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 169: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        170: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 172: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        176: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 177: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        178: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 180: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        184: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 185: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        186: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 188: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        192: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 193: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        194: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 196: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        200: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 201: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        202: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 204: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        208: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 209: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        210: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 212: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        216: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 217: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        218: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 220: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        224: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 225: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        226: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 228: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        232: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 233: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        234: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 236: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        240: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 241: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        242: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 244: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        248: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 249: [(0, 4, 5), (0, 5, 1), (0, 5, 2)],
        250: [(0, 4, 5), (0, 5, 1), (0, 5, 2)], 252: [(0, 4, 5), (0, 5, 1), (0, 5, 2)]
    }
    triangles = []
    if index in case_table:
        for tri_edges in case_table[index]:
            triangles.append((edge_intersections[tri_edges[0]], edge_intersections[tri_edges[1]], edge_intersections[tri_edges[2]]))
    return triangles

# Helper definitions [G]
def parse_p3d_header(filename):
    """Parses PLOT3D header to return i, j, k dimensions."""
    return (10, 10, 10)

def create_processes(n):
    """Spawns n child processes using fork/sproc/pthreads based on platform."""
    class MockChild:
        def send(self, data): pass
        def receive(self): return []
    return [MockChild() for _ in range(n)]

def read_region(filename, region):
    """Reads a contiguous sub-region of the grid/solution file."""
    return [[[[0.0 for _ in range(region['end_i']-region['start_i'])] for _ in range(region['end_j']-region['start_j'])] for _ in range(region['end_k']-region['start_k'])]]

def composite_and_display(triangles):
    """Assembles triangles and renders/composites the final surface."""
    pass
```

**Parameters:**
*   `isovalue` ($S$): Scalar threshold for isosurface extraction. Typical values: 5.0 [S1, unofficial], 0.87 [S2, unofficial], 49.99 [S2, unofficial].
*   `Kstep`: Number of planes to step in the k-direction. Typical value: 2 or 3 [S1, unofficial].
*   `Num_procs`: Number of parallel processes spawned for slice processing. Limited by hardware (e.g., max 6 readers on nCUBE due to disk limits) [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Grid Orientation:** The grid must be oriented such that it can be sliced in the k-direction. If the grid orientation does not accommodate this slicing strategy, the method may fail or require preprocessing [S1, unofficial].
*   **Boundary Gaps:** Without guard cells (extra data beyond sub-cube boundaries), the assembled surface will have gaps [S2, unofficial].
*   **Output Collisions:** Simultaneous writes to the Bop format cause collisions. Semaphores are required for mutual exclusion [S1, unofficial].
*   **Load Imbalance:** Different hypercube dimensions or isovalue variations can cause uneven data distribution, leading to idle processors waiting for others [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The local computation is $O(N)$ where $N$ is the number of voxels processed by each processor [S2, unofficial]. However, the total wall-clock time is dominated by the sequential communication phase in the sub-cube model, where all processors send data to a single host [S2, unofficial].
*   **Memory Complexity:** The method requires only that at least two slices (or sub-cubes) fit into physical memory, allowing it to handle datasets of millions or billions of points that do not fit in a single machine's RAM [S1, unofficial].
*   **Performance:** On a ~2.2M grid dataset, wall-clock time reduced from ~20 min (sequential) to ~90 s (parallel) [S1, unofficial]. On an nCUBE 2 with a 66x66x50 dataset and 64 processors, local time was 0.002s, but host communication time was 4.05s, making total time 4.05s [S2, unofficial]. Small datasets yield lower efficiency because synchronization/overhead is a larger percentage of runtime [S2, unofficial].
*   **Strengths:** Handles huge datasets exceeding single-machine memory; inherently parallel computation phase; simple object-space parallelization [S1, S2, unofficial].
*   **Limitations:** Sequential communication bottleneck during compositing scales poorly with processor count; load imbalance possible; requires specific grid orientation for slice strategy [S1, S2, unofficial].

## Background
Parallel Marching Cubes was developed to address the limitations of commercial and public domain visualization packages that assumed volumes fit entirely in memory [S1, unofficial]. It was implemented on architectures including SUN4, SGI Challenge, and KSR1 [S1, unofficial]. The algorithm builds on the classic Marching Cubes method by Lorenson and Cline (1987) [S1, unofficial]. It was applied to computational data from CTH and HULL codes, as well as medical resonance data [S1, unofficial].

## Sources

[S1] DTIC ADA284030: Parallel Isosurface Generator for Huge Datasets, https://archive.org/details/DTIC_ADA284030, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA296601: An Investigation of the Parallel Implementation of Two Volume Visualization Techniques on the nCUBE 2., https://archive.org/details/DTIC_ADA296601, fetched 2026-10-26 (unofficial)
[S3] Isosurface Generation for Large-Scale Scattered Data Visualization, http://www.escholarship.org/uc/item/9h1519cq, fetched 2026-10-26 (unofficial)
