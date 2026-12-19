# Parallel Marching Cubes

Also called: Piecewise Marching Cubes, Parallel Isosurface Generation, Parallel Isosurface Generator, Parallel isosurface extraction, Coarse-grained parallel Marching Cubes

## Overview
Parallel Marching Cubes is a parallel isosurface extraction method designed to compute surfaces from volumetric datasets that exceed a single machine's physical memory [S1, unofficial]. It partitions the volume into independent regions (slices or sub-cubes) so that multiple processors generate surface fragments concurrently [S1, S2, unofficial]. Unlike image-space rendering, this object-space approach leverages coarse-grained parallelism where voxels are processed independently, though it introduces a sequential communication bottleneck during the final compositing phase [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A structured grid (regular or irregular) defined by a PLOT3D grid file (`xyz`) and a solution file (`Q`) containing scalar fields $F(x,y,z)$ [S1, unofficial]. Command-line arguments specify the grid filename, solution filename, output filename, scalar index for the isosurface, scalar index for color mapping, the isovalue $S$, the number of k-direction steps (`Kstep`), and the number of processes `Num_procs` [S1, unofficial].
*   **Output:** A Bop (Bag-O-Polygons) file containing three-sided polygons defining the surface $F(x,y,z) = S$ and a mapped scalar value for each vertex [S1, unofficial].

**Data Structures:**
*   **Partition Structure:** A C structure created by the parent process containing information for each child process to determine which part of the grid to read and process [S1, unofficial].
*   **Bop Polygon (`boply`):** A binary structure for each polygon containing:
    *   `int num_vertices`: Number of vertices (typically 3).
    *   `float x, y, z`: Coordinates of each vertex.
    *   `float scalar`: The mapped scalar value for each vertex [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** The parent process opens the grid and solution files to read header information, specifically the number of grids (expected to be 1) and dimensions in $i, j, k$ directions [S1, unofficial].
2.  **Domain Decomposition:** The volume is divided either along the $k$-direction into slices (piecewise strategy) or into a 3D Cartesian topology of contiguous sub-cubes [S1, S2, unofficial]. The number of slices is controlled by `Kstep` (typically 2 or 3) and memory constraints, ensuring at least two slices fit in physical memory [S1, unofficial]. Each processor's region includes one extra layer of guard cells beyond its boundary to prevent gaps in the assembled surface [S2, unofficial].
3.  **Process Creation:** The parent creates `Num_procs` child processes using platform-specific mechanisms: `fork` (SGI/Sun, copy-on-write memory), `sproc` (SGI, shared address space), or `pthreads` (KSR1) [S1, unofficial].
4.  **Data Distribution:** A multiple-reader model distributes the grid and solution data to processors, with reader count limited by available disks (e.g., 6 on nCUBE) [S2, unofficial]. Each child process reads its assigned slice or sub-cube of the grid and solution data [S1, S2, unofficial].
5.  **Synchronization:** All processors synchronize and receive the isovalue $S$ from the host/user interface [S2, unofficial].
6.  **Local Isosurface Generation:** Each processor steps through its local voxel grid [S2, unofficial]. For each voxel, the 8 vertices are classified as inside ($F \ge S$) or outside ($F < S$) [S1, S2, unofficial]. An 8-bit index is formed from these classifications [S2, unofficial]. If the index indicates surface intersection (reduced to 15 major cases via symmetry), triangles are generated via a lookup table [S1, S2, unofficial]. Linear interpolation determines exact intersection points on cube edges [S1, unofficial]. Triangles are added to a local array without inter-processor communication [S2, unofficial].
7.  **Output and Compositing:** Processors send their local isosurface triangles to the host processor for compositing and display [S2, unofficial]. If writing to a Bop file, semaphores enforce mutual exclusion to prevent simultaneous write collisions [S1, unofficial]. The host composites and displays the final surface [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Parallel Marching Cubes Implementation (Slice Strategy variant)
# All helpers are standard operations marked [G] where not specified by sources.

def parallel_marching_cubes(grid_file, sol_file, output_file, scalar_idx, color_idx, isovalue, kstep, num_procs):
    # 1. Parent Process: Read Metadata
    ni, nj, nk = read_p3d_header(grid_file)  # [G] Parses PLOT3D header for i, j, k dimensions

    # 2. Domain Decomposition (Slice Strategy along k-direction) [S1, unofficial]
    slice_height = nk // kstep
    partitions = []
    for p in range(num_procs):
        start_k = p * slice_height
        end_k = min((p + 1) * slice_height, nk)
        # Add guard cells for boundary continuity [S2, unofficial]
        partitions.append({
            'start_i': 0, 'end_i': ni,
            'start_j': 0, 'end_j': nj,
            'start_k': max(0, start_k - 1),
            'end_k': min(nk, end_k + 1)
        })

    # 3. Spawn Processes
    children = spawn_processes(num_procs)  # [G] Platform-specific creation (fork/sproc/pthreads)

    # 4. Distribute Data and Execute
    for p in range(num_procs):
        child = children[p]
        part = partitions[p]

        # Read local data including guard cells
        local_grid = read_p3d_region(grid_file, part)  # [G] Reads grid subset
        local_sol = read_p3d_region(sol_file, part)    # [G] Reads scalar subset

        # Send isovalue to child
        child.send(isovalue)

        # Child Process Execution
        local_triangles = []

        # Iterate over local voxels, skipping guard cells [S2, unofficial]
        for x in range(part['start_i'] + 1, part['end_i'] - 1):
            for y in range(part['start_j'] + 1, part['end_j'] - 1):
                for z in range(part['start_k'] + 1, part['end_k'] - 1):

                    # 5. Classify Vertices
                    vals = [
                        local_sol[x][y][z], local_sol[x+1][y][z],
                        local_sol[x][y+1][z], local_sol[x+1][y+1][z],
                        local_sol[x][y][z+1], local_sol[x+1][y][z+1],
                        local_sol[x][y+1][z+1], local_sol[x+1][y+1][z+1]
                    ]

                    # Build 8-bit index
                    index = 0
                    for i in range(8):
                        if vals[i] >= isovalue:
                            index |= (1 << i)

                    # 6. Generate Triangles
                    if index in MARCHING_CUBES_TABLE:
                        triangles = generate_triangles_from_index(index, x, y, z, local_grid, local_sol, isovalue)
                        local_triangles.extend(triangles)

        # 7. Output
        child.send(local_triangles)

    # 8. Host Compositing
    all_triangles = []
    for child in children:
        all_triangles.extend(child.receive())
    composite_and_display(all_triangles)  # [G] Host-side assembly and rendering

def generate_triangles_from_index(index, x, y, z, grid, sol, isovalue):
    # Standard Marching Cubes lookup and interpolation [S1, unofficial]
    edge_map = MARCHING_CUBES_TABLE[index]  # [G] Standard 15-case lookup returning intersected edge pairs
    triangles = []
    for e1, e2 in edge_map:
        p1, p2 = grid[e1], grid[e2]
        s1, s2 = sol[e1], sol[e2]
        t = (isovalue - s1) / (s2 - s1)
        ix = p1[0] + t * (p2[0] - p1[0])
        iy = p1[1] + t * (p2[1] - p1[1])
        iz = p1[2] + t * (p2[2] - p1[2])
        triangles.append((ix, iy, iz))
    return triangles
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
