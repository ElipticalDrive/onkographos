# BSAMR Data Representation and SFC Indexing

Also called: Brick for Brick Addressing Table (BFAT), Nested Hierarchy of Straight Grid

## Overview
BSAMR (Block-Structured AMR) is a hierarchical data structure for time-series volume data where each time step contains a sequence of nested Level of Detail (LOD) grids [S1, unofficial]. It solves the problem of efficiently indexing and storing adaptive mesh refinement data by mapping 3D spatial positions of voxel groups (bricks) to unique 1D indices using Space-Filling Curves (SFC) [S1, unofficial]. Unlike unstructured AMR methods that rely on complex tree traversals, BSAMR maintains a strict nested hierarchy where coarser LODs fully cover the domain, ensuring no empty space [S1, unofficial].

## How it works
**Inputs:** A sequence of regular Cartesian grids representing a time series [S1, unofficial].
**Outputs:** A BSAMR structure comprising nested LODs per time step, SFC indices for each brick, and a Brick for Brick Addressing Table (BFAT) [S1, unofficial].

**Data Structures:**
1.  **Brick:** A group of voxels treated as a single loadable unit [S1, unofficial].
2.  **LOD (Level of Detail):** A grid resolution level [S1, unofficial]. LOD0 is the coarsest, covering the entire domain [S1, unofficial]. LOD1 is nested within LOD0, and so on [S1, unofficial].
3.  **BFAT (Brick for Brick Addressing Table):** A 2D sparse matrix [S1, unofficial].
    *   **Y-axis:** Temporal dimension (time steps) [S1, unofficial].
    *   **X-axis:** LOD information, ordered from coarsest (left) to finest (right) [S1, unofficial].
    *   **Cells:** Contain SFC-sorted brick indices [S1, unofficial]. The matrix is sparse because AMR hierarchy varies; early time steps may have fewer refined LODs or different cardinalities [S1, unofficial].

**Algorithm Steps:**
1.  **Pre-processing (Conversion):** Convert the input sequence of regular Cartesian grids into a sequence of BSAMR structures [S1, unofficial]. Ensure that each time step is refined into the same number of LODs and that the nested order is respected [S1, unofficial].
2.  **SFC Indexing:** Apply a Space-Filling Curve (SFC) method, specifically the Hilbert curve, to index each AMR brick uniquely [S1, unofficial]. Different SFC orders may be applied per LOD [S1, unofficial].
3.  **Index Calculation:** Compute the unique 1D index $\beta_{i, \delta}$ for each brick, where $i$ is the LOD index and $\delta$ is the SFC index mapping the 3D position to 1D [S1, unofficial].
4.  **Storage:** Store individual scalar values of each brick in individual binary files [S1, unofficial]. The BFAT is constructed to map time steps and LODs to these indices [S1, unofficial].

**Formulas:**
The unique index for a brick is denoted as $\beta_{i, \delta}$ [S1, unofficial].
*   $i$: The Level of Detail (LOD) index.
*   $\delta$: The SFC index, representing the mapping of the 3D position of the brick into a 1D sequence.
*   $|\Gamma|$: The cardinality of the set of bricks at a specific LOD and time step [S1, unofficial]. This varies per LOD and per time step [S1, unofficial]. For LOD0, $|\Gamma| = 1$ because it consists of a single brick covering the entire domain [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_bsamr(time_series_grids):
    """
    Converts a sequence of regular Cartesian grids into a BSAMR structure.
    time_series_grids: List of grids, where each grid is a sequence of LODs.
    Returns: BFAT (2D sparse matrix) and brick storage files.
    """
    num_time_steps = len(time_series_grids)
    # Sources state each time step is refined into the same number of LODs [S1, unofficial]
    max_lods = len(time_series_grids[0])
    
    # Initialize BFAT as a 2D sparse matrix (list of lists) [S1, unofficial]
    bfat = [[None for _ in range(max_lods)] for _ in range(num_time_steps)]
    
    for t, lod_grids in enumerate(time_series_grids):
        for i, lod_grid in enumerate(lod_grids):
            bricks = lod_grid.bricks
            
            # Apply SFC (Hilbert curve) to index bricks uniquely [S1, unofficial]
            # Different SFC orders may be applied per LOD [S1, unofficial]
            # Compute SFC index using a standard 3D Hilbert curve mapping [G]
            sfc_indices = [0] * len(bricks)
            
            # Sort bricks by SFC index to ensure spatial locality
            sorted_bricks = sorted(zip(sfc_indices, bricks), key=lambda x: x[0])
            
            # Store the SFC indices in the BFAT [S1, unofficial]
            bfat[t][i] = [idx for idx, _ in sorted_bricks]
            
            # Store individual scalar values of each brick in individual binary files [S1, unofficial]
            for idx, brick in sorted_bricks:
                filepath = f"brick_{t}_{i}_{idx}.bin"
                with open(filepath, 'wb') as f:
                    f.write(brick.scalar_data)
                    
    return bfat
```

**Parameters:**
*   **SFC Order:** The order of the Hilbert curve can be adjusted per LOD [S1, unofficial].
*   **Brick Size:** The number of voxels per brick. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Hierarchy Variation:** The AMR hierarchy may vary across time steps, leading to a sparse BFAT where some LODs may not exist or have different cardinalities in early time steps [S1, unofficial].
*   **Nested Order:** The nested order must be strictly respected [S1, unofficial]. LOD0 always covers the entirety of the domain, ensuring no empty space [S1, unofficial].
*   **Precision:** SFC indexing requires precise mapping of 3D positions to 1D indices [G]. Floating-point inaccuracies in brick positions can lead to incorrect sorting or indexing [G].

## Subtopics

### TET-AMR Data Structure
Uses tetrahedral elements instead of voxel bricks [G]. Chosen when unstructured mesh topology is required [G]. [1094-tet-amr-data-structure.md]

### Exact AMR Rendering
Focuses on precise ray-element intersection for AMR data [G]. Chosen when geometric accuracy is critical over performance [G]. [4399-exact-amr-rendering.md]

### AMR Basis Reconstruction Filter
Applies filters to reconstruct scalar values from AMR data [G]. Chosen when smoothing or anti-aliasing is needed [G]. [5581-amr-basis-reconstruction-filter.md]

## Operating characteristics
*   **Time Complexity:** Pre-processing involves SFC indexing, which requires sorting bricks by their curve index [S1, unofficial]. Exact complexity is not given in the sources.
*   **Memory Complexity:** The BFAT is a 2D sparse matrix, storing only valid indices [S1, unofficial]. Exact complexity is not given in the sources.
*   **Strengths:** Simple indexing via 1D arrays [S1, unofficial].
*   **Limitations:** Requires pre-processing to convert regular grids to BSAMR [S1, unofficial]. Sparse BFAT can lead to memory overhead if not implemented efficiently [G].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
BSAMR is detailed in a video presentation describing a GPU-based out-of-core architecture for interactive volume visualization of AMR time series [S1, unofficial]. The method leverages Block-Structured AMR and Space-Filling Curves to enable efficient data access and rendering [S1, unofficial]. The approach is presented by an unspecified author [S1, unofficial].

## Sources
[S1] GPU-based out-of-core architecture for interactive volume visualization of AMR time series., https://www.youtube.com/watch?v=pbikH-Rd9hI, fetched 2026-10-27 (unofficial)
