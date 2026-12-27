# Priority-Based Volume Dataset Rearrangement

Also called: Segmentation Metadata Generation, Volume Dataset Segmentation and Metadata Generation Algorithm

## Overview
Priority-Based Volume Dataset Rearrangement is an out-of-core data management method that reorganizes a volume dataset from storage to enable progressive loading based on semantic importance [S1]. It solves the latency problem in large-volume visualization by ensuring that high-priority data (e.g., surfaces or foreground objects) is loaded first, while lower-priority data (e.g., background or interior) loads in the background [S1]. It sets itself apart from sibling methods like [Sectioning](1636-sectioning.md) or [Chunk-based spatial partitioning](3862-chunk-based-spatial-partitioning.md) by decoupling the physical storage order from the logical priority order using explicit segmentation metadata, rather than relying solely on spatial locality or fixed grid structures [S1].

## How it works
The method transforms a volume dataset $R$ into a rearranged linear stream and a corresponding metadata grid $R''$ [S1]. The process ensures that the original spatial position of any voxel can be reconstructed from the rearranged data and metadata, even if only a subset of segments is loaded [S1].

### Inputs and Outputs
**Inputs:**
1. Volume dataset $R[X, Y, Z]$, a regular 3D grid of scalar values [S1].
2. Data block dimensions $B_x, B_y, B_z$ defining the size of each partition [S1].
3. Number of priority levels $\rho_{max}$. Typical value: 4 [S1].
4. A priority assignment function $f$ (details depend on specific segmentation needs, e.g., thresholding) [S1].

**Outputs:**
1. Segmentation metadata grid $R''[X'', Y'', Z'']$ [S1].
2. Rearranged linearized volume dataset $R'$ (the physical storage order) [S1].

### Data Structures

**1. Segmentation Metadata Grid ($R''$)**
*   **Layout:** A 3D grid with dimensions $X'', Y'', Z''$ [S1].
*   **Dimensions:** $X'' = X'$, $Y'' = Y'$, $Z'' = Z'$, where $X', Y', Z'$ are the number of data blocks along each axis [S1].
*   **Content:** Each entry is a scalar value representing the priority level of the corresponding data block [S1].
*   **Encoding:** Unsigned integer [S1].
*   **Bit Width:** $\lceil \log_2 \rho_{max} \rceil$ bits per block [S1].
*   **Total Size:** $R''_{size} = N \times \lceil \log_2 \rho_{max} \rceil$ bits, where $N$ is the total number of data blocks [S1].

**2. Rearranged Dataset ($R'$)**
*   **Layout:** A 1D linear stream of data blocks [S1].
*   **Ordering:** Blocks are ordered by descending priority. Segment $S_0$ (highest priority) comes first, followed by $S_1$, etc. [S1].
*   **Internal Order:** Within each segment $S_p$, blocks maintain the order established by the linearization step (Step 3) [S1].
*   **Voxel Linearization:** Voxels within each data block are linearized according to the selected linearization scheme [S1].

### Algorithm Steps

**Step 1: Partitioning**
Divide the volume dataset $R[X, Y, Z]$ into data blocks [S1]. If the volume dimensions are $X, Y, Z$ and block dimensions are $B_x, B_y, B_z$, the number of blocks along each axis is $X' = \lceil X/B_x \rceil$, $Y' = \lceil Y/B_y \rceil$, $Z' = \lceil Z/B_z \rceil$ [G]. The total number of blocks is $N = X' \times Y' \times Z'$ [G].

**Step 2: Priority Assignment and Metadata Generation**
Assign a priority level to each data block using function $f$ [S1]. Priority level 0 is highest, $\rho_{max} - 1$ is lowest [S1]. Encode priority in binary using $\lceil \log_2 \rho_{max} \rceil$ bits per block [S1]. Group blocks with same priority into segments $S_p$ [S1]. The assignment is performed using:
$$ R''[X'', Y'', Z''] = f: (R'[X', Y', Z']) \rightarrow P $$
Where $P = \{0, 1, \dots, \rho_{max}-1\}$ is the set of priority levels [S1]. The set of segments is:
$$ \Sigma = \{S_0, S_1, \dots, S_{\rho_{max}-1}\} $$
Every data block belongs to exactly one segment:
$$ R'[X', Y', Z'] = \bigcup_{r=0}^{\rho_{max}-1} S_r $$

**Step 3: Linearization of Original Dataset**
Linearize the volume dataset $R'$ so that all data blocks are ordered in a one-dimensional stream according to a selected linearization [S1].

**Step 4: Rearrangement**
Rearrange the linearized data blocks [S1]. Order segments in descending priority ($S_0$ first, then $S_1$, etc.) [S1]. Within each segment, maintain the order of blocks from the linearized stream in Step 3 [S1].

**Step 5: Voxel Linearization**
Linearize the voxels within each volume dataset data block according to the selected linearization [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def priority_based_rearrangement(volume, block_dims, rho_max, priority_func):
    """
    volume: 3D array (X, Y, Z)
    block_dims: tuple (Bx, By, Bz)
    rho_max: int, number of priority levels
    priority_func: function(block_data) -> int, returns priority 0..rho_max-1
    """
    X, Y, Z = volume.shape
    Bx, By, Bz = block_dims
    
    # Step 1: Partitioning
    X_blocks = math.ceil(X / Bx)
    Y_blocks = math.ceil(Y / By)
    Z_blocks = math.ceil(Z / Bz)
    
    # Create list of block indices and their original linear index
    blocks = []
    for z in range(Z_blocks):
        for y in range(Y_blocks):
            for x in range(X_blocks):
                x_start = x * Bx
                y_start = y * By
                z_start = z * Bz
                x_end = min(x_start + Bx, X)
                y_end = min(y_start + By, Y)
                z_end = min(z_start + Bz, Z)
                
                block_data = volume[z_start:z_end, y_start:y_end, x_start:x_end]
                linear_idx = z * (Y_blocks * X_blocks) + y * X_blocks + x
                
                blocks.append({
                    'linear_idx': linear_idx,
                    'data': block_data,
                    'coords': (x, y, z)
                })
    
    # Step 2: Priority Assignment and Metadata Generation
    for block in blocks:
        block['priority'] = priority_func(block['data'])
        
    # Generate Metadata Grid R'' (3D grid matching block dimensions)
    metadata_grid = [[[None for _ in range(X_blocks)] for _ in range(Y_blocks)] for _ in range(Z_blocks)]
    for block in blocks:
        x, y, z = block['coords']
        metadata_grid[z][y][x] = block['priority']
        
    # Group blocks into segments
    segments = {p: [] for p in range(rho_max)}
    for block in blocks:
        segments[block['priority']].append(block)
        
    # Step 3: Linearization of Original Dataset
    # The 'blocks' list is already linearized in row-major order (Step 3 logic)
    # We use the 'linear_idx' to maintain relative order within segments
    
    # Step 4: Rearrangement
    # Sort segments by priority (descending, i.e., 0 first)
    sorted_priorities = sorted(segments.keys())
    
    rearranged_blocks = []
    for p in sorted_priorities:
        seg_blocks = segments[p]
        # Sort by original linear index to maintain internal order from Step 3
        seg_blocks.sort(key=lambda b: b['linear_idx'])
        rearranged_blocks.extend(seg_blocks)
        
    # Step 5: Voxel Linearization
    # Flatten each block's data into a 1D array
    final_dataset = []
    for block in rearranged_blocks:
        flat_data = block['data'].flatten()
        final_dataset.append(flat_data)
        
    return metadata_grid, final_dataset
```

### Parameters and Edge Cases
*   $\rho_{max}$: The number of priority levels. Typical value is 4 [S1].
*   $N$: Total number of data blocks [S1].
*   Metadata Omission: The number of data blocks in each segment can be omitted from the metadata representation because it can be derived during reconstruction by counting occurrences of each priority level in $R''$ [S1].
*   Reconstruction: The original position of each voxel can be reconstructed from the rearranged dataset and metadata $R''$, even if only partial segments are loaded [S1].
*   Pitfall: The function $f$ is applied during the metadata generation phase on a pre-processed volume dataset [S1].

## Subtopics

### [Improved Reading Algorithm with Pre-processing](18684-improved-reading-algorithm-with-pre-processing.md)
This method extends the base Priority-Based Volume Dataset Rearrangement algorithm by introducing pre-processing steps that segment voxels into foreground/background and surface/interior categories before assigning priorities. It sets itself apart from the base method by enabling the immediate visualization of the surface (Segment $S_0$) with full interaction while less important segments load in the background. It should be chosen when reducing the time to first surface view is critical.

## Operating characteristics
*   **Time Complexity:** The rearrangement requires a single pass to assign priorities ($O(N)$) and a sorting/grouping step ($O(N \log N)$ or $O(N)$ with bucket sort depending on $\rho_{max}$) [G]. Linearization is $O(N)$ [G].
*   **Memory Complexity:** Requires storage for the metadata grid $R''$ ($N \times \lceil \log_2 \rho_{max} \rceil$ bits) and the rearranged dataset [S1]. The original dataset can be discarded after rearrangement if storage is limited [G].
*   **Measured performance with hardware, resolution, and scene:** Not given in the sources.
*   **Strengths:** Enables true progressive loading based on semantic importance rather than just spatial proximity [S1]. Reduces time to first view for critical data [S1].
*   **Limitations:** Requires an initial preprocessing pass to generate metadata and rearrange data [S1]. The rearrangement is a one-time cost (or infrequent) [G]. If the priority assignment is inaccurate, the user experience may degrade [G].
*   **When to use:** Large volumes where semantic importance varies significantly and the user benefits from seeing high-priority features (e.g., surfaces) immediately [S1].
*   **When not to use:** Small volumes that fit in memory, or when spatial locality is the primary optimization goal (use [Chunk-based spatial partitioning](3862-chunk-based-spatial-partitioning.md) instead) [G].

## Background
The method was introduced by B. Madoš et al. in 2021 in the paper "Reading Volume Datasets from Storage – Using Segmentation Metadata, for an Enhanced User Experience" [S1]. It addresses the limitations of traditional out-of-core rendering where data is loaded in spatial order, potentially delaying the visualization of critical features [S1]. The algorithm is part of a broader effort to enhance user experience in volume visualization by leveraging segmentation metadata [S1].

## Sources
[S1] Reading Volume Datasets from Storage – Using Segmentation Metadata, for an Enhanced User Experience, https://doi.org/10.12700/aph.18.5.2021.5.12, fetched 2026-10-30
