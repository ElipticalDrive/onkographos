# Sparse Voxel List and Indirect Commands


## Overview
This method fills a sparse voxel list during GPU-based voxelization to track occupied voxels [S1, unofficial]. It uses the list to populate an indirect command buffer that restricts compute shader reads and writes to only occupied voxels, thereby reducing thread usage [S1, unofficial]. It also leverages the list to unpack the final texture into RGBA8 format [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: The voxel texture populated by the atomic accumulation pass [S1, unofficial].
- Output: A sparse voxel list and an indirect command buffer [S1, unofficial].

**Data Structures:**
1. **Sparse Voxel List:** A buffer storing the 3D coordinates of all voxels where the occupancy count is non-zero [S1, unofficial].
2. **Indirect Command Buffer:** A buffer containing command structures that specify dispatch sizes and target coordinates for occupied voxels [S1, unofficial].

**Steps:**
1. **Occupancy Tracking:** During the voxelization pass, record the coordinate of any voxel when its occupancy count transitions from zero to non-zero [S1, unofficial].
2. **Indirect Command Buffer Construction:** Generate one command entry per occupied voxel, specifying the dispatch size and target coordinate [S1, unofficial].
3. **Optimized Unpacking:** Iterate over the sparse voxel list to read packed voxel data, convert it to RGBA8, and write it to the final output texture [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
- **Batch Size:** Not given in the sources.
- **List Capacity:** Not given in the sources.

**Edge Cases and Pitfalls:**
- **Empty Scene:** If no voxels are occupied, the list is empty and no indirect commands are issued [G].
- **List Overflow:** If occupied voxels exceed the pre-allocated buffer size, data loss occurs [G].
- **Precision:** Coordinates must be stored with sufficient precision to map back to the voxel grid [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sparse_voxel_list_and_indirect_commands(voxel_grid, grid_dims):
    sparse_list = []
    indirect_cmds = []
    
    # Step 1: Fill sparse voxel list during voxelization
    for z in range(grid_dims[2]):
        for y in range(grid_dims[1]):
            for x in range(grid_dims[0]):
                packed = voxel_grid[x, y, z]
                # Extract occupancy from the packed format (alpha channel stores count/255.0f)
                count = int((packed & 0xFF000000) >> 24)
                if count > 0:
                    sparse_list.append((x, y, z))
                    
    # Step 2: Fill indirect command buffer
    for coord in sparse_list:
        cmd = {
            'dispatch_size': (1, 1, 1),
            'target_coord': coord,
            'thread_count': 1
        }
        indirect_cmds.append(cmd)
        
    # Step 3: Unpack final texture to RGBA8 using sparse list
    output_texture = {}
    for coord in sparse_list:
        packed = voxel_grid[coord]
        # Unpack: RGB from lower 24 bits, Alpha from upper 8 bits represents count/255.0f
        r = (packed & 0x00FF0000) >> 16
        g = (packed & 0x0000FF00) >> 8
        b = packed & 0x000000FF
        count = int((packed & 0xFF000000) >> 24)
        rgba8 = (r, g, b, count)
        output_texture[coord] = rgba8
        
    return sparse_list, indirect_cmds, output_texture
```

## Subtopics

### [Voxel List Construction Using Histogram Pyramids](20207-voxel-list-construction-using-histogram-pyramids.md)
This method initializes a sparse voxel list on the GPU by mapping linear indices of non-zero voxels back to their spatial coordinates. It solves the parallel coordinate reconstruction problem by using a histogram pyramid to perform a deterministic traversal that maps each linear index to a specific voxel location. It differs from atomic accumulation methods by avoiding race conditions during the initial population phase, instead relying on a precomputed reduction structure. Choose this when deterministic parallel coordinate mapping is required over atomic append operations.

## Operating characteristics
- **Time Complexity:** $O(N)$ for list construction and unpacking, where $N$ is the number of occupied voxels [G]. Indirect command dispatch is $O(1)$ per command [G].
- **Memory Complexity:** $O(N)$ for the sparse list and indirect command buffer [G].
- **Performance:** Reduces thread usage in compute shaders and draw calls by skipping empty space [S1, unofficial].
- **Strengths:** Efficient rendering of sparse volumes and reduced memory bandwidth for unpacking [S1, unofficial].
- **Limitations:** Overhead of maintaining the list and indirect commands makes it unsuitable for dense volumes [G].
- **When to use:** When the voxelized scene is sparse and subsequent passes can skip empty space [S1, unofficial].
- **When not to use:** When the volume is dense or list management overhead exceeds savings [G].
- **Measured performance, batch size, and list capacity:** Not given in the sources.

## Background
This method originates from a voxel cone tracing renderer implementation that optimizes the transition from voxelization to rendering [S1, unofficial]. It is described in a graphics programming portfolio by Otávio Peixoto [S1, unofficial].

## Sources
[S1] Voxel Cone Tracing Renderer - Graphics Programming Portfolio, https://otaviopeixoto1.github.io/portfolio/vctgi/, fetched 2026-10-27 (unofficial)
