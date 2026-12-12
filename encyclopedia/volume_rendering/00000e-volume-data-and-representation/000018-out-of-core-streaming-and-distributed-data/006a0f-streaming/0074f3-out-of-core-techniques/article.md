# Out-Of-Core Techniques

Also called: Out-of-Core Processing, Out-of-Core Strategies

## Overview
Out-of-core techniques partition volumetric data and/or computation to process subsets independently, thereby lowering in-core memory requirements when datasets exceed available main memory [S1]. Unlike in-core methods, they are designed for batch processing of large sequences and solve the I/O bottleneck inherent in large-scale volume rendering by ensuring only necessary data blocks are loaded [S1, 23536-out-of-core-rendering.md].

## How it works
**Inputs and Outputs:**
- Input: Large volumetric dataset and processing tasks (e.g., rendering, segmentation, PDE solvers, image registration, level set computation) [S1].
- Output: Processed data blocks or final visualization results [G].

**Data Structures:**
- **Bricked Representation:** Spatial subdivision of the volume into blocks, requiring on-the-fly ghost data generation at boundaries [S1].
- **Multi-resolution Hierarchy:** Tree of data blocks at varying resolutions for coarse-to-fine access and acceleration [S1].

**Steps:**
1. Partition the dataset and/or computation to process subsets independently [S1].
2. Access and prefetch data from storage (disk, network, GPU, or CPU memory) based on visibility or processing needs [S1].
3. Create on-the-fly ghost data for bricked representations to maintain continuity across block boundaries [S1].
4. Compute multi-resolution hierarchies or execute specific processing tasks on the loaded subsets [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def out_of_core_process(dataset, tasks):
    # Step 1: Partition dataset into spatial blocks (bricks)
    bricks = [dataset.get_subregion(i) for i in range(dataset.num_blocks)]
    
    # Step 2: Access and prefetch data for visible/needed bricks
    loaded_bricks = []
    for brick in bricks:
        data = brick.read_from_disk()
        loaded_bricks.append(data)
        
    # Step 3: Create on-the-fly ghost data for bricked representations
    for brick in loaded_bricks:
        neighbors = brick.get_neighbors(loaded_bricks)
        brick.halo = combine_edge_values(neighbors)
        
    # Step 4: Compute multi-resolution hierarchies or processing tasks
    results = []
    for brick in loaded_bricks:
        if 'rendering' in tasks:
            # Sources do not specify rendering implementation details [G]
            results.append(composite_rays(brick.data, brick.halo))
        elif 'segmentation' in tasks:
            # Sources do not specify segmentation implementation details [G]
            results.append(apply_threshold(brick.data))
        elif 'pde' in tasks:
            # Sources do not specify PDE solver implementation details [G]
            results.append(solve_gradient(brick.data, brick.halo))
            
    return results
```

**Parameters:**
- **Brick Size:** Not given in the sources.
- **Prefetch Depth:** Not given in the sources.

**Edge Cases and Pitfalls:**
- Not given in the sources.

## Subtopics

### [Out-of-Core Rendering](23536-out-of-core-rendering.md)
Out-of-core rendering is a strategy for visualizing volumetric datasets that exceed the capacity of main memory by subdividing the data in space and time into manageable blocks. It solves the I/O bottleneck inherent in large-scale volume rendering by ensuring only necessary data blocks are loaded from disk, while simultaneously improving the efficiency of space-leaping techniques by allowing entire blocks to be skipped based on pixel opacity or temporal inactivity. Unlike in-core methods, it is not interactive and is designed for batch processing of large sequences.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Proportional to the size of the processed subsets, independent of the total dataset size [S1].
- **Strengths:** Enables processing of datasets that exceed main memory capacity by partitioning data and computation [S1].
- **Limitations:** Not given in the sources.
- **When to Use:** Large-scale volume visualization where data exceeds main memory capacity [S1].
- **When Not to Use:** Not given in the sources.

## Background
Out-of-core techniques originated from the need to handle datasets that could not fit into main memory [S1]. Silva et al. [SCC* 02] provided a comprehensive overview of out-of-core methods for visualization and graphics [S1]. Subsequent research focused on specific aspects such as data access [PF02], prefetching [CKS03], ghost data generation for bricked representations [ILC10], and multi-resolution hierarchy computation [HBJP12] [S1]. These methods are applicable at all stages of the visualization pipeline [S1].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
