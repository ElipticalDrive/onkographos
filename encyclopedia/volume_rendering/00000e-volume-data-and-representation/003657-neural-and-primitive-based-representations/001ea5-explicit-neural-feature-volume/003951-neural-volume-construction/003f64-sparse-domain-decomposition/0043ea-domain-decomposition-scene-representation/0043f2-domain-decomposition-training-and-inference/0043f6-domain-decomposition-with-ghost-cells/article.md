# Domain Decomposition with Ghost Cells

Also called: Data Partitioning with Ghost Cells, Domain Decomposition Network

## Overview
This method extends the Domain Decomposition Training and Inference strategy by extending each network's spatial extent with overlapping ghost cells to mitigate boundary artifacts and visible seams during visualization [S1]. It distinguishes itself from the parent method by explicitly adding redundant boundary layers, which trades a slight reduction in learning capacity for improved visual continuity [S1].

## How it works
**Inputs and Outputs:**
- **Input:** Global volume domain dimensions, decomposition grid resolution ($I, J, K$), internal feature grid resolution per SRN, and ghost cell count ($G$) [S1].
- **Output:** A set of trained SRN models and feature grids, where each model's effective domain includes ghost cell extensions [S1].

**Data Structures:**
Each SRN maintains its own decoder and feature grids [S1]. The global domain is divided into an $I \times J \times K$ grid of bricks [S1]. Each SRN's feature grid is typically cubic (e.g., $32^3$) [S1]. The effective volume processed by an SRN comprises its core assigned brick plus $G$ overlapping ghost cells along each axis [S1].

**Numbered Steps:**
1. **Determine Decomposition Grid:** Choose integers $I, J, K$ for the number of networks along width, height, and depth [S1]. Select $I, J, K$ so the aspect ratio of the volume assigned to each network matches the aspect ratio of the SRN's internal feature grids (e.g., if feature grids are $32^3$, assign roughly cube-shaped volumes) [S1].
2. **Calculate Extents with Ghost Cells:** Pre-calculate the spatial extent for each network within the global volume, extending the boundaries of each assigned brick by $G$ cells along each axis to create overlaps with adjacent networks [S1].
3. **Data Partitioning:** Assign volumetric data to each network based on its extended extent, duplicating data within ghost cell regions across adjacent networks [S1].
4. **Parallel Training:** Train each SRN independently on its assigned data partition (including ghost cells) in parallel across available GPUs [S1].
5. **Inference/Rendering:** Query the appropriate SRN for a given 3D coordinate [S1]. If a coordinate falls within the ghost cell region of multiple networks, the implementation must define a resolution strategy (e.g., using the network whose core volume contains the point) [G]. Ghost cells ensure adjacent network outputs are more similar at boundaries, reducing visible seams [S1].

**Formulas:**
Not given in the sources.

**Parameters:**
- **Ghost Cell Count ($G$):** Number of overlapping cells along each axis [S1].
    - **Default:** 1 ghost cell for corner alignment [S1].
    - **Isosurface Extraction:** Up to 16 ghost cells to reduce seams [S1].
    - **Experimental Range:** 1 to 16 ghost cells [S1].

**Edge Cases and Pitfalls:**
- **Learning Capacity Reduction:** Increasing ghost cells increases the redundant volume each network must learn (e.g., from $256^3$ to $288^3$), reducing effective learning capacity and causing a PSNR drop of -1 dB when increasing from 1 to 16 ghost cells [S1].
- **Seam Removal:** Ghost cells do not guarantee complete seam removal; they only tend to reduce their effect by ensuring networks learn beyond the actual boundary [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_domain_decomposition(global_dims, I, J, K, ghost_cells):
    """
    Sets up the domain decomposition with ghost cells.
    Args:
        global_dims: Tuple (W, H, D) of global volume dimensions in voxels.
        I, J, K: Integers, number of networks along width, height, depth.
        ghost_cells: Integer, number of overlapping cells per axis.
    Returns:
        List of network configurations with core and effective extents.
    """
    networks = []
    for i in range(I):
        for j in range(J):
            for k in range(K):
                # Calculate core brick boundaries using integer division
                x_start = (i * global_dims[0]) // I
                x_end = ((i + 1) * global_dims[0]) // I
                y_start = (j * global_dims[1]) // J
                y_end = ((j + 1) * global_dims[1]) // J
                z_start = (k * global_dims[2]) // K
                z_end = ((k + 1) * global_dims[2]) // K
                
                # Extend by ghost cells, clamped to global volume bounds
                eff_x_start = max(0, x_start - ghost_cells)
                eff_x_end = min(global_dims[0], x_end + ghost_cells)
                eff_y_start = max(0, y_start - ghost_cells)
                eff_y_end = min(global_dims[1], y_end + ghost_cells)
                eff_z_start = max(0, z_start - ghost_cells)
                eff_z_end = min(global_dims[2], z_end + ghost_cells)
                
                networks.append({
                    'id': (i, j, k),
                    'core_extent': (x_start, x_end, y_start, y_end, z_start, z_end),
                    'effective_extent': (eff_x_start, eff_x_end, eff_y_start, eff_y_end, eff_z_start, eff_z_end),
                    'ghost_cells': ghost_cells
                })
    return networks

def query_network(networks, point):
    """
    Queries the appropriate network for a given 3D point.
    Ghost cells cause overlapping extents; tie-breaking is implementation-defined [G].
    """
    x, y, z = point
    for network in networks:
        ext = network['effective_extent']
        if (ext[0] <= x < ext[1] and ext[2] <= y < ext[3] and ext[4] <= z < ext[5]):
            return network
    return None
```

## Operating characteristics
- **Time Complexity:** Training time scales linearly with the number of networks ($I \cdot J \cdot K$) when executed sequentially on a single GPU, but scales efficiently across multiple GPUs [S1].
- **Memory Complexity:** Total memory is the sum of feature grids and decoder weights for all networks [S1]. Ghost cells increase the data volume each network processes during training, which reduces effective learning capacity per unique voxel [S1].
- **Performance:** Outperforms a single large model at the same storage size because each sub-model has its own decoder and feature grids [S1].
- **Strengths:** Handles data exceeding single-GPU memory without out-of-core I/O overhead; reduces boundary artifacts [S1].
- **Limitations:** Serial training on one GPU is slower; increasing ghost cells degrades PSNR due to reduced learning capacity [S1].

## Background
Introduced in the TVCG 2023 paper "Adaptively Placed Multi-Grid Scene Representation Networks for Large-Scale Data Visualization" [S1]. Developed to enable training on large-scale datasets (e.g., rotstrat at 250GB and channel at 450GB) that exceed standard GPU memory limits [S1]. Provides an efficient alternative to out-of-core training routines by partitioning data into bricks trained in parallel [S1].

## Sources
[S1] Adaptively Placed Multi-Grid Scene Representation Networks for Large-Scale Data Visualization, https://doi.org/10.1109/tvcg.2023.3327194, fetched 2026-10-26
