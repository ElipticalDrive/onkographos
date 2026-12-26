# MPI Master-Slave Octree Volume Rendering

Also called: Octree-based Data Distribution, Parallel Pipeline with Octree-based Partitioning, Parallel Volume Rendering with MPI and Octree Traversal

## Overview
This method implements a parallel volume rendering architecture where input processors read data from a parallel file system, preprocess it, and distribute data blocks to rendering processors via a pipeline [S1]. It is distinguished from sibling methods like [MPI Parallel Slice-Based Volume Rendering](3827-mpi-parallel-slice-based-volume-rendering.md) by using a spatial octree encoding of the raw data to partition hexahedral elements, allowing for efficient traversal of empty space and one-time distribution of the octree subtree structure [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Raw volume data files (stored on a parallel file system), transfer function data (`tf1d`), volume metadata (dimensions `bmin`, `bmax`, `mmu_ratio`, file path) [S1][S2, unofficial].
*   **Outputs:** Rendered image frames, assembled from partial images contributed by slave processes [S1][S2, unofficial].

**Data Structures:**
*   **Octree Subtree:** A data structure representing a portion of the spatial domain. It is associated with a block of hexahedral elements and delivered to the assigned rendering processor only once at the beginning, as the structure remains constant across all time steps [S1].
*   **`vifo` (Volume Info):** Contains `Vector3i dims` (dimensions), `Vector3i blk_size` (block size), `Vector3f bmin` (bounding min), `Vector3f bmax` (bounding max), `float mmu_ratio`, and `string volume_file` [S2, unofficial].
*   **Image Buffer (`ibuf`):** A 2D array `ibuf[slave_size][ibuf_size]` where `ibuf_size = ceil(height / slave_size) * width * 3`. This stores partial images from each slave [S2, unofficial].
*   **Transfer Function Buffer (`tf1d_buf`):** A buffer of size `TF1D_BUF_SIZE` (10240 bytes) used to broadcast transfer function data [S2, unofficial].

**Steps:**
1.  **Preprocessing (Input Processors):** Generate a spatial octree encoding of the raw data in a one-time preprocessing step [S1]. Use the octree and a workload estimation method to distribute blocks of hexahedral elements among rendering processors [S1]. Each block is associated with a subtree of the global octree [S1]. Perform preprocessing calculations: quantization (32-bit to 8-bit), central differencing for gradient vectors (lighting), and one-side differencing for temporal domain enhancement [S1]. These tasks are conducted at input processors to avoid data replication and leverage parallel pipelining [S1].
2.  **Master Initialization (Master Process):** Parse command line arguments into a string `msg` containing volume dimensions (`bmin`, `bmax`), `mmu_ratio`, and volume file path [S2, unofficial]. Allocate `slave_argv` with this message [S2, unofficial]. Spawn `slave_size` instances of the slave renderer (`./VolumeRendererServer_slave`) using `MPI_Comm_spawn` [S2, unofficial].
3.  **Parameter Distribution:** Send the transfer function data (`tf1d`) to all slaves via `MPI_Bcast` [S2, unofficial].
4.  **Data Distribution (Input to Renderers):** Deliver the octree subtree associated with each block to the assigned rendering processor only once at the start [S1]. Use non-blocking send and receive operations for block distribution to overlap communication with computation [S1].
5.  **Rendering (Slave Processes):** Traverse the Octree (OTree) structure to find empty/non-empty blocks [S2, unofficial]. Compute ray segments intersecting non-empty blocks [S2, unofficial]. Render those segments and produce a partial image [S2, unofficial].
6.  **Image Assembly (Master Process):** Allocate `slave_request` and `slave_status` arrays for asynchronous MPI receives [S2, unofficial]. Receive partial images from slaves into `ibuf` [S2, unofficial]. Assemble the full image from `ibuf` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants from [S2, unofficial]
TF1D_BUF_SIZE = 10240
MSG_BUF_SIZE = 1024

def master_process():
    # 1. Parse arguments into msg string [S2, unofficial]
    msg = f"{bmin.x},{bmin.y},{bmin.z},{bmax.x},{bmax.y},{bmax.z},{mmu_ratio},{volume_file}"
    
    # 2. Spawn slaves [S2, unofficial]
    slave_argv = [msg]
    slave_size = 4  # Determined by performance requirements [S1]
    # Spawn slave_size instances of ./VolumeRendererServer_slave
    # slave_comm, slaves = Spawn("./VolumeRendererServer_slave", slave_argv, slave_size)
    
    # 3. Send transfer function [S2, unofficial]
    tf1d_buf = [0] * TF1D_BUF_SIZE
    # Load transfer function data into tf1d_buf
    # MPI_Bcast(tf1d_buf, TF1D_BUF_SIZE, MPI_CHAR, 0, MPI_COMM_WORLD)
    
    # 4. Allocate image buffer [S2, unofficial]
    height, width = 512, 512  # Determined by display requirements
    ibuf_size = math.ceil(height / slave_size) * width * 3
    ibuf = [[0] * ibuf_size for _ in range(slave_size)]
    slave_request = [None] * slave_size
    slave_status = [None] * slave_size
    
    # 5. Receive partial images [S2, unofficial]
    for i in range(slave_size):
        # Initiate receive into ibuf[i] from slave i with tag i
        # Irecv(ibuf[i], source=i, tag=i, request=slave_request[i])
        pass
    # Wait for all receives to complete
    # Waitall(slave_request, slave_status)
    
    # 6. Assemble full image from ibuf [S2, unofficial]
    full_image = assemble_image(ibuf, height, width, slave_size)
    return full_image

def slave_process():
    # 1. Receive metadata and transfer function [S2, unofficial]
    msg = receive_message()
    tf1d_buf = [0] * TF1D_BUF_SIZE
    # MPI_Bcast(tf1d_buf, TF1D_BUF_SIZE, MPI_CHAR, 0, MPI_COMM_WORLD)
    
    # 2. Parse volume info [S2, unofficial]
    vifo = parse_vifo(msg)
    
    # 3. Receive octree subtree and data block [S1]
    octree_subtree = receive_octree_subtree()
    data_block = receive_data_block()
    
    # 4. Render [S2, unofficial]
    partial_image = render_volume(data_block, octree_subtree, tf1d_buf, vifo)
    
    # 5. Send partial image back [S2, unofficial]
    # Send(partial_image, dest=0, tag=rank)
    return partial_image

def render_volume(data_block, octree_subtree, tf1d_buf, vifo):
    height, width = vifo.dims.y, vifo.dims.x
    ibuf_size = math.ceil(height / slave_size) * width * 3
    partial_image = [0.0] * ibuf_size
    
    # Calculate slice range for this slave [S2, unofficial]
    slice_height = math.ceil(height / slave_size)
    start_y = slave_rank * slice_height
    end_y = min(start_y + slice_height, height)
    
    for y in range(start_y, end_y):
        for x in range(width):
            # Ray origin and direction for pixel (x, y)
            origin = compute_ray_origin(x, y, vifo)
            direction = compute_ray_direction(x, y, vifo)
            
            # Compute ray bounds against bounding box [G]
            t_min, t_max = compute_ray_bbox_intersection(origin, direction, vifo.bmin, vifo.bmax)
            if t_min > t_max:
                continue
                
            # Step size from mmu_ratio [S2, unofficial]
            step = vifo.mmu_ratio
            
            # Front-to-back compositing loop [G]
            t = t_min
            alpha_accum = 0.0
            color = [0.0, 0.0, 0.0]
            
            while t < t_max:
                pos = [origin[i] + direction[i] * t for i in range(3)]
                # Traverse octree to find active block at pos
                if not octree_subtree.contains(pos):
                    t += step
                    continue
                    
                # Sample volume and transfer function
                density = sample_volume(data_block, pos)
                alpha = compute_alpha(density, tf1d_buf)
                color_rgb = compute_color(density, tf1d_buf)
                
                # Standard volume rendering accumulation [G]
                weight = alpha * math.exp(-alpha_accum)
                color = [color[i] + color_rgb[i] * weight for i in range(3)]
                alpha_accum += alpha
                
                t += step
            
            # Store result
            idx = (y - start_y) * width * 3 + x * 3
            partial_image[idx:idx+3] = color
            
    return partial_image
```

**Parameters:**
*   `TF1D_BUF_SIZE`: 10240 bytes [S2, unofficial].
*   `MSG_BUF_SIZE`: 1024 bytes [S2, unofficial].
*   `ibuf_size`: Calculated as `ceil(height / slave_size) * width * 3` [S2, unofficial].
*   `step`: Physical step size derived from `mmu_ratio` [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Data Replication:** Preprocessing must be conducted at input processors rather than rendering processors to avoid data replication, as input processors have access to all needed data [S1].
*   **Static Mesh:** The method assumes the mesh structure never changes throughout the simulation, allowing the octree to be generated once [S1].
*   **Ray Traversal Bounds:** Ray bounding box intersection must correctly handle negative direction components by swapping `t_min` and `t_max` before the loop, and the step loop must use `t += step` with a strict `< t_max` condition to prevent off-by-one sampling errors [G].
*   **Slice Distribution:** The `ceil(height / slave_size)` formula ensures all pixels are covered, but the last slave may process fewer rows if `height` is not evenly divisible by `slave_size` [S2, unofficial].

## Subtopics

### [MPI Collective Noncontiguous Read for Octree Data](10836-mpi-collective-noncontiguous-read-for-octree-data.md)
A file reading strategy using MPI-IO collective operations to read noncontiguous hexahedral cell data reconstructed from node data based on octree blocks.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Avoids data replication by preprocessing at input processors; efficient traversal of empty space via octree; one-time distribution of octree subtree reduces communication overhead for time-varying data [S1].
*   **Limitations:** Requires a parallel file system; assumes static mesh structure for octree generation [S1].
*   **When to use:** Large time-varying volume data where the spatial structure is static [S1].
*   **When not to use:** Dynamic mesh structures that change every time step [S1].

## Background
*   **Origin:** The method is described in "I/O Strategies for Parallel Rendering of Large Time-Varying Volume Data" by Hongfeng Yu, Kwan-Liu Ma & Joel Welling [S1].
*   **History:** The architecture is essentially a parallel pipeline that becomes most efficient as soon as all pipeline stages are filled [S1].
*   **Usage:** Used for parallel visualization of large time-varying volume data [S1].

## Sources
[S1] I/O Strategies for Parallel Rendering of Large Time-Varying Volume Data, https://doi.org/10.2312/egpgv/egpgv04/031-040, fetched 2026-10-26
[S2] hopexn/VolumeRenderingParallel, https://github.com/hopexn/VolumeRenderingParallel, fetched 2026-10-27 (unofficial)
