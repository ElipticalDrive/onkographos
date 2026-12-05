# MPI Parallelization for Volume Rendering

Also called: MPI Decomposition of AMRKDTree, Parallel AMRKDTree Traversal, yt MPI volume rendering

## Overview
This method parallelizes direct volume ray casting by decomposing the Adaptive Mesh Refinement (AMR) data structure (specifically the AMRKDTree) across multiple MPI processes, allowing each process to traverse only its assigned portion of the volume [S1, S2]. It differs from sibling methods like [OpenMP Parallelization](18350-openmp-parallelization.md), which parallelizes ray traversal within a single process, by distributing the spatial data domain itself [G]. The method is characterized by a tree-reduction compositing step where each process renders a full image plane, which are then alpha-blended together [S1, S2].

## How it works

### Inputs and Outputs
*   **Inputs**: AMR dataset containing hierarchical grid structures [S1, S2]. Camera parameters defining ray origins and directions [G]. Transfer function mapping scalar volume values to color and opacity [G]. Number of available MPI tasks [S1, S2].
*   **Outputs**: Final composited image plane containing RGB color and alpha channel [S1, S2].

### Data Structures
*   **AMRKDTree**: A hierarchical tree structure representing the AMR volume, decomposed such that each MPI task is assigned a disjoint subset of tree nodes (bricks) [S1, S2].
*   **Image Plane**: A 2D array of size $W \times H$ (width $\times$ height) storing accumulated color and opacity, held entirely in memory by each MPI task [S1, S2].

### Algorithm Steps

1.  **Task Count Validation**:
    If the number of available MPI tasks is not a power of 2, the largest power of 2 below that number is used, and the remaining cores are idle [S1, S2].

2.  **Parallel AMRKDTree Construction and Decomposition**:
    The global AMRKDTree is constructed in parallel, where each MPI task only needs to know about the part of the tree it will traverse [S1, S2]. The tree is decomposed into balanced partitions, and each MPI task receives the subset of tree nodes assigned to it [S1, S2].

3.  **Local Ray Casting**:
    Once the AMRKDTree is constructed, each MPI task begins the rendering phase until all its bricks are completed [S1, S2]. Each MPI task reads data only for the portion of the volume assigned to it [S1, S2]. For each pixel, a ray is defined, intersected with the volume bounding box, and traversed against the local AMRKDTree partition [G]. Volume data is sampled at intersection points, optical properties are computed via a transfer function, and front-to-back compositing updates the local image plane buffer [G].

4.  **Tree Reduction (Compositing)**:
    At that point, each MPI task has a full image plane [S1, S2]. A tree reduction is used to construct the final image, using alpha blending to add the images together at each reduction phase [S1, S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from mpi4py import MPI
import math

def mpi_volume_rendering(comm, amr_data, camera, transfer_function, image_width, image_height):
    """
    Parallel volume rendering using MPI decomposition of AMRKDTree.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Step 1: Task Count Validation
    # If size is not a power of 2, the largest power of 2 below that number is used,
    # and the remaining cores are idle [S1, S2].
    if size == 0:
        return np.zeros((image_height, image_width, 4))
    p_eff = 2 ** int(math.floor(math.log2(size)))

    # Idle tasks must participate in the reduction to avoid deadlock [G]
    local_image = np.zeros((image_height, image_width, 4), dtype=np.float32)

    if rank < p_eff:
        # Step 2: Parallel AMRKDTree Construction and Decomposition
        # The tree is decomposed into balanced partitions. Each task receives its subset [S1, S2].
        nodes = list(amr_data.global_tree.nodes)
        local_tree_partition = [nodes[i] for i in range(len(nodes)) if i % p_eff == rank]

        # Step 3: Local Ray Casting
        # Each MPI task holds the entire image plane [S1, S2].
        local_image = np.zeros((image_height, image_width, 4), dtype=np.float32)

        for y in range(image_height):
            for x in range(image_width):
                ray_origin, ray_direction = camera.get_ray(x, y)
                acc_color = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                acc_alpha = 0.0
                t_min = (amr_data.bounds.min - ray_origin) / ray_direction
                t_max = (amr_data.bounds.max - ray_origin) / ray_direction
                t_near = max(np.min(t_min), np.min(t_max))
                t_far = min(np.max(t_min), np.max(t_max))
                t = t_near
                step_size = 0.5  # Standard sampling step [G]

                while t < t_far:
                    point = ray_origin + t * ray_direction
                    brick = None
                    for b in local_tree_partition:
                        if b.contains(point):
                            brick = b
                            break
                    if brick is not None:
                        v_val = brick.data[brick.index_at(point)]
                        c, a = transfer_function(v_val)
                        acc_color = acc_color + (1.0 - acc_alpha) * c
                        acc_alpha = acc_alpha + (1.0 - acc_alpha) * a
                        if acc_alpha >= 1.0:
                            break
                    t += step_size

                local_image[y, x, 0] = acc_color[0]
                local_image[y, x, 1] = acc_color[1]
                local_image[y, x, 2] = acc_color[2]
                local_image[y, x, 3] = acc_alpha

    # Step 4: Tree Reduction
    # Use a tree reduction to construct the final image, using alpha blending
    # to add the images together at each reduction phase [S1, S2].
    send_buffer = local_image.copy()
    for step in range(int(math.log2(p_eff))):
        partner = rank ^ (1 << step)
        if partner < p_eff:
            if rank < partner:
                comm.Send(send_buffer, dest=partner, tag=0)
                recv_buffer = np.zeros_like(send_buffer)
                comm.Recv(recv_buffer, source=partner, tag=0)
                alpha_a = send_buffer[:, :, 3:4]
                alpha_b = recv_buffer[:, :, 3:4]
                color_a = send_buffer[:, :, :3]
                color_b = recv_buffer[:, :, :3]
                weight_b = 1.0 - alpha_a
                new_color = color_a + weight_b * color_b
                new_alpha = alpha_a + weight_b * alpha_b
                send_buffer[:, :, :3] = new_color
                send_buffer[:, :, 3:4] = new_alpha
            else:
                recv_buffer = np.zeros_like(send_buffer)
                comm.Recv(recv_buffer, source=partner, tag=0)
                alpha_a = send_buffer[:, :, 3:4]
                alpha_b = recv_buffer[:, :, 3:4]
                color_a = send_buffer[:, :, :3]
                color_b = recv_buffer[:, :, :3]
                weight_b = 1.0 - alpha_a
                new_color = color_a + weight_b * color_b
                new_alpha = alpha_a + weight_b * alpha_b
                send_buffer[:, :, :3] = new_color
                send_buffer[:, :, 3:4] = new_alpha
    return send_buffer
```

### Parameters and Typical Values
*   **Image Resolution**: Resolutions $> 2048^2$ cause significant memory pressure [S1, S2].
*   **MPI Tasks**: Must be a power of 2 ($1, 2, 4, 8, \dots$). Non-power-of-2 counts result in idle cores [S1, S2].

### Edge Cases and Pitfalls
*   **Non-Power-of-2 Tasks**: If the number of available MPI processes is not a power of 2, the system uses the largest power of 2 less than or equal to the count. The remaining cores remain idle [S1, S2].
*   **Memory Bottleneck**: Each MPI task holds the entire image plane in memory. For large resolutions (e.g., $> 2048^2$), this can exhaust available RAM, limiting the maximum number of MPI tasks that can be used simultaneously [S1, S2].
*   **Communication Overhead**: The tree reduction step requires exchanging full image planes between tasks. For very large images, this communication cost can become significant [S1, S2].

## Operating characteristics
*   **I/O Efficiency**: Each task reads only its assigned portion of the volume, reducing disk bandwidth contention [S1, S2].
*   **Memory Limitation**: The requirement for each task to hold the full image plane limits scalability to high resolutions or large task counts [S1, S2].
*   **Task Count Constraint**: The power-of-2 constraint can lead to resource underutilization on clusters with arbitrary core counts [S1, S2].
*   **When to use**: Large AMR datasets where I/O bandwidth is the primary bottleneck. Clusters with a power-of-2 number of available cores. Resolutions $\le 2048^2$ to avoid memory exhaustion [S1, S2].
*   **When not to use**: Very high-resolution rendering ($> 2048^2$) on memory-constrained nodes. Clusters with non-power-of-2 core counts where efficiency is critical [S1, S2].
*   **Time Complexity**: Not given in the sources.
*   **Scaling**: Not given in the sources.

## Background
*   **Origin**: This method is implemented in the `yt` framework, a Python-based analysis and visualization toolkit for astrophysical simulations [S1, S2].
*   **History**: The parallelization strategy was developed to handle the massive datasets generated by adaptive mesh refinement simulations in astrophysics. It leverages the AMRKDTree structure, which is native to `yt`'s data handling [S1, S2].
*   **Usage**: Primarily used in scientific visualization of astrophysical fluid dynamics, where AMR data is common and I/O performance is critical [S1, S2].

## Sources

[S1] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S2] https://yt-project.org/docs/dev/visualizing/volume_rendering.html#volume-rendering-components, https://yt-project.org/docs/dev/visualizing/volume_rendering.html, fetched 2026-10-29
