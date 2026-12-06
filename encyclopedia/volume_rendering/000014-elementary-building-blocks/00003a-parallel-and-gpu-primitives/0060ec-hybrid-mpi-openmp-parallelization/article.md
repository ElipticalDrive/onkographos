# Hybrid MPI + OpenMP Parallelization
Also called: Hybrid Parallelization, MPI+OpenMP Volume Rendering, yt hybrid parallel volume rendering

## Overview
Hybrid MPI + OpenMP parallelization combines message-passing across distributed nodes with shared-memory threading on SMP nodes to leverage large supercomputing resources for volume rendering [S1, S2]. It balances computational load against memory constraints inherent to the rendering pipeline by adjusting the ratio of MPI tasks to OpenMP threads [S1, S2].

## How it works
**Inputs and Outputs:**
- **Inputs:** Simulation dataset (e.g., AMRKDTree bricks), rendering parameters (image plane resolution, camera position), and hardware topology ($N_{node}$, $cores\_per\_node$) [S1, S2].
- **Outputs:** Rendered image plane stored in memory [S1, S2].

**Data Structures:**
- **Image Plane:** A 2D array of pixel values where each MPI task stores the *entire* image plane in its local memory [S1, S2].
- **Task Configuration:** Defined by the tuple $(N_{mpi}, N_{mp})$, where $N_{mpi}$ is the number of MPI processes and $N_{mp}$ is the number of OpenMP threads per process [S2].

**Parameters:**
- $N_{mpi}$: Number of MPI tasks [S2].
- $N_{mp}$: Number of OpenMP threads per MPI task [S2].
- $P$: Total number of available CPU cores [S1, S2].
- $N_{node}$: Number of SMP nodes [S1, S2].
- $cores\_per\_node$: Number of cores per node [S1, S2].
- $OMP\_NUM\_THREADS$: Environment variable controlling default OpenMP thread count [S1, S2].
- `num_threads`: Keyword argument in the `snapshot()` function to override `OMP_NUM_THREADS` [S1, S2].

**Numbered Steps:**
1. **Topology Analysis:** Determine the total number of cores $P$ and the node structure ($N_{node}$, $cores\_per\_node$) of the target hardware [S1, S2].
2. **Configuration Selection:** Choose $N_{mpi}$ and $N_{mp}$ such that $N_{mpi} \times N_{mp} = P$ [S1, S2].
   - If the simulation contains many grids or AMRKDTree bricks, increase $N_{mpi}$ to distribute the spatial data partitioning [S1, S2].
   - If the image plane resolution is large (specifically $> 2048^2$), decrease $N_{mpi}$ and increase $N_{mp}$ to prevent memory exhaustion, as each MPI task holds the full image plane [S1, S2].
3. **Environment Setup:** Set the environment variable `OMP_NUM_THREADS` to $N_{mp}$ or pass `num_threads=N_{mp}` to the rendering function [S1, S2].
4. **MPI Initialization:** Launch $N_{mpi}$ MPI processes across the available nodes [S1, S2].
5. **Thread Launch:** Within each MPI process, spawn $N_{mp}$ OpenMP threads to execute the volume rendering kernel [S1, S2].
6. **Execution:** The threads collaboratively render the volume. Since each MPI task stores the entire image plane, no inter-process synchronization is required for image assembly, but memory usage scales linearly with $N_{mpi}$ [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_hybrid_parallelization(n_node, cores_per_node, image_res):
    """
    Determine optimal N_mpi and N_mp based on hardware and workload.
    """
    P = n_node * cores_per_node
    if image_res > 2048:
        n_mp = cores_per_node
        n_mpi = n_node
    else:
        n_mpi = n_node
        n_mp = cores_per_node
    assert n_mpi * n_mp == P
    return n_mpi, n_mp

def run_volume_render(n_mpi, n_mp, dataset):
    """
    Execute hybrid parallel volume rendering.
    """
    import os
    os.environ['OMP_NUM_THREADS'] = str(n_mp)
    # MPI processes are launched externally via mpiexec
    # Each rank executes the rendering kernel with n_mp threads
    image_plane = render_volume(dataset, n_mp)
    return image_plane

def render_volume(dataset, num_threads):
    # Standard volume rendering kernel executed by OpenMP threads
    # The sources do not specify the exact compositing algorithm [G]
    image_plane = allocate_image_plane()
    for pixel in image_plane:
        ray = cast_ray(pixel, dataset)
        pixel.value = composite_ray(ray, dataset)
    return image_plane

def allocate_image_plane():
    return [[0.0 for _ in range(width)] for _ in range(height)]

def cast_ray(pixel, dataset):
    return Ray(origin=pixel.origin, direction=pixel.direction)

def composite_ray(ray, dataset):
    alpha, color = 0.0, [0.0, 0.0, 0.0]
    for sample in ray.samples:
        density = sample.value
        alpha += density * (1.0 - alpha)
        color += sample.color * density * (1.0 - alpha)
        if alpha >= 1.0: break
    return color
```

**Edge Cases and Pitfalls:**
- **Memory Limits:** If $N_{mpi}$ is too high for large image planes ($>2048^2$), the system may run out of memory because every MPI task duplicates the entire image plane [S1, S2].
- **Desktop/Laptop Use:** On single-node machines with limited cores, pure OpenMP is often preferable to MPI due to lower overhead [S1, S2].
- **Topology Awareness:** Incorrect mapping of MPI tasks to sockets/nodes can degrade performance. Users must understand the hardware topology [S1, S2].

## Operating characteristics
- **Scaling:** Scales effectively on supercomputers when the dataset contains many grids or AMRKDTree bricks, allowing increased $N_{mpi}$ [S1, S2]. Scaling is constrained by memory limits when image planes exceed $2048^2$ resolution, requiring decreased $N_{mpi}$ and increased $N_{mp}$ [S1, S2].
- **Strengths:** Leverages existing MPI infrastructure for distributed data and OpenMP threading for shared-memory speedup [S1, S2].
- **Limitations:** High memory footprint for high-resolution images due to full image plane duplication per MPI task; pure OpenMP is preferable on laptops or desktops [S1, S2].

## Background
This method is documented in the `yt` project's visualization documentation, specifically regarding volume rendering on supercomputing resources [S1, S2]. It enables the combination of two parallelization methods to leverage large supercomputing resources [S1, S2].

## Sources
[S1] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S2] https://yt-project.org/docs/dev/visualizing/volume_rendering.html#volume-rendering-components, https://yt-project.org/docs/dev/visualizing/volume_rendering.html, fetched 2026-10-29
