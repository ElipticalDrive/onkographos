# GPU Implementation for Tomography

Also called: CUDA optimization for tetrahedron tomography

## Overview
This method implements the forward and backprojection steps of tetrahedral mesh tomography on Graphics Processing Units (GPUs), specifically optimized for NVIDIA GTX 10XX architectures [S1]. It addresses the performance bottlenecks of unstructured mesh ray-tracing, where memory latency and thread divergence typically degrade parallel efficiency [S1]. Unlike CPU-based approaches or generic GPU volume renderers, this method leverages small square thread blocks (8x8) to hide memory latency through thread divergence and uses atomic operations for backprojection updates, avoiding the need for complex graph partitioning [S1].

## How it works

### Inputs and Outputs
*   **Inputs:** Detector grid dimensions ($N_x \times N_y$) [G]. Tetrahedral mesh geometry (vertices, faces, connectivity) [G]. Attenuation coefficient field [S1]. Ray origins and directions for each detector pixel [G].
*   **Outputs:** Forward projection: a 2D image where each pixel $p[i, j]$ contains the integrated attenuation along the ray [S1]. Backprojection: an updated volume mesh where each tetrahedron's attenuation coefficient is incremented by the ray contributions [S1].

### Data Structures
*   **Mesh Data:** The tetrahedral mesh is stored in GPU global memory, with the full mesh replicated in each GPU's memory for multi-GPU setups to avoid complex convex partitioning [S1].
*   **Ray Data:** Ray origins and directions are computed per thread [G].
*   **Atomic Variables:** Attenuation coefficients are stored in a flat array to support atomic updates [S1].

### Algorithm Steps

#### 1. Initialization
Each thread computes the ray for one detector pixel $p[i, j]$ [S1]. The algorithm requires finding the first intersecting tetrahedron to initialize the propagation loop; if none is found, the thread returns immediately [S1].

#### 2. Forward Projection (Ray Casting)
The forward projection is launched as a kernel where each thread computes the ray for one detector pixel $p[i, j]$ [S1].

1.  Initialize accumulated attenuation $P \leftarrow 0$ and a numerical tolerance $\epsilon \leftarrow 10^{-9}$ [S1].
2.  Read the initial intersecting tetrahedron index $i_{\text{now}}$ [S1].
3.  If $i_{\text{now}} = -1$, return $P$ [S1].
4.  While $i_{\text{now}} \neq -1$:
    *   While no valid intersection is found, scale $\epsilon \leftarrow \epsilon \times 10$ to handle numerical errors [S1].
    *   Compute intersection interval $[t_1, t_2]$ with tetrahedron $i_{\text{now}}$ [S1].
    *   If $t_2 = t_1$, check and swap if necessary [S1].
    *   Accumulate path contribution: $P \leftarrow P + (t_2 - t_1) \cdot \text{attenuation}[i_{\text{now}}]$ [S1].
    *   Find the exit face at $t_2$ and determine the neighboring tetrahedron [S1].
    *   Update $i_{\text{now}}$ to the neighbor's index; if no neighbor exists, set $i_{\text{now}} \leftarrow -1$ [S1].
5.  Write $P$ to $p[i, j]$ [S1].

#### 3. Backprojection
The backprojection updates the attenuation coefficients of the tetrahedra based on the projection data [S1].

1.  Launch the kernel in parallel, processing rays similarly to the forward projection [S1].
2.  For each intersected tetrahedron $i_{\text{now}}$, compute the path length $L = t_2 - t_1$ [S1].
3.  Update the attenuation coefficient using an atomic add operation: $\text{atomicAdd}(\&\text{attenuation}[i_{\text{now}}], L \cdot p[i, j])$ [S1].
4.  This handles race conditions when multiple threads update the same coefficients [S1]. Empirical tests show running backprojection with atomic writes performs best, likely because thread divergence hides the atomic writing latency [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Forward Projection Kernel
def forward_projection_kernel(mesh, rays, detector_width, detector_height):
    # Standard CUDA thread indexing
    i = 0  # threadIdx.x
    j = 0  # threadIdx.y
    if i >= detector_width or j >= detector_height:
        return 0.0

    ray_origin, ray_direction = rays[i, j]
    accumulated_attenuation = 0.0
    epsilon = 1e-9

    # Standard spatial query to find the first intersecting tetrahedron [G]
    current_idx = standard_spatial_query(ray_origin, ray_direction, mesh)
    if current_idx == -1:
        return 0.0

    while current_idx != -1:
        while True:
            # Standard robust ray-tetrahedron intersection using barycentric coordinates [G]
            t1, t2, exit_face = standard_ray_tetra_intersection(ray_origin, ray_direction, mesh.tetrahedra[current_idx], epsilon)
            if t1 is not None:
                break
            epsilon *= 10  # Scale tolerance for numerical stability [S1]

        if t2 == t1:
            t1, t2 = t2, t1  # Swap if necessary [S1]

        accumulated_attenuation += (t2 - t1) * mesh.attenuation[current_idx]

        # Standard adjacency lookup for the exit face [G]
        current_idx = mesh.get_neighbor(current_idx, exit_face)

    return accumulated_attenuation

# Backprojection Kernel
def backprojection_kernel(mesh, rays, detector_width, detector_height, projections):
    i = 0  # threadIdx.x
    j = 0  # threadIdx.y
    if i >= detector_width or j >= detector_height:
        return

    ray_origin, ray_direction = rays[i, j]
    projection_value = projections[i, j]
    epsilon = 1e-9

    current_idx = standard_spatial_query(ray_origin, ray_direction, mesh)
    if current_idx == -1:
        return

    while current_idx != -1:
        while True:
            t1, t2, exit_face = standard_ray_tetra_intersection(ray_origin, ray_direction, mesh.tetrahedra[current_idx], epsilon)
            if t1 is not None:
                break
            epsilon *= 10

        if t2 == t1:
            t1, t2 = t2, t1

        path_length = t2 - t1
        # Standard GPU atomic addition [G]
        atomic_add(mesh.attenuation, current_idx, path_length * projection_value)

        current_idx = mesh.get_neighbor(current_idx, exit_face)
```

### Parameters
*   **Block Size:** $8 \times 8$ threads per block. This size was found empirically to work best on GTX 10XX GPU models [S1].
*   **Precision:** Single precision (float32) is used for data storage and general arithmetic to maximize memory bandwidth and speed [S1]. However, the intersection code requires higher precision (double precision or robust single precision with epsilon checks) due to scale differences in tomography [S1].
*   **Epsilon:** A small value $\epsilon = 10^{-9}$ is used for numerical stability in intersection checks [S1].

### Edge Cases and Pitfalls
*   **Memory Latency:** Memory reads are up to two orders of magnitude slower than arithmetic operations [S1]. Unstructured meshes cause poor cache hit rates because adjacent rays do not necessarily read the same memory locations [S1].
*   **Thread Divergence:** High thread divergence is inherent in ray tracing unstructured meshes [S1]. The $8 \times 8$ block size helps hide this latency [S1].
*   **Double Precision:** Double precision is significantly slower (twice as slow) and has higher memory bandwidth requirements [S1]. It should be avoided for data storage but used for intersection calculations if necessary [S1].
*   **Race Conditions:** Backprojection requires atomic operations [S1]. While atomic writes can be slow, empirical tests show that running backprojection similarly to projection (with atomic writes) gives the best results, likely because thread divergence hides the atomic writing latency [S1].
*   **Multi-GPU:** Dividing the mesh among GPUs is challenging due to the need for convex pieces and similar computational cost [S1]. The recommended approach is to keep the full mesh in each GPU's memory and divide the projections [S1].

## Operating characteristics

### Time and Memory Complexity
*   **Time Complexity:** $O(N \cdot M)$, where $N$ is the number of rays (pixels) and $M$ is the average number of tetrahedra intersected per ray [G]. The complexity is dominated by memory access patterns rather than arithmetic operations [S1].
*   **Memory Complexity:** $O(T)$, where $T$ is the number of tetrahedra, as the entire mesh must fit in GPU memory [S1].

### Measured Performance
*   **Hardware:** Tested on NVIDIA GTX 10XX GPU models [S1].
*   **Performance:** The method achieves high performance by leveraging thread divergence to hide memory latency [S1]. The $8 \times 8$ block size provides optimal performance on the tested hardware [S1].

### Scaling
*   **Multi-GPU:** Projections are divided among GPUs, with each GPU holding the full mesh [S1]. This avoids the complexity of mesh partitioning but requires sufficient VRAM on each GPU [S1].
*   **Resolution:** Performance scales linearly with the number of pixels, assuming the mesh size remains constant [G].

### Strengths and Limitations
*   **Strengths:** Numerically robust intersection code [S1]. Efficient handling of unstructured meshes on GPUs [S1]. Simple multi-GPU implementation by replicating the mesh [S1].
*   **Limitations:** High memory bandwidth requirements due to unstructured data access [S1]. Double precision operations are slow, limiting the precision of intersection calculations if not carefully managed [S1]. Thread divergence can lead to idle threads, reducing efficiency [S1].

### When to Use
*   Use this method when working with unstructured tetrahedral meshes and requiring high-performance forward and backprojection on NVIDIA GPUs [S1].
*   Suitable for applications where the mesh size fits in GPU memory and the overhead of mesh partitioning is prohibitive [S1].

### When Not to Use
*   Avoid if the mesh is extremely large and cannot fit in GPU memory [S1].
*   Avoid if double precision is strictly required for all calculations, as it will significantly degrade performance [S1].

## Background

### Origin
The method is described in the paper "Numerically robust tetrahedron-based tomographic forward and backprojection" by Ander Biguri et al. [S1]. The paper presents a CUDA implementation optimized for GTX 10XX GPUs.

### History and Development
The work builds on previous research in tetrahedron-based tomography, focusing on numerical robustness and GPU acceleration [S1]. The authors identified memory latency and thread divergence as key bottlenecks and proposed specific optimizations to address them [S1].

### Where It Is Used
The method is used in medical imaging and industrial computed tomography (CT) where unstructured meshes are used to represent complex geometries [G]. The code is available on GitHub [S1].

## Sources

[S1] Numerically robust tetrahedron-based tomographic forward ..., https://eprints.soton.ac.uk/id/eprint/434721/1/ms.pdf, fetched 2026-11-01
