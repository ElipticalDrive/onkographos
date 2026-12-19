# Flexible Dual Grid Mesh Voxelization

Also called: CUDA Mesh-to-Flexible-Dual-Grid

## Overview
Flexible Dual Grid Mesh Voxelization determines the set of active sparse voxels intersected by a triangle mesh and solves a Quadratic Error Function (QEF) to compute dual vertex positions within those voxels [S1, unofficial]. It serves as the foundational occupancy and geometry reconstruction stage for the O-Voxel representation [S1, unofficial].

## How it works
**Inputs:**
*   `vertices`: Tensor of shape $(N, 3)$, float32, representing mesh vertices [S1, unofficial].
*   `faces`: Tensor of shape $(M, 3)$, int32 or long, representing triangle indices [S1, unofficial].
*   `grid_size`: Tensor of shape $(3)$, int32, specifying the resolution $(X, Y, Z)$ of the voxel grid [S1, unofficial].
*   `aabb`: Tensor of shape $(2, 3)$, float32, defining the axis-aligned bounding box $[min, max]$ of the voxel space. Default is $[-0.5, -0.5, -0.5]$ to $[0.5, 0.5, 0.5]$ [S1, unofficial].
*   `face_weight`: Float, weight for the face term in the QEF. Default: $1.0$ [S1, unofficial].
*   `boundary_weight`: Float, weight for the boundary term in the QEF. Default: $0.2$ [S1, unofficial].
*   `regularization_weight`: Float, weight for the regularization term in the QEF. Default: $1e-2$ [S1, unofficial].

**Outputs:**
*   `voxel_indices`: Tensor of occupied voxel coordinates [S1, unofficial].
*   `dual_vertices`: Tensor of dual vertex positions $(X, Y, Z)$ for each occupied voxel, representing the QEF solution [S1, unofficial].
*   `intersected`: Tensor indicating edge/face intersection flags [S1, unofficial].

**Data Structures:**
*   **Sparse Hashmap:** Used for efficient voxel lookup during occupancy and QEF accumulation [S1, unofficial].
    *   `hashmap_keys`: Tensor of size `capacity`. Dtype is `uint32` if total volume $< 2^{32}$, else `uint64` [S1, unofficial]. Initialized to maximum value [S1, unofficial].
    *   `hashmap_vals`: Tensor of size `capacity`, dtype `uint32`, storing accumulated QEF data or occupancy flags [S1, unofficial].

**Parameters:**
*   `face_weight`: Controls the influence of triangle faces on the dual vertex position [S1, unofficial].
*   `boundary_weight`: Controls the influence of triangle edges/boundaries [S1, unofficial].
*   `regularization_weight`: Prevents ill-conditioned QEF systems for isolated or degenerate voxels [S1, unofficial].

**Algorithm Steps:**

1.  **Input Validation and Normalization:**
    *   Ensure `vertices` is a 2D tensor with 3 columns and `faces` is a 2D tensor with 3 columns [S1, unofficial].
    *   Ensure both tensors are on the same device [S1, unofficial].
    *   Convert `vertices` to `float32` contiguous tensor and `faces` to `int32` contiguous tensor on the target device [S1, unofficial].
    *   Handle `voxel_size` and `grid_size` inputs [S1, unofficial]. If `voxel_size` is provided, it is converted to a 1D `float32` tensor [S1, unofficial]. If `grid_size` is provided, it is converted to a 1D `int32` tensor [S1, unofficial]. Metadata for these tensors must reside on the CPU to avoid implicit CUDA synchronization [S1, unofficial].

2.  **AABB and Grid Parameter Derivation:**
    *   If `aabb` is not provided, compute it from the min and max of `vertices` [S1, unofficial].
    *   If `voxel_size` is provided, adjust `aabb` to ensure integer grid alignment:
        $$ \text{padding} = \left\lceil \frac{\max(\mathbf{v}) - \min(\mathbf{v})}{\text{voxel\_size}} \right\rceil \cdot \text{voxel\_size} - (\max(\mathbf{v}) - \min(\mathbf{v})) $$
        $$ \min_{\text{new}} = \min_{\text{old}} - \frac{\text{padding}}{2}, \quad \max_{\text{new}} = \max_{\text{old}} + \frac{\text{padding}}{2} $$
    *   If `grid_size` is provided, adjust `aabb` similarly:
        $$ \text{padding} = \frac{\max(\mathbf{v}) - \min(\mathbf{v})}{\text{grid\_size} - 1} $$
        $$ \min_{\text{new}} = \min_{\text{old}} - \frac{\text{padding}}{2}, \quad \max_{\text{new}} = \max_{\text{old}} + \frac{\text{padding}}{2} $$
    *   If `voxel_size_cpu` is missing, compute it:
        $$ \text{voxel\_size} = \frac{\text{aabb}[1] - \text{aabb}[0]}{\text{grid\_size}} $$
    *   If `grid_size_cpu` is missing, compute it:
        $$ \text{grid\_size} = \text{round}\left(\frac{\text{aabb}[1] - \text{aabb}[0]}{\text{voxel\_size}}\right) $$

3.  **Coordinate Transformation:**
    *   Translate vertices to the local AABB space:
        $$ \mathbf{v}' = \mathbf{v} - \text{aabb}[0] $$
    *   Extract triangle vertices:
        $$ \mathbf{t}_i = \mathbf{v}'[\text{faces}[i]] $$

4.  **Occupancy and QEF Accumulation (CUDA Kernel):**
    *   Launch a CUDA kernel that iterates over triangles [S1, unofficial].
    *   For each triangle, determine intersected voxels within the `grid_range` [S1, unofficial].
    *   For each intersected voxel, accumulate QEF constraints into the sparse hashmap [S1, unofficial]. The QEF for a dual vertex $\mathbf{d}$ in a voxel is minimized:
        $$ \min_{\mathbf{d}} \sum_{i} w_i \| \mathbf{A}_i \mathbf{d} - \mathbf{b}_i \|^2 + \lambda_{reg} \| \mathbf{d} \|^2 $$
        where $\mathbf{A}_i, \mathbf{b}_i$ are derived from face normals and distances, and $w_i$ are the weights (`face_weight`, `boundary_weight`) [S1, unofficial].
    *   **Pitfall Handling:** To address CUDA FMA contraction issues in cross-product normal computation for nearly degenerate triangles (which can produce tiny non-zero normals amplified by normalization), use an aligned cross-normalize path [S1, unofficial].

5.  **Dual Vertex Solve:**
    *   For each occupied voxel in the hashmap, solve the accumulated linear system (QEF) to find the optimal dual vertex position $\mathbf{d}$ [S1, unofficial].
    *   Store $\mathbf{d}$ in `dual_vertices` [S1, unofficial].

6.  **Post-Processing and Sorting:**
    *   Serialize voxel indices to a sequence ID:
        $$ \text{vid} = \text{encode\_seq}(\text{voxel\_indices}) $$
    *   Compute sorting mapping:
        $$ \text{mapping} = \text{argsort}(\text{vid}) $$
    *   Apply mapping to `voxel_indices`, `dual_vertices`, and `intersected` to ensure alignment with material voxelization data [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def mesh_to_flexible_dual_grid(vertices, faces, grid_size=None, aabb=None, 
                               voxel_size=None, face_weight=1.0, 
                               boundary_weight=0.2, regularization_weight=1e-2):
    # 1. Input Validation and Normalization
    assert vertices.dim() == 2 and vertices.size(1) == 3, "vertices must be 2D with 3 columns"
    assert faces.dim() == 2 and faces.size(1) == 3, "faces must be 2D with 3 columns"
    assert vertices.device == faces.device, "tensors must be on the same device"
    assert voxel_size is not None or grid_size is not None, "voxel_size or grid_size must be provided"
    
    vertices = vertices.float().contiguous()
    faces = faces.to(torch.int32).contiguous()
    
    # 2. AABB and Grid Parameter Derivation
    if aabb is None:
        aabb_min = vertices.min(dim=0).values
        aabb_max = vertices.max(dim=0).values
        aabb = torch.stack([aabb_min, aabb_max], dim=0)
    aabb = aabb.clone()
    aabb_cpu = aabb.detach().cpu()
    
    if voxel_size is None:
        assert grid_size is not None
        voxel_size_cpu = ((aabb_cpu[1] - aabb_cpu[0]) / grid_size).to(dtype=torch.float32).contiguous()
    else:
        if isinstance(voxel_size, (list, tuple)):
            voxel_size_cpu = torch.tensor(voxel_size, dtype=torch.float32)
        else:
            voxel_size_cpu = voxel_size.to(dtype=torch.float32).contiguous()
            
    if grid_size is None:
        assert voxel_size_cpu is not None
        grid_size_cpu = ((aabb_cpu[1] - aabb_cpu[0]) / voxel_size_cpu).round().to(dtype=torch.int32).contiguous()
    else:
        if isinstance(grid_size, (list, tuple)):
            grid_size_cpu = torch.tensor(grid_size, dtype=torch.int32)
        else:
            grid_size_cpu = grid_size.to(dtype=torch.int32).contiguous()
            
    # Adjust AABB for padding/alignment
    if voxel_size is not None:
        span = aabb_cpu[1] - aabb_cpu[0]
        padding = torch.ceil(span / voxel_size_cpu) * voxel_size_cpu - span
        aabb_cpu[0] -= padding * 0.5
        aabb_cpu[1] += padding * 0.5
    elif grid_size is not None:
        span = aabb_cpu[1] - aabb_cpu[0]
        padding = span / (grid_size_cpu - 1)
        aabb_cpu[0] -= padding * 0.5
        aabb_cpu[1] += padding * 0.5
        
    # 3. Coordinate Transformation
    aabb_device = aabb_cpu.to(device=vertices.device)
    vertices_local = vertices - aabb_device[0].reshape(1, 3)
    triangles = vertices_local[faces]
    
    # 4. Occupancy and QEF Accumulation
    # [G] Launch CUDA kernel to iterate over triangles, determine intersected voxels within grid_range,
    # and accumulate QEF constraints into a sparse hashmap [S1, unofficial].
    # The QEF minimized per voxel is: min_d sum_i w_i ||A_i d - b_i||^2 + lambda_reg ||d||^2
    # where A_i, b_i are derived from face normals/distances, and w_i are weights.
    # A pitfall is CUDA FMA contraction in cross-product normal computation for nearly
    # degenerate triangles, which produces tiny non-zero normals amplified by normalization;
    # the implementation uses an aligned cross-normalize path to fix this [S1, unofficial].
    # Returns: voxel_indices, dual_vertices, intersected
    
    # 5. Dual Vertex Solve
    # [G] For each occupied voxel in the hashmap, solve the accumulated linear system (QEF)
    # to find the optimal dual vertex position d, and store d in dual_vertices [S1, unofficial].
    
    # 6. Post-Processing and Sorting
    # [G] Serialize voxel indices to a sequence ID and sort for alignment with material data [S1, unofficial].
    # vid = encode_seq(voxel_indices)
    # mapping = torch.argsort(vid)
    # voxel_indices = voxel_indices[mapping]
    # dual_vertices = dual_vertices[mapping]
    # intersected = intersected[mapping]
    
    return voxel_indices, dual_vertices, intersected
```

## Subtopics

### [Flexible Dual Grid Occupancy](3522-flexible-dual-grid-occupancy.md)
Computes only the set of sparse voxel coordinates intersected by a triangle mesh. It serves as the foundational occupancy stage for Flexible Dual Grid Mesh Voxelization. It differs from its sibling [O-Voxel](3835-o-voxel.md) by strictly returning only occupied indices without solving the Quadratic Error Function (QEF) for dual vertex positions or computing edge intersection data.

### [O-Voxel](3835-o-voxel.md)
A sparse, voxel-based native 3D representation designed for high-quality 3D generation and reconstruction. It utilizes a Flexible Dual Grid formulation to robustly represent surfaces with arbitrary topology, including non-manifold and open surfaces, and supports volumetric surface properties such as Physically-Based Rendering (PBR) material attributes. Unlike traditional field-based methods (e.g., Occupancy fields, SDFs), O-Voxel solves an enhanced Quadratic Error Function (QEF) to accurately capture sharp features and open boundaries without requiring watertight meshes. It builds on [Flexible Dual Grid Mesh Voxelization](2640-flexible-dual-grid-mesh-voxelization.md) by providing specific QEF weighting and data structures for this representation.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of triangles and the number of occupied voxels [S1, unofficial]. The dominant cost is the CUDA kernel execution for intersection testing and QEF accumulation [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of occupied voxels and the capacity of the sparse hashmap [S1, unofficial]. The hashmap size is determined by the volume of the AABB and grid resolution [S1, unofficial].
*   **Performance:** Benchmarked on a subdivided mesh (3.6M vertices / 10.3M faces) at resolution 512 [S1, unofficial]. The implementation achieves 85.9 ms (geometry) and 82.1 ms (material) on the tested GPU, compared to 113.9 ms and 102.2 ms for a reference CUDA implementation [S1, unofficial]. Memory usage is 1836.8 MB for the tested implementation vs 12959.4 MB for the reference [S1, unofficial].
*   **Accuracy:** Dual-vertex error (Dual RMS) for the original mesh is $9.1 \times 10^{-5}$ (old CUDA) and $1.66 \times 10^{-4}$ (reference CUDA) [S1, unofficial]. For subdivided meshes, Dual RMS is $1.16 \times 10^{-4}$ (old CUDA) and $2.08 \times 10^{-4}$ (reference CUDA) [S1, unofficial]. All rows have exact occupancy match and zero intersected-flag mismatch against the CPU implementation [S1, unofficial].
*   **Strengths:** High performance on GPU, exact parity with CPU implementation, handles non-manifold and open surfaces, supports arbitrary topology [S1, unofficial].
*   **Limitations:** Requires CUDA-capable hardware, memory usage can be high for very large grids, sensitive to numerical precision in degenerate triangles (mitigated by aligned cross-normalize path) [S1, unofficial].
*   **When to use:** When high-quality, topology-agnostic mesh voxelization is required for O-Voxel generation or other sparse voxel applications [S1, unofficial].
*   **When not to use:** When CPU-only execution is required, or when simple scalar occupancy (without dual vertices) is sufficient (use [Flexible Dual Grid Occupancy](3522-flexible-dual-grid-occupancy.md) instead) [S1, unofficial].

## Background
Flexible Dual Grid Mesh Voxelization is a CUDA implementation of the `mesh_to_flexible_dual_grid` algorithm, originally developed for the O-Voxel representation [S1, unofficial]. The goal is to reproduce the original CPU Flexible Dual Grid computation on GPU as closely as possible, including occupancy, QEF accumulation, boundary handling, and final dual-vertex solve semantics [S1, unofficial]. The implementation was influenced by `yuyujunjun/o-voxel-gpu` [S1, unofficial]. It addresses the need for efficient, bidirectional conversion between meshes and O-Voxels, supporting sparse voxel compression, serialization, and rendering [S1, unofficial].

## Sources
[S1] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
