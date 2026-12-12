# Flexible Dual Grid Mesh Voxelization

Also called: CUDA Mesh-to-Flexible-Dual-Grid

## Overview
Flexible Dual Grid Mesh Voxelization determines the set of active sparse voxels intersected by a triangle mesh and solves an enhanced Quadratic Error Function (QEF) to compute dual vertex positions within those voxels [S1, unofficial]. It serves as the foundational occupancy and geometry reconstruction stage, whereas its sibling [O-Voxel](3835-o-voxel.md) builds upon this method by providing specific QEF weighting and data structures for volumetric surface properties and non-manifold topology support [S1, unofficial]. It differs from [Flexible Dual Grid Occupancy](3522-flexible-dual-grid-occupancy.md) by not only returning occupied indices but also solving the QEF for dual vertex positions [S1, unofficial].

## How it works
**Inputs:**
*   `vertices`: Tensor of shape $(N, 3)$, float32, representing mesh vertices [S1, unofficial].
*   `faces`: Tensor of shape $(M, 3)$, long or int32, representing triangle indices [S1, unofficial].
*   `grid_size`: Integer or tuple of 3 integers, defining the resolution of the voxel grid [S1, unofficial].
*   `aabb`: List or tensor of shape $(2, 3)$, defining the axis-aligned bounding box $[min\_xyz, max\_xyz]$ [S1, unofficial]. Default is $[-0.5, -0.5, -0.5]$ to $[0.5, 0.5, 0.5]$ [S1, unofficial].
*   `face_weight`: Float, weight for the face term in QEF [S1, unofficial].
*   `boundary_weight`: Float, weight for the boundary term in QEF [S1, unofficial].
*   `regularization_weight`: Float, weight for the regularization term in QEF [S1, unofficial].

**Outputs:**
*   `voxel_indices`: Tensor of occupied voxel coordinates [S1, unofficial].
*   `dual_vertices`: Tensor of dual vertex positions solved via QEF [S1, unofficial].
*   `intersected`: Tensor indicating edge/face intersection flags [S1, unofficial].

**Data Structures:**
*   **Hashmap:** Used for sparse voxel lookup [S1, unofficial].
    *   `hashmap_keys`: Tensor of size `capacity` with dtype `uint32` if volume $< 2^{32}$, else `uint64`, initialized to maximum value [S1, unofficial].
    *   `hashmap_vals`: Tensor of size `capacity` with dtype `uint32` [S1, unofficial].

**Algorithm Steps:**

1.  **Input Validation and Normalization:**
    *   Ensure `vertices` and `faces` are 2D tensors with 3 columns [S1, unofficial].
    *   Ensure both tensors are on the same device [S1, unofficial].
    *   Convert `vertices` to `float32` contiguous tensor on the target device [S1, unofficial].
    *   Convert `faces` to `int32` contiguous tensor on the target device [S1, unofficial].
    *   Handle `voxel_size` and `grid_size` inputs [S1, unofficial]. If `voxel_size` is provided, it is converted to a 1D `float32` tensor on CPU first to avoid implicit CUDA synchronization, then moved to the device [S1, unofficial]. If `grid_size` is provided, it is converted to an `int32` tensor [S1, unofficial].

2.  **AABB Derivation and Padding:**
    *   If `aabb` is not provided, compute `min_xyz` and `max_xyz` from the bounding box of `vertices` [S1, unofficial].
    *   If `voxel_size` is provided:
        *   Compute padding: $padding = \lceil \frac{max\_xyz - min\_xyz}{voxel\_size} \rceil \times voxel\_size - (max\_xyz - min\_xyz)$ [S1, unofficial].
        *   Adjust bounds: $min\_xyz \leftarrow min\_xyz - \frac{padding}{2}$, $max\_xyz \leftarrow max\_xyz + \frac{padding}{2}$ [S1, unofficial].
    *   If `grid_size` is provided:
        *   Compute padding: $padding = \frac{max\_xyz - min\_xyz}{grid\_size - 1}$ [S1, unofficial].
        *   Adjust bounds: $min\_xyz \leftarrow min\_xyz - \frac{padding}{2}$, $max\_xyz \leftarrow max\_xyz + \frac{padding}{2}$ [S1, unofficial].
    *   Stack `min_xyz` and `max_xyz` into the `aabb` tensor [S1, unofficial].

3.  **Grid Parameter Derivation:**
    *   If `voxel_size` is missing, compute it: $voxel\_size = \frac{aabb[1] - aabb[0]}{grid\_size}$ [S1, unofficial].
    *   If `grid_size` is missing, compute it: $grid\_size = \text{round}\left(\frac{aabb[1] - aabb[0]}{voxel\_size}\right)$ [S1, unofficial].
    *   Prepare arguments for the CUDA kernel:
        *   `voxel_size_arg`: List of floats from `voxel_size` [S1, unofficial].
        *   `grid_range_arg`: List `[0, 0, 0]` concatenated with integers from `grid_size` [S1, unofficial].

4.  **Coordinate Transformation:**
    *   Translate vertices to the AABB local coordinate system: $v' = v - aabb[0]$ [S1, unofficial].
    *   Extract triangle positions: $triangles = vertices[faces]$ [S1, unofficial].

5.  **Occupancy and QEF Accumulation (CUDA Kernel):**
    *   The kernel `intersect_occ_cuda` processes triangles [S1, unofficial].
    *   For each triangle, determine intersected voxels [S1, unofficial].
    *   Accumulate QEF terms for each intersected voxel:
        *   **Face Term:** Based on the triangle plane equation [S1, unofficial].
        *   **Boundary Term:** Based on edge intersections [S1, unofficial].
        *   **Regularization Term:** Based on the regularization weight [S1, unofficial].
    *   *Pitfall Handling:* To address CUDA FMA contraction in cross-product based normal computation which can produce tiny non-zero normals for nearly degenerate triangles (amplified by normalization), the implementation uses an aligned cross-normalize path [S1, unofficial].

6.  **Dual Vertex Solve:**
    *   For each occupied voxel, solve the accumulated QEF to find the optimal dual vertex position [S1, unofficial].

7.  **Sorting and Serialization:**
    *   Compute sequence ID: $vid = \text{encode\_seq}(voxel\_indices)$ [S1, unofficial].
    *   Compute mapping: $mapping = \text{argsort}(vid)$ [S1, unofficial].
    *   Apply mapping to `voxel_indices`, `dual_vertices`, and `intersected` to ensure alignment for subsequent geometry and material voxelization steps [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def mesh_to_flexible_dual_grid(vertices, faces, grid_size=None, aabb=None, 
                               voxel_size=None, face_weight=1.0, 
                               boundary_weight=0.2, regularization_weight=1e-2):
    device = vertices.device
    assert vertices.dim() == 2 and vertices.size(1) == 3
    assert faces.dim() == 2 and faces.size(1) == 3
    assert vertices.device == faces.device
    
    # Normalize inputs
    vertices = vertices.to(dtype=torch.float32, device=device, contiguous())
    faces = faces.to(dtype=torch.int32, device=device, contiguous())
    
    # Handle AABB
    if aabb is None:
        min_xyz = vertices.min(dim=0).values
        max_xyz = vertices.max(dim=0).values
        aabb = torch.stack([min_xyz, max_xyz], dim=0)
    else:
        if isinstance(aabb, list):
            aabb = torch.tensor(aabb, dtype=torch.float32, device='cpu')
        elif isinstance(aabb, torch.Tensor):
            assert not aabb.is_cuda, "CUDA inputs require CPU aabb or explicit grid_size to avoid implicit CUDA sync"
            aabb = aabb.detach().to(dtype=torch.float32, device='cpu')
        aabb = aabb.to(device=device)
        
    # Handle voxel_size and grid_size
    voxel_size_cpu = None
    grid_size_cpu = None
    
    if voxel_size is not None:
        if isinstance(voxel_size, float):
            voxel_size = [voxel_size, voxel_size, voxel_size]
        if isinstance(voxel_size, (list, tuple)):
            voxel_size_cpu = torch.tensor(voxel_size, dtype=torch.float32, device='cpu')
        elif isinstance(voxel_size, torch.Tensor):
            assert not voxel_size.is_cuda, "voxel_size Tensor metadata must be on CPU"
            voxel_size_cpu = voxel_size.to(dtype=torch.float32, device='cpu').contiguous()
        voxel_size = voxel_size_cpu.to(device=device).contiguous()
        assert voxel_size.dim() == 1 and voxel_size.size(0) == 3
        
    if grid_size is not None:
        if isinstance(grid_size, int):
            grid_size = [grid_size, grid_size, grid_size]
        if isinstance(grid_size, (list, tuple)):
            grid_size_cpu = torch.tensor(grid_size, dtype=torch.int32, device='cpu')
        elif isinstance(grid_size, torch.Tensor):
            grid_size_cpu = grid_size.to(dtype=torch.int32, device='cpu').contiguous()
            
    # Derive missing parameters
    if voxel_size_cpu is None:
        assert grid_size_cpu is not None
        voxel_size_cpu = ((aabb[1] - aabb[0]) / grid_size_cpu).to(dtype=torch.float32, device='cpu').contiguous()
        voxel_size = voxel_size_cpu.to(device=device).contiguous()
        
    if grid_size_cpu is None:
        assert voxel_size_cpu is not None
        grid_size_cpu = ((aabb[1] - aabb[0]) / voxel_size_cpu).round().to(dtype=torch.int32, device='cpu').contiguous()
        grid_size = grid_size_cpu.to(device=device).contiguous()
        
    # Adjust AABB with padding
    if voxel_size is not None:
        padding = torch.ceil((aabb[1] - aabb[0]) / voxel_size) * voxel_size - (aabb[1] - aabb[0])
        aabb[0] -= padding * 0.5
        aabb[1] += padding * 0.5
    elif grid_size is not None:
        padding = (aabb[1] - aabb[0]) / (grid_size - 1)
        aabb[0] -= padding * 0.5
        aabb[1] += padding * 0.5
        
    # Prepare kernel arguments
    voxel_size_arg = [float(x) for x in voxel_size_cpu.tolist()]
    grid_range_arg = [0, 0, 0] + [int(x) for x in grid_size_cpu.tolist()]
    
    # Transform vertices to AABB local space
    vertices_local = vertices - aabb[0].reshape(1, 3)
    triangles = vertices_local[faces]
    
    # Sources do not provide the exact C++/CUDA extension call signature; this invokes _C.intersect_occ_cuda
    voxel_indices, dual_vertices, intersected = torch.empty(0), torch.empty(0), torch.empty(0)
    
    # Compute sequence ID for serialization alignment
    # Sources do not provide the exact encode_seq implementation; this invokes o_voxel.serialize.encode_seq
    vid = torch.argsort(torch.argsort(voxel_indices))  # Placeholder for encode_seq logic
    mapping = torch.argsort(vid)
    voxel_indices = voxel_indices[mapping]
    dual_vertices = dual_vertices[mapping]
    intersected = intersected[mapping]
    
    return voxel_indices, dual_vertices, intersected
```

## Subtopics

### [Flexible Dual Grid Occupancy](3522-flexible-dual-grid-occupancy.md)
Computes the set of sparse voxel coordinates intersected by a triangle mesh. It differs from [O-Voxel](3835-o-voxel.md) by strictly returning only occupied indices without solving the QEF for dual vertex positions or computing edge intersection data. Choose this when only occupancy is needed.

### [O-Voxel](3835-o-voxel.md)
A sparse, voxel-based native 3D representation for high-quality 3D generation and reconstruction. It utilizes a Flexible Dual Grid formulation to robustly represent surfaces with arbitrary topology, including non-manifold and open surfaces, and supports volumetric surface properties such as Physically-Based Rendering (PBR) material attributes. Unlike traditional field-based methods (e.g., Occupancy fields, SDFs), O-Voxel solves an enhanced Quadratic Error Function (QEF) to accurately capture sharp features and open boundaries without requiring watertight meshes. It builds on [Flexible Dual Grid Mesh Voxelization](2640-flexible-dual-grid-mesh-voxelization.md) by providing specific QEF weighting and data structures for this representation. Choose this for full surface reconstruction with material attributes.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of triangles and occupied voxels [G]. The dominant cost is the CUDA kernel execution for intersection and QEF accumulation [S1, unofficial].
*   **Memory Complexity:** Linear with respect to the number of occupied voxels and the hashmap capacity [G]. The hashmap uses `uint32` or `uint64` keys and `uint32` values [S1, unofficial].
*   **Measured Performance:** On a subdivided mesh with 3.6M vertices and 10.3M faces, the implementation achieves 85.9 ms (vs 113.9 ms for reference CUDA) with 1836.8 MB memory usage (vs 12959.4 MB for reference CUDA) [S1, unofficial].
*   **Accuracy:** Dual-vertex error (Dual RMS) for the original mesh is $9.1 \times 10^{-5}$ (old CUDA) and $1.66 \times 10^{-4}$ (reference CUDA) [S1, unofficial]. For subdivided mesh, Dual RMS is $1.16 \times 10^{-4}$ (old CUDA) and $2.08 \times 10^{-4}$ (reference CUDA) [S1, unofficial].
*   **Strengths:** Exact occupancy match and zero intersected-flag mismatch against CPU implementation [S1, unofficial]. Efficient memory usage compared to reference implementations [S1, unofficial]. Handles non-manifold and open surfaces [S1, unofficial].
*   **Limitations:** Requires CUDA-capable hardware [S1, unofficial]. Precision issues with nearly degenerate triangles are mitigated but require specific handling (aligned cross-normalize path) [S1, unofficial].
*   **When to use:** When high-performance, GPU-accelerated voxelization of triangle meshes is required, especially for O-Voxel generation or flexible dual grid representations [S1, unofficial].
*   **When not to use:** When CPU-only execution is required, or when only simple occupancy (without dual vertices) is needed, in which case [Flexible Dual Grid Occupancy](3522-flexible-dual-grid-occupancy.md) may be more appropriate [S1, unofficial].

## Background
The Flexible Dual Grid method was originally implemented on CPU [S1, unofficial]. This CUDA implementation, `mesh_to_flexible_dual_grid`, aims to reproduce the original CPU computation on GPU, including occupancy, QEF accumulation, boundary handling, and final dual-vertex solve semantics [S1, unofficial]. The implementation was influenced by `yuyujunjun/o-voxel-gpu` [S1, unofficial]. It is part of the O-Voxel ecosystem, which provides instant bidirectional conversion between Meshes and O-Voxels, along with tools for sparse voxel compression, serialization, and rendering [S1, unofficial].

## Sources
[S1] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
