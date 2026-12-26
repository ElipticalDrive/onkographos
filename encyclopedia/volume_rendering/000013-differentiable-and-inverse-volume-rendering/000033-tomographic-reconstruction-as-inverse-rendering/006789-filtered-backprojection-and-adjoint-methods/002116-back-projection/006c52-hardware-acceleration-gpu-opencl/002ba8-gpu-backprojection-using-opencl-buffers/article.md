# GPU Backprojection using OpenCL Buffers

Also called: Full GPU Path (Ramp Filter + Backprojection), GPU-Buffer Backprojection

## Overview
A GPU-accelerated tomographic reconstruction pipeline that performs filtered backprojection by storing projection data in OpenCL global memory buffers rather than image objects [S1, unofficial]. It implements a complete GPU pipeline performing ramp filtering on projections followed by backprojection [S1, unofficial].

## How it works
**Inputs:**
- `projections`: `std::vector<float>` of size $P \times W \times H$ stored in column-major layout (`psrc[u * H + v]` for each projection $p$) [S1, unofficial].
- `P`: Number of projections [S1, unofficial].
- `W`, `H`: Detector width and height in pixels [S1, unofficial].
- `NX`, `NY`: Volume dimensions ($NX \times NX \times NY$ voxels) [S1, unofficial].
- `voxelSize`: Voxel size in mm [S1, unofficial].
- `pixelSize`: Pixel size in mm [S1, unofficial].
- `sdd`: Source-to-detector distance in mm [S1, unofficial].
- `sod`: Source-to-object distance in mm [S1, unofficial].

**Outputs:**
- `std::vector<float>` representing the reconstructed volume of size $NX \times NX \times NY$ [S1, unofficial].

**Data Structures:**
- **Volume Buffer:** `cl_mem` with `CL_MEM_READ_WRITE`, size `sizeof(float) * volumeSize` where `volumeSize = NX * NX * NY` [S1, unofficial].
- **Projection Buffer:** `cl_mem` with `CL_MEM_READ_WRITE`, size `sizeof(float) * projSize` where `projSize = W * H` per projection [S1, unofficial].

**Steps:**
1. **Pre-filtering:** Apply FDK pre-filter (ramp filter) on CPU to raw projections [S1, unofficial].
2. **Volume Initialization:** Fill volume buffer with zeros using `clEnqueueFillBuffer` [S1, unofficial].
3. **Loop over projections:** For each projection $p$ from $0$ to $P-1$:
   a. Calculate angle: $\theta = 2.0f \times \pi \times p / P$ [S1, unofficial].
   b. **Data Transposition:** Convert projection data from column-major (`psrc[u * H + v]`) to row-major (`rowMajor[v * W + u]`) for memory coalescing in the kernel [S1, unofficial].
   c. **Kernel Execution:** Enqueue NDRange kernel with global size equal to `volumeSize` ($NX \times NX \times NY$) [S1, unofficial]. The kernel computes backprojection weights based on geometry and accumulates into the volume buffer [S1, unofficial].
4. **Final Scaling:** After reading the volume buffer back to host, multiply every voxel by `scale = M_PI / P` [S1, unofficial].

**Formulas:**
- Geometric mapping for rotation around the Y-axis:
  $$x' = x \cos(\theta) + z \sin(\theta)$$
  $$z' = -x \sin(\theta) + z \cos(\theta)$$
- Detector coordinates:
  $$u = sdd \cdot \frac{x'}{sod + z'} \quad \text{and} \quad v = sdd \cdot \frac{y}{sod + z'}$$
- Accumulation weighting factor for cone-beam divergence:
  $$\text{weight} = \frac{sod^2}{U^2}$$
  where $U$ is the distance from the source to the voxel [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def reconstruct_gpu_buffer(projections, P, W, H, NX, NY, voxelSize, pixelSize, sdd, sod):
    """
    Reconstructs volume using GPU backprojection with OpenCL buffers.
    Implements the exact steps from the source pipeline.
    """
    volume_size = NX * NX * NY
    proj_size = W * H
    volume = [0.0] * volume_size  # 2. Volume Initialization
    
    # 1. Pre-filtering: Apply FDK pre-filter on CPU to raw projections
    # (Sources do not provide the exact ramp filter implementation details)
    filtered_projections = projections
    
    # 3. Loop over projections
    for p in range(P):
        # 3a. Calculate angle
        angle = 2.0 * math.pi * p / P
        
        # 3b. Data Transposition: column-major (u*H+v) to row-major (v*W+u)
        row_major_proj = [0.0] * proj_size
        for u in range(W):
            for v in range(H):
                row_major_proj[v * W + u] = filtered_projections[p * proj_size + u * H + v]
        
        # 3c. Kernel Execution: Enqueue NDRange kernel with global size volume_size
        # Each work-item corresponds to a unique voxel (xi, yi, zi)
        for xi in range(NX):
            for yi in range(NY):
                for zi in range(NX):
                    # Geometric Mapping [G]
                    x = xi * voxelSize
                    y = yi * voxelSize
                    z = zi * voxelSize
                    x_rot = x * math.cos(angle) + z * math.sin(angle)
                    z_rot = -x * math.sin(angle) + z * math.cos(angle)
                    u_proj = sdd * x_rot / (sod + z_rot)
                    v_proj = sdd * y / (sod + z_rot)
                    
                    # Convert to pixel indices
                    u_idx = u_proj / pixelSize + (W - 1) / 2.0
                    v_idx = v_proj / pixelSize + (H - 1) / 2.0
                    
                    # Bilinear interpolation & Accumulation [G]
                    u0, u1 = int(math.floor(u_idx)), int(math.floor(u_idx)) + 1
                    v0, v1 = int(math.floor(v_idx)), int(math.floor(v_idx)) + 1
                    du = u_idx - u0
                    dv = v_idx - v0
                    
                    # Bounds check
                    if 0 <= u0 < W and 0 <= u1 < W and 0 <= v0 < H and 0 <= v1 < H:
                        i00 = row_major_proj[p * proj_size + v0 * W + u0]
                        i10 = row_major_proj[p * proj_size + v0 * W + u1]
                        i01 = row_major_proj[p * proj_size + v1 * W + u0]
                        i11 = row_major_proj[p * proj_size + v1 * W + u1]
                        val = ((i00 * (1 - du) + i10 * du) * (1 - dv) +
                               (i01 * (1 - du) + i11 * du) * dv)
                        
                        # Weighting factor for cone-beam divergence [G]
                        u_dist = math.sqrt(sod**2 + x_rot**2 + y**2)
                        weight = (sod**2) / (u_dist**2)
                        volume[zi * NX * NX + xi * NX + yi] += val * weight

    # 4. Final Scaling
    scale = math.pi / P
    result = [voxel * scale for voxel in volume]
    return result
```

**Edge Cases and Pitfalls:**
- **Precision:** Expected MSE < 1e-4 against CPU reference [S1, unofficial].
- **Boundaries:** Ensure `clEnqueueFillBuffer` is used correctly to zero-initialize the volume [S1, unofficial].
- **Memory:** Large volumes may exceed global memory limits; not given in the sources.

## Subtopics

### [GPU Backprojection using Local-Memory Tiling](5112-gpu-backprojection-using-local-memory-tiling.md)
A GPU-accelerated tomographic reconstruction variant that optimizes memory access patterns by tiling the Z-axis reconstruction loop using OpenCL local memory. It reduces global memory bandwidth pressure by reusing projection data across threads within a work-group, distinguishing it from the parent [GPU Backprojection using OpenCL Buffers](5110-gpu-backprojection-using-opencl-buffers.md) which relies solely on global memory buffers for projection storage.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** $O(NX^2 \times NY + W \times H)$ for volume and projection buffers [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Linear with number of projections and volume size [S1, unofficial].
- **Strengths:** Full GPU path for backprojection, avoids texture unit overhead [S1, unofficial].
- **Limitations:** Relies on global memory for projection data, which may cause bandwidth bottlenecks compared to local-memory tiling variants [S1, unofficial].
- **When to use:** Not given in the sources.
- **When not:** Not given in the sources.

## Background
Part of a suite of GPU reconstruction methods including CPU reference, image texture-based, and local-memory tiling variants [S1, unofficial].

## Sources
[S1] hardik0001/ct-reconstruction-gpu, https://github.com/hardik0001/ct-reconstruction-gpu, fetched 2026-10-27 (unofficial)
