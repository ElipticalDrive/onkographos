# GPU Backprojection using OpenCL Image Textures

Also called: GPU-Image Backprojection, reconstructGPU_Image [S1, unofficial]

## Overview
This method accelerates the backprojection step of the Feldkamp-Davis-Kress (FDK) algorithm by storing pre-filtered projection data in OpenCL `image2d_t` objects to leverage hardware-accelerated interpolation [S1, unofficial]. It differs from [GPU Backprojection with Global Memory Buffer](4991-gpu-backprojection-with-global-memory-buffer.md) and [GPU Backprojection using OpenCL Buffers](5110-gpu-backprojection-using-opencl-buffers.md) by using the GPU's texture cache for sampling instead of manual bilinear interpolation in kernel code [S1, unofficial]. It builds on [Back-projection](2450-back-projection.md) and assumes pre-filtering has been performed on the CPU [S1, unofficial].

## How it works
The method processes each projection angle sequentially [S1, unofficial]. For each angle, the raw projection data is transposed, loaded into an OpenCL image object, and used to backproject into the volume buffer [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `projections`: `std::vector<float>` containing raw projection data [S1, unofficial].
- `P`: Number of projections [S1, unofficial].
- `W`, `H`: Detector width and height in pixels [S1, unofficial].
- `NX`, `NY`: Volume dimensions [S1, unofficial]. The volume is assumed to be cubic in X/Y, i.e., $NX \times NX \times NY$ [S1, unofficial].
- `voxelSize`: Physical size of a voxel (mm) [S1, unofficial].
- `pixelSize`: Physical size of a detector pixel (mm) [S1, unofficial].
- `sdd`: Source-to-Detector Distance (mm) [S1, unofficial].
- `sod`: Source-to-Object Distance (mm) [S1, unofficial].

**Outputs:**
- `volume`: `std::vector<float>` representing the reconstructed 3D volume, layout $[0..NX-1, 0..NX-1, 0..NY-1]$ [S1, unofficial].

### Data Structures
**OpenCL Image2D:**
- Channel Order: `CL_R` [S1, unofficial].
- Channel Data Type: `CL_FLOAT` [S1, unofficial].
- Image Type: `CL_MEM_OBJECT_IMAGE2D` [S1, unofficial].
- Width: `W` [S1, unofficial].
- Height: `H` [S1, unofficial].
- Row Pitch: `0` (native alignment) [S1, unofficial].

**Kernel Arguments:**
0: `cl_mem image` (projection) [S1, unofficial].
1: `cl_mem volumeBuffer` (output) [S1, unofficial].
2: `int W` [S1, unofficial].
3: `int H` [S1, unofficial].
4: `int NX` [S1, unofficial].
5: `int NY` [S1, unofficial].
6: `float voxelSize` [S1, unofficial].
7: `float pixelSize` [S1, unofficial].
8: `float sdd` [S1, unofficial].
9: `float sod` [S1, unofficial].
10: `float angle` [S1, unofficial].

### Steps
1. **Pre-filtering (CPU):** Apply FDK pre-filter (cone weighting and ramp filter) to the raw projections on the CPU before GPU processing [S1, unofficial].
2. **Data Transposition:** For each projection $p$, convert the data from column-major (`psrc[u * H + v]`) to row-major (`dest[v * W + u]`) to match the image texture layout [S1, unofficial].
3. **Loop over Projections:** Iterate $p$ from $0$ to $P-1$ [S1, unofficial].
    a. Calculate angle: $\theta = \frac{2\pi p}{P}$ [S1, unofficial].
    b. **Image Creation:** Create an OpenCL `image2d_t` from the transposed row-major data with flags `CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR` [S1, unofficial].
    c. **Kernel Execution:** Enqueue the backprojection NDRange kernel [S1, unofficial].
        - Global Size: $NX \times NX \times NY$ [S1, unofficial].
        - Each work-item $(x, y, z)$ computes the contribution of the current projection to that voxel [S1, unofficial].
    d. **Cleanup:** Release the image memory object [S1, unofficial].
4. **Final Scaling:** After reading the volume buffer back to the host, multiply every voxel by $\frac{\pi}{P}$ [S1, unofficial].

### Formulas
For each voxel $(x, y, z)$ and projection angle $\theta$:

$$
t = y \cos(\theta) - x \sin(\theta)
$$

$$
U = \text{sod} + y \sin(\theta) + x \cos(\theta)
$$

$$
u_{\text{proj}} = \text{sdd} \cdot \frac{t}{U}
$$

$$
v_{\text{proj}} = \text{sdd} \cdot \frac{z}{U}
$$

The contribution to the voxel is:

$$
\text{volume}[x, y, z] \leftarrow \text{volume}[x, y, z] + \text{filtered\_proj}(u_{\text{proj}}, v_{\text{proj}}) \cdot \frac{\text{sod}^2}{U^2}
$$

Where $\text{filtered\_proj}(u, v)$ is obtained via hardware bilinear interpolation from the OpenCL image object [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gpu_backprojection_image(projections, P, W, H, NX, NY, voxelSize, pixelSize, sdd, sod):
    # Initialize volume buffer (NX x NX x NY)
    volume = [0.0] * (NX * NX * NY)

    for p in range(P):
        # 1. Data Transposition: column-major to row-major
        proj_row_major = [0.0] * (W * H)
        for u in range(W):
            for v in range(H):
                src_idx = u * H + v
                dst_idx = v * W + u
                proj_row_major[dst_idx] = projections[p][src_idx]

        # 2. Calculate angle
        angle = 2.0 * math.pi * p / P

        # 3. Kernel Execution (simulated as nested loops)
        for x in range(NX):
            for y in range(NX):
                for z in range(NY):
                    t = y * math.cos(angle) - x * math.sin(angle)
                    U = sod + y * math.sin(angle) + x * math.cos(angle)

                    if U == 0.0:
                        continue

                    u_proj = sdd * t / U
                    v_proj = sdd * z / U

                    # Hardware interpolation of filtered projection
                    val = hardware_interpolate(proj_row_major, u_proj, v_proj, W, H)

                    # Accumulate with divergence weighting
                    weight = (sod * sod) / (U * U)
                    idx = x * (NX * NY) + y * NY + z
                    volume[idx] += val * weight

            # 4. Cleanup (simulated)
            # In OpenCL: clReleaseMemObject(image)

    # 5. Final Scaling
    scale = math.pi / P
    for i in range(len(volume)):
        volume[i] *= scale

    return volume

def hardware_interpolate(data, u, v, W, H):
    # [G] Standard bilinear interpolation matching OpenCL image2d_t sampling behavior
    # Clamp coordinates to valid pixel range
    u_clamped = max(0.0, min(float(W - 1), u))
    v_clamped = max(0.0, min(float(H - 1), v))

    u0 = int(math.floor(u_clamped))
    v0 = int(math.floor(v_clamped))
    fu = u_clamped - u0
    fv = v_clamped - v0

    # Row-major layout: index = v * W + u
    u1 = min(u0 + 1, W - 1)
    v1 = min(v0 + 1, H - 1)

    val00 = data[v0 * W + u0]
    val01 = data[v0 * W + u1]
    val10 = data[v1 * W + u0]
    val11 = data[v1 * W + u1]

    top = val00 * (1.0 - fu) + val01 * fu
    bottom = val10 * (1.0 - fu) + val11 * fu
    return top * (1.0 - fv) + bottom * fv
```

### Edge Cases and Pitfalls
- **Division by Zero:** If $U=0$, the ray originates from the source plane. Guard against division by zero [G].
- **Boundary Conditions:** If $(u_{\text{proj}}, v_{\text{proj}})$ falls outside detector bounds, hardware interpolation behavior is not specified in the sources [S1, unofficial]. Standard implementations clamp to zero or edge pixels [G].
- **Memory Management:** The image object must be released after each projection to avoid leaks, as a new image is created per angle [S1, unofficial].
- **Data Layout:** Projections must be transposed from column-major to row-major before image creation to match texture sampling expectations [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(P \cdot NX^2 \cdot NY)$ [G].
- **Memory Complexity:** $O(W \cdot H + NX^2 \cdot NY)$ [G].
- **Performance:** Often faster than buffer-based backprojection due to the GPU's texture cache handling interpolation, reducing global memory bandwidth pressure [S1, unofficial].
- **Scaling:** Scales linearly with the number of projections $P$ and volume voxels [G].
- **Strengths:** Efficient hardware interpolation; leverages GPU texture cache [S1, unofficial].
- **Limitations:** Requires pre-filtering on CPU; sequential projection processing limits parallelism across angles [S1, unofficial].
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
This method is part of a GPU-accelerated CT reconstruction toolkit [S1, unofficial]. It specifically targets the backprojection stage using OpenCL image textures [S1, unofficial]. Not given in the sources.

## Sources
[S1] hardik0001/ct-reconstruction-gpu, https://github.com/hardik0001/ct-reconstruction-gpu, fetched 2026-10-27 (unofficial)
