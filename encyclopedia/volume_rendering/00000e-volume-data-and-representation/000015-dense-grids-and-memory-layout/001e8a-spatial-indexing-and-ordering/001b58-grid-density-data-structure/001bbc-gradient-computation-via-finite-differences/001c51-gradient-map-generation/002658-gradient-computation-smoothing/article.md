# Gradient Computation & Smoothing

Also called: Gradient Computation and Smoothing, Gradient Computation via Compute Shader with Box Filter Smoothing, RaycastVolume::generateGradients

## Overview
This method calculates volume gradients for lighting and shading, followed by spatial smoothing to reduce noise in the gradient field [S1, unofficial]. It pre-computes gradients in a texture to avoid per-fragment sampling overhead, trading memory bandwidth and an additional compute pass for faster rasterization [S3].

## How it works
**Inputs and Outputs:**
- Input: A 3D volume texture containing scalar voxel data (e.g., `GL_R8UI`) [S2, unofficial].
- Output: A 3D gradient texture storing the smoothed gradient vector for each voxel [S2, unofficial].

**Data Structures:**
- **Volume Texture:** 3D texture, read-only, format `GL_R8UI` [S2, unofficial].
- **Gradient Texture:** 3D texture, `GL_RG16F` (16-bit floating point per component), `magFilter GL_LINEAR`, `minFilter GL_LINEAR`, `wrapS/T/R GL_CLAMP_TO_BORDER`, `dataType GL_FLOAT` [S2, unofficial].

**Numbered Steps:**
1. **Gradient Computation Pass:**
   - Bind the volume texture to image unit 0 as read-only [S2, unofficial].
   - Bind the gradient texture to image unit 1 as write-only [S2, unofficial].
   - Dispatch a compute shader (`gradients.comp`) with grid size $\lceil D_x/8 \rceil \times \lceil D_y/8 \rceil \times \lceil D_z/8 \rceil$, where $D_x, D_y, D_z$ are the volume dimensions [S2, unofficial].
   - Each work group processes an $8 \times 8 \times 8$ block of voxels [S2, unofficial].
   - For each voxel $(x, y, z)$, compute the gradient using central finite differences [G]:
     $$ \nabla V = \begin{bmatrix} \frac{V(x+1, y, z) - V(x-1, y, z)}{2} \\ \frac{V(x, y+1, z) - V(x, y-1, z)}{2} \\ \frac{V(x, y, z+1) - V(x, y, z-1)}{2} \end{bmatrix} $$
   - Boundary conditions: For voxels on the boundary, use one-sided differences or clamp neighbors to the boundary value [G].
   - Store the gradient components in the gradient texture [S2, unofficial].
2. **Smoothing Pass:**
   - Bind the gradient texture to image unit 0 as read-write [S2, unofficial].
   - Dispatch a compute shader (`smooth_gradients.comp`) with the same grid size [S2, unofficial].
   - For each voxel, apply a $3 \times 3 \times 3$ box filter (average) to the gradient vector [G]:
     $$ \nabla V_{\text{smooth}}(x, y, z) = \frac{1}{27} \sum_{dx=-1}^{1} \sum_{dy=-1}^{1} \sum_{dz=-1}^{1} \nabla V(x+dx, y+dy, z+dz) $$
   - Boundary conditions: Clamp indices to the volume bounds [G].
   - Store the smoothed gradient back to the texture [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradients(volume: list[float], dims: tuple[int, int, int]) -> list[float]:
    grad = [0.0] * (dims[0] * dims[1] * dims[2] * 3)
    for z in range(dims[2]):
        for y in range(dims[1]):
            for x in range(dims[0]):
                vox_idx = z * dims[1] * dims[0] + y * dims[0] + x
                grad_idx = vox_idx * 3
                # X gradient
                if x > 0 and x < dims[0] - 1:
                    dx = (volume[vox_idx + 1] - volume[vox_idx - 1]) * 0.5
                elif x == 0:
                    dx = volume[vox_idx + 1] - volume[vox_idx]
                else:
                    dx = volume[vox_idx] - volume[vox_idx - 1]
                # Y gradient
                if y > 0 and y < dims[1] - 1:
                    dy = (volume[vox_idx + dims[0]] - volume[vox_idx - dims[0]]) * 0.5
                elif y == 0:
                    dy = volume[vox_idx + dims[0]] - volume[vox_idx]
                else:
                    dy = volume[vox_idx] - volume[vox_idx - dims[0]]
                # Z gradient
                if z > 0 and z < dims[2] - 1:
                    dz = (volume[vox_idx + dims[0] * dims[1]] - volume[vox_idx - dims[0] * dims[1]]) * 0.5
                elif z == 0:
                    dz = volume[vox_idx + dims[0] * dims[1]] - volume[vox_idx]
                else:
                    dz = volume[vox_idx] - volume[vox_idx - dims[0] * dims[1]]
                grad[grad_idx] = dx
                grad[grad_idx + 1] = dy
                grad[grad_idx + 2] = dz
    return grad

def smooth_gradients(grad: list[float], dims: tuple[int, int, int]) -> list[float]:
    smoothed = [0.0] * len(grad)
    stride_x = dims[0]
    stride_y = dims[0] * dims[1]
    for z in range(dims[2]):
        for y in range(dims[1]):
            for x in range(dims[0]):
                vox_idx = z * stride_y + y * stride_x + x
                grad_idx = vox_idx * 3
                sum_dx, sum_dy, sum_dz = 0.0, 0.0, 0.0
                count = 0
                for dz in range(-1, 2):
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            nx = max(0, min(dims[0] - 1, x + dx))
                            ny = max(0, min(dims[1] - 1, y + dy))
                            nz = max(0, min(dims[2] - 1, z + dz))
                            nvox_idx = nz * stride_y + ny * stride_x + nx
                            ngrad_idx = nvox_idx * 3
                            sum_dx += grad[ngrad_idx]
                            sum_dy += grad[ngrad_idx + 1]
                            sum_dz += grad[ngrad_idx + 2]
                            count += 1
                smoothed[grad_idx] = sum_dx / count
                smoothed[grad_idx + 1] = sum_dy / count
                smoothed[grad_idx + 2] = sum_dz / count
    return smoothed
```

**Parameters:**
- Box filter size: $3 \times 3 \times 3$ [S1, unofficial].
- Compute shader block size: $8 \times 8 \times 8$ (implied by dispatch calculation) [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Finite differences at volume boundaries require special handling (one-sided differences or clamping) [G].
- **Texture Format:** The cited implementation uses `GL_RG16F`, which stores two components per voxel [S2, unofficial]. Standard gradient computation yields three components $(dx, dy, dz)$ [G].

## Subtopics

### On-the-fly Gradient Calculation
A method to calculate normal vectors on the fly by sampling neighboring texels, avoiding storage of precomputed normals and reducing bandwidth usage [S3]. It sets itself apart from pre-computed gradients by eliminating the need for a separate gradient texture and compute pass, but increases rasterization cost [S3]. Choose this when memory bandwidth is a bottleneck or when the volume does not fit in video memory [S3]. It differs from the main method by trading memory bandwidth for rasterization cost [S3].

### 3D Gradient and Normal Computation
Computes 3D volume gradients, gradient magnitudes, Hessians, and normalized surface normals for shading, with optional Gaussian-like blurring [S4, unofficial]. It sets itself apart by providing a more comprehensive set of derivatives (including Hessians) and using a weighted Gaussian-like blur rather than a simple box filter [S4, unofficial]. Choose this when higher-order derivatives or smoother normals are required [S4, unofficial]. The blur kernel weights are 1.0, 0.3, 0.2, 0.1 applied along each axis [S4, unofficial]. The output is an unsigned char array of size $S_x \times S_y \times S_z \times 3$, storing normalized and bias-scaled gradient components per voxel [S4, unofficial].

## Operating characteristics
- **Time Complexity:** Gradient computation is $O(N)$ where $N$ is the number of voxels [G]. Smoothing is $O(27N)$ due to the $3 \times 3 \times 3$ filter [G].
- **Memory Complexity:** $O(N)$ for the gradient texture [G]. Using `GL_RG16F` requires 4 bytes per voxel (2 components $\times$ 2 bytes) [S2, unofficial].
- **Measured Performance:** Not given in the sources [G].
- **Scaling:** Scales linearly with volume size [G].
- **Strengths:** Pre-computed gradients allow for efficient per-fragment shading without repeated sampling [G]. Smoothing reduces noise [S1, unofficial].
- **Limitations:** Requires additional memory for the gradient texture [G]. The `GL_RG16F` format limits the gradient to 2 components in the cited implementation [S2, unofficial].
- **When to use:** When memory bandwidth is not the primary bottleneck and pre-computation is feasible [G].
- **When not to use:** When memory is extremely constrained or when on-the-fly calculation is preferred to avoid bandwidth costs of transferring normal maps [S3].

## Background
This method is part of GPU-accelerated volume rendering pipelines, specifically for raycasting with lighting [S1, unofficial]. The approach of using compute shaders for gradient calculation and smoothing is a common technique in modern real-time volume rendering to achieve high-quality lighting effects [S1, unofficial].

## Sources
[S1] jose-villegas/VolumeRendering, https://github.com/jose-villegas/VolumeRendering, fetched 2026-10-27 (unofficial)
[S2] jose-villegas/StyleTransferFunction, https://github.com/jose-villegas/StyleTransferFunction, fetched 2026-10-27 (unofficial)
[S3] Recent advances in hardware-accelerated volume rendering, https://doi.org/10.1016/s0097-8493(03)00146-8, fetched 2026-10-26
[S4] ouyting/simian-spacemonkey, https://github.com/ouyting/simian-spacemonkey, fetched 2026-10-27 (unofficial)
