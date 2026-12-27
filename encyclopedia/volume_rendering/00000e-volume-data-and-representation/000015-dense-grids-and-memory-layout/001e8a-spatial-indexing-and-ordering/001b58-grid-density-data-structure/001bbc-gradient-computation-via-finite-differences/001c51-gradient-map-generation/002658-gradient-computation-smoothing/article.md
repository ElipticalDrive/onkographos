# Gradient Computation & Smoothing

Also called: Gradient Computation and Smoothing, Gradient Computation via Compute Shader with Box Filter Smoothing, RaycastVolume::generateGradients

## Overview
This method computes the spatial gradient field of a volumetric dataset on the GPU and applies spatial smoothing to reduce high-frequency noise in the resulting normal vectors [S1, unofficial]. It differs from on-the-fly calculation [On-the-fly Gradient Calculation](14194-on-the-fly-gradient-calculation.md) by precomputing and storing gradients in a texture, trading memory bandwidth for reduced per-ray computation, and from anisotropic correction [Gradient Correction for Anisotropic/Sheared Data](22586-gradient-correction-for-anisotropic-sheared-data.md) by operating in isotropic space without transformation decomposition [G].

## How it works
The method consists of two sequential compute shader passes: gradient estimation and box-filter smoothing [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A 3D volume texture containing scalar density values, bound as `GL_R8UI` to image unit 0 as read-only [S2, unofficial].
*   **Output:** A 3D gradient texture storing the smoothed gradient vectors, formatted as `GL_RG16F` with `GL_LINEAR` filtering and `GL_CLAMP_TO_BORDER` wrapping [S2, unofficial].

**Data Structures:**
1.  **Volume Texture:** 3D texture, internal format `GL_R8UI`, dimensions Not given in the sources [S2, unofficial].
2.  **Gradient Texture:** 3D texture, internal format `GL_RG16F`, dimensions matching the volume, filtering `GL_LINEAR`, wrapping `GL_CLAMP_TO_BORDER` [S2, unofficial].

**Algorithm Steps:**

1.  **Dispatch Gradient Compute Shader:** Bind the volume texture to image unit 0 as read-only, bind the gradient texture to image unit 1 as write-only, and dispatch compute threads with grid dimensions $\lceil D_x/8 \rceil \times \lceil D_y/8 \rceil \times \lceil D_z/8 \rceil$ [S2, unofficial].
2.  **Gradient Estimation:** For each voxel at coordinates $(x, y, z)$, compute the finite difference gradient [G]. Let $V(x,y,z)$ be the scalar value at the voxel [G]. The gradient $\mathbf{g} = (g_x, g_y, g_z)$ is calculated as:
    $$ g_x = V(x+1, y, z) - V(x-1, y, z) $$
    $$ g_y = V(x, y+1, z) - V(x, y-1, z) $$
    $$ g_z = V(x, y, z+1) - V(x, y, z-1) $$
    Boundary voxels clamp neighbor coordinates to the valid range $[0, D-1]$ [G]. Store the resulting vector in the gradient texture [S2, unofficial].
3.  **Dispatch Smoothing Compute Shader:** Bind the gradient texture to image unit 0 as read-write, and dispatch compute threads with the same grid size as the gradient pass [S2, unofficial].
4.  **Box Filter Smoothing:** For each voxel, replace its gradient vector with the average of the gradient vectors in its $3 \times 3 \times 3$ neighborhood [S1, unofficial]. Let $\mathbf{g}_{i,j,k}$ be the gradient at $(i,j,k)$ [G]. The smoothed gradient $\mathbf{g}'_{x,y,z}$ is:
    $$ \mathbf{g}'_{x,y,z} = \frac{1}{27} \sum_{dx=-1}^{1} \sum_{dy=-1}^{1} \sum_{dz=-1}^{1} \mathbf{g}_{x+dx, y+dy, z+dz} $$
    Neighbors outside the volume bounds are clamped to the boundary gradient [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradients(volume: list, dims: tuple) -> list:
    dx, dy, dz = dims
    gradients = [[[None] * dz for _ in range(dy)] for _ in range(dx)]
    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                xp = min(x + 1, dx - 1)
                xm = max(x - 1, 0)
                yp = min(y + 1, dy - 1)
                ym = max(y - 1, 0)
                zp = min(z + 1, dz - 1)
                zm = max(z - 1, 0)
                gx = volume[xp][y][z] - volume[xm][y][z]
                gy = volume[x][yp][z] - volume[x][ym][z]
                gz = volume[x][y][zp] - volume[x][y][zm]
                gradients[x][y][z] = (gx, gy, gz)
    return gradients

def smooth_gradients(gradients: list, dims: tuple) -> list:
    dx, dy, dz = dims
    smoothed = [[[None] * dz for _ in range(dy)] for _ in range(dx)]
    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                acc_x, acc_y, acc_z = 0.0, 0.0, 0.0
                for ox in range(-1, 2):
                    for oy in range(-1, 2):
                        for oz in range(-1, 2):
                            nx = min(max(x + ox, 0), dx - 1)
                            ny = min(max(y + oy, 0), dy - 1)
                            nz = min(max(z + oz, 0), dz - 1)
                            gx, gy, gz = gradients[nx][ny][nz]
                            acc_x += gx
                            acc_y += gy
                            acc_z += gz
                smoothed[x][y][z] = (acc_x / 27.0, acc_y / 27.0, acc_z / 27.0)
    return smoothed
```

**Parameters:**
*   **Box Filter Size:** $3 \times 3 \times 3$ [S1, unofficial].
*   **Work Group Size:** 8 (implied by `ceil(dim/8)` dispatch) [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Artifacts:** Clamping neighbors at boundaries creates a "hard edge" effect in the gradient field, potentially causing shading artifacts at the volume perimeter [G].

## Subtopics

### [On-the-fly Gradient Calculation](14194-on-the-fly-gradient-calculation.md)
On-the-fly gradient calculation computes surface normal vectors during the rendering pass by sampling neighboring volume data directly, avoiding the storage and transmission of precomputed normal maps. It solves the problem of excessive memory bandwidth usage when rendering large volume datasets that exceed video memory capacity. Unlike pre-computed normals, which offer faster rasterization if data fits in VRAM, this method trades increased rasterization cost for eliminated bus transfer costs, making it superior for out-of-core rendering scenarios.

### [Gradient Correction for Anisotropic/Sheared Data](22586-gradient-correction-for-anisotropic-sheared-data.md)
This method corrects gradients estimated from anisotropic or sheared volume data so that lighting calculations (diffuse/specular) are accurate, avoiding the computational cost of full 3D convolution. It sets itself apart from naive world-space correction by decomposing the transformation into a shear-scale and a rotation, reducing the multiplicative cost per gradient from 9 to 6 (or 3).

### 3D Gradient and Normal Computation
This variant computes 3D volume gradients, gradient magnitudes, Hessians, and normalized surface normals for shading, with optional Gaussian-like blurring [S3, unofficial]. It processes the volume in sub-volumes [S3, unofficial]. For each sub-volume, it allocates a gradient volume and a temporary float gradient buffer [S3, unofficial]. It calls `derivative3DVGH` to compute the raw gradients [S3, unofficial]. If `blurnorms` is enabled, it calls `blurV3D` with kernel weights `1.0, 0.3, 0.2, 0.1` applied along each axis for normal smoothing [S3, unofficial]. Finally, it scales and biases the normalized gradients into an unsigned char array of size $S_x \times S_y \times S_z \times 3$ [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as each voxel is processed a constant number of times (once for gradient, once for smoothing) [G].
*   **Memory Complexity:** The gradient texture requires $2 \times 2$ bytes per voxel ($4$ bytes total) for the `GL_RG16F` format [S2, unofficial].
*   **Performance:** The compute shader approach is highly parallel and efficient on modern GPUs [S1, unofficial]. The $3 \times 3 \times 3$ box filter is a simple average, which is fast to compute [S1, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Reduces noise in the gradient field, leading to smoother shading [S1, unofficial].
*   **Limitations:** Requires additional memory for the gradient texture [S2, unofficial]. Boundary artifacts may occur due to clamping [G].
*   **When to use:** Use when VRAM capacity allows storing the gradient texture and faster per-ray shading is required [S1, unofficial].
*   **When not:** Not given in the sources.

## Background
This method is implemented in the `VolumeRendering` and `StyleTransferFunction` projects by Jose Villegas, which use OpenGL 4.3+ and compute shaders for volume visualization [S1, unofficial]. A variant is referenced in the `simian-spacemonkey` project, which uses a more complex Gaussian-like blurring approach with sub-volume processing [S3, unofficial].

## Sources
[S1] jose-villegas/VolumeRendering, https://github.com/jose-villegas/VolumeRendering, fetched 2026-10-27 (unofficial)
[S2] jose-villegas/StyleTransferFunction, https://github.com/jose-villegas/StyleTransferFunction, fetched 2026-10-27 (unofficial)
[S3] ouyting/simian-spacemonkey, https://github.com/ouyting/simian-spacemonkey, fetched 2026-10-27 (unofficial)
