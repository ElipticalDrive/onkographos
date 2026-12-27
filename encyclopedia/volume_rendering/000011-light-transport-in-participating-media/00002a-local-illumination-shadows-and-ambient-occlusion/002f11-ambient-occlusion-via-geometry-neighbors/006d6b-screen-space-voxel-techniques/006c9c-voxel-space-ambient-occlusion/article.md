# Voxel-Space Ambient Occlusion

Also called: VSAO

## Overview
Voxel-Space Ambient Occlusion (VSAO) is a multiresolution, screen-space technique that computes ambient occlusion using a coarse voxel representation of scene geometry [S1, unofficial]. It improves upon standard G-buffer based techniques by avoiding artifacts such as haloing and is scalable to the level-of-detail desired by the user [S1, unofficial]. Unlike screen-space techniques that rely on depth comparisons or sphere approximations, VSAO assumes voxels are small objects and computes occlusion using an area rendering equation formulation [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   Screen-space geometry (G-buffer data) [S1, unofficial].
*   Camera parameters (up, right, at vectors; near and far planes) [S1, unofficial].
*   User-defined parameters:
    *   `screen_space_radius`: Radius in world space around the pixel for sampling [S1, unofficial].
    *   `num_samples`: Number of samples within a cosine-weighted hemisphere [S1, unofficial].
    *   `num_radii_steps`: Number of times each sample is used at different radii (if multiple-radii sampling is enabled) [S1, unofficial].

**Outputs:**
*   Ambient occlusion factor per pixel [S1, unofficial].

### Data Structures
The technique uses a voxel buffer to store occupancy information [S1, unofficial].
*   **Buffer Layout:** Four 128-bit integer buffers are used over the depth range [S1, unofficial].
*   **Bins:** This results in 512 bins between the near and far planes [S1, unofficial].
*   **Content:** Each bin represents a boolean value: `1` indicates the presence of geometry, `0` indicates absence [S1, unofficial].
*   **Voxel Geometry:** Voxels are generated within the viewing frustum, resulting in non-uniform voxels that mimic the shape of the frustum [S1, unofficial]. They are typically "stretched out" in the Z-direction (depth) compared to X and Y [S1, unofficial].

### Steps
1.  **Voxelization:** Voxelize screen-space geometry using a single-pass technique by Eisemann and Decorat [ED08] to generate a coarse representation of scene geometry [S1, unofficial].
2.  **Coordinate System Orientation:** Orient the voxel's coordinate system such that the camera's up vector is co-linear with the voxel's y-direction, the camera's right vector is co-linear with the x-direction, and the camera's at vector is co-linear with the z-direction [S1, unofficial].
3.  **Voxel Size Calculation:** Compute the world size of the front and back faces of the voxel by performing an inverse perspective transform on the pixel coordinates [S1, unofficial].
4.  **Side Area Calculation:** Compute the areas of the sides oriented along the z-axis of the voxel's coordinate system by dividing the region between the near and far plane into 512 equal bins [S1, unofficial].
5.  **Sample Generation:** Generate `num_samples` points within a cosine-weighted hemisphere centered at the surface point [S1, unofficial].
6.  **Projection:** Multiply the sample directions by the `screen_space_radius` and project them back to screen-space, noting the depth at each sample location [S1, unofficial].
7.  **Occupancy Query:** Query the voxel buffer to check for occupancy at each sample location [S1, unofficial].
8.  **Occlusion Contribution:** If a voxel is present at a sample location, calculate its contribution to ambient occlusion using the area formulation (Equation 8 below) [S1, unofficial].
9.  **Multiple-Radii Sampling (Optional):** If enabled, each cosine-weighted hemisphere sample is used multiple times at different radii (number of times set by user) [S1, unofficial]. Voxels closer to the point take higher precedence; samples at larger radii are ignored if a voxel is occupied at a smaller radius location for the same sample direction [S1, unofficial].
10. **Multiresolution Rendering:** Use a stencil-based screen-space multiresolution buffer to refine and render the final image [S1, unofficial]. Curvature and depth discontinuity metrics are used to identify appropriate sampling rates, with higher detail applied to crevices [S1, unofficial].

### Formula
The ambient occlusion contribution is derived from the area representation of the rendering equation [S1, unofficial]. The total ambient occlusion $AO$ is computed as [S1, unofficial]:

$$
AO = \frac{1}{N} \sum_{i=0}^{N-1} \frac{4\beta}{|x-y|^2} \frac{(N_x \cdot \theta_i) (N_y \cdot -\theta_i)}{V_p}
$$

Where:
*   $N$ is the number of samples [S1, unofficial].
*   $\beta$ is a constant [S1, unofficial].
*   $|x-y|$ is the distance between the point and the sample location [S1, unofficial].
*   $N_x$ and $N_y$ are the normals of the voxel surfaces contributing to occlusion [S1, unofficial].
*   $\theta_i$ is the direction of the $i$-th sample [S1, unofficial].
*   $V_p$ is the visibility of a point on the object [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __sub__(self, other):
        return vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s):
        return vec3(self.x * s, self.y * s, self.z * s)
    def __add__(self, other):
        return vec3(self.x + other.x, self.y + other.y, self.z + other.z)

def dot(a, b):
    return a.x * b.x + a.y * b.y + a.z * b.z

def cross(a, b):
    return vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)

def length_squared(v):
    return dot(v, v)

def normalize(v):
    l = math.sqrt(dot(v, v))
    return vec3(v.x / l, v.y / l, v.z / l) if l > 0 else vec3(0, 0, 0)

def compute_voxel_space_ao(surface_point, surface_normal, camera, voxel_buffer, 
                           screen_space_radius, num_samples, num_radii_steps):
    """
    Computes ambient occlusion for a surface point using voxel-space sampling.
    """
    total_occlusion = 0.0
    N = num_samples

    # Generate cosine-weighted hemisphere samples [G]
    samples = generate_cosine_weighted_hemisphere_samples(surface_normal, N)

    # Determine radii steps. Source does not specify spacing; using linear spacing [G]
    if num_radii_steps > 1:
        radii = [screen_space_radius * (i + 1) / num_radii_steps for i in range(num_radii_steps)]
    else:
        radii = [screen_space_radius]

    for sample_dir in samples:
        occluded = False
        for radius in radii:
            if occluded:
                break

            sample_world_pos = surface_point + sample_dir * radius
            screen_pos, sample_depth = project_to_screen(sample_world_pos, camera)

            # Map depth to one of 512 bins between near and far planes [S1, unofficial]
            bin_index = map_depth_to_bin(sample_depth, camera.near, camera.far, 512)

            # Map screen position to buffer index. Standard screen-space to 512-bin mapping [G]
            buf_idx = (int(screen_pos.x) + int(screen_pos.y) * camera.width) % 512

            # Check occupancy in the 4x128-bit buffer (flattened to 512 integers)
            occupied = check_voxel_occupancy(voxel_buffer, buf_idx, bin_index)

            if occupied:
                distance_sq = length_squared(sample_world_pos - surface_point)
                # Voxel normals correspond to the 6 faces aligned with camera axes [S1, unofficial]
                nx = camera.right
                ny = camera.up
                vp = 1.0  # Visibility is 1 if occupied [S1, unofficial]
                beta = 1.0  # Constant from source [S1, unofficial]

                contribution = (4.0 * beta / distance_sq) * (dot(nx, sample_dir) * dot(ny, -sample_dir)) / vp
                total_occlusion += contribution
                occluded = True
            # If not occupied, continue to next radius

    return total_occlusion / N

def generate_cosine_weighted_hemisphere_samples(normal, count):
    samples = []
    for _ in range(count):
        u = random.random()
        v = random.random()
        r = math.sqrt(u)
        theta = 2.0 * math.pi * v
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        z = math.sqrt(max(0.0, 1.0 - u))
        basis = create_basis(normal)
        samples.append(basis[0] * x + basis[1] * y + basis[2] * z)
    return samples

def create_basis(normal):
    up = vec3(0, 0, 1) if abs(normal.z) < 0.999 else vec3(1, 0, 0)
    tangent = normalize(cross(up, normal))
    bitangent = cross(normal, tangent)
    return [tangent, bitangent, normal]

def map_depth_to_bin(depth, near, far, num_bins):
    normalized = (depth - near) / (far - near)
    return max(0, min(num_bins - 1, int(normalized * num_bins)))

def check_voxel_occupancy(buffer, buf_idx, bin_idx):
    # Buffer is 4x128-bit integers. bin_idx // 128 gives integer index, bin_idx % 128 gives bit.
    int_idx = buf_idx * 4 + bin_idx // 128
    bit_idx = bin_idx % 128
    return (buffer[int_idx] >> bit_idx) & 1 == 1

def project_to_screen(point, camera):
    # Standard perspective projection [G]
    # Simplified matrix-vector multiplication for demonstration
    clip_x = camera.proj_m[0][0] * point.x + camera.proj_m[2][2] * point.z
    clip_y = camera.proj_m[1][1] * point.y
    clip_w = camera.proj_m[2][3] * point.z
    ndc_x = clip_x / clip_w
    ndc_y = clip_y / clip_w
    ndc_z = (camera.proj_m[2][2] * point.z + camera.proj_m[3][2]) / clip_w
    screen_x = (ndc_x + 1) * 0.5 * camera.width
    screen_y = (ndc_y + 1) * 0.5 * camera.height
    return vec3(screen_x, screen_y, ndc_z), ndc_z
```

### Edge Cases and Pitfalls
*   **Non-uniform Voxels:** Voxels are generated within the viewing frustum, resulting in non-uniform voxels that mimic the shape of the frustum [S1, unofficial]. They are usually "stretched out" in the Z-direction, having more depth than width or height [S1, unofficial]. This affects how ambient occlusion is calculated, as individual sides of voxels need to be projected onto the hemisphere [S1, unofficial].
*   **Buffer Size:** A single 128-bit integer buffer is insufficient for high-quality ambient occlusion [S1, unofficial]. Four 128-bit integer buffers (512 bins) are required [S1, unofficial].
*   **Precedence:** In multiple-radii sampling, voxels closer to the point take higher precedence [S1, unofficial]. Samples at larger radii are ignored if a voxel is occupied at a smaller radius location for the same sample direction [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples (`num_samples`) and the number of radii steps (`num_radii_steps`) [S1, unofficial]. The voxelization step is a single pass [S1, unofficial].
*   **Memory Complexity:** Requires four 128-bit integer buffers for the voxel representation, resulting in 512 bins [S1, unofficial].
*   **Performance:** The technique offers a significant quality increase with only a small performance hit compared to using fewer bins [S1, unofficial].
*   **Scalability:** The technique is scalable to the level-of-detail desired by the user via the number of samples and radii steps [S1, unofficial].
*   **Strengths:** Avoids haloing artifacts common in G-buffer based techniques [S1, unofficial]. Coarse geometry representation suffices due to the low frequency nature of ambient occlusion [S1, unofficial].
*   **Limitations:** Non-uniform voxels due to frustum shape may affect calculation accuracy [S1, unofficial]. Requires careful tuning of sampling rates using curvature and depth discontinuities [S1, unofficial].

## Background
Voxel-Space Ambient Occlusion was presented by Rajeev Penmat and Chris Wyman from the University of Iowa in a technical report (UICS-12-01) dated February 1, 2012 [S1, unofficial]. It extends the stencil-based multi-resolution technique by Nichols et al. by using curvature and depth discontinuities, as opposed to normal and depth discontinuities [S1, unofficial]. The voxelization step uses a technique by Eisemann and Decorat [ED08] [S1, unofficial]. The multiresolution approach is similar to that by Nichols and Wyman [NW0...] [S1, unofficial].

## Sources
[S1] DTIC ADA586797: Voxel-Space Ambient Occlusion, https://archive.org/details/DTIC_ADA586797, fetched 2026-10-26 (unofficial)
