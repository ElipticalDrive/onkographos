# GPU-based Shear-Warp

Also called: GPU Shear-Warp, Shear-Warp on the GPU

## Overview
GPU-based Shear-Warp is a hardware-accelerated implementation of the Shear-Warp algorithm [S1, unofficial]. It solves the problem of efficient real-time volume rendering by decomposing the viewing transformation into a 3D shear, a projection, and a 2D warp, utilizing vertex and fragment shaders to perform these operations in parallel [S1, unofficial]. Unlike traditional CPU-based implementations, this method leverages graphics hardware to achieve interactive frame rates, though it is generally slower than GPU-based Ray Marching for equivalent image quality [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume data (opacity values) stored in a 3D texture; view parameters (modelview and projection matrices) [S1, unofficial].
*   **Output:** A final 2D image rendered to the screen [S1, unofficial].

**Data Structures:**
*   **3D Texture:** Stores opacity values and precomputed normals for each voxel [S1, unofficial]. The volume is represented as a set of $n$ quadrilaterals along the z-axis, where $n$ is the number of slices [S1, unofficial].
*   **Vertex Coordinates:** Each vertex of a slice quadrilateral has texture coordinates where one component $d$ is defined as $d = \text{sliceNumber} / \text{sliceCount}$, representing the slice index in the 3D texture [S1, unofficial].

**Parameters:**
*   **Sampling Rate ($s$):** The number of virtual slices inserted between successive input slices using linear interpolation to improve visual quality [S1, unofficial]. Typical sampling rate values range from 1 to 20 [S1, unofficial].
*   **Lighting Model:** Phong shading is used, requiring ambient ($k_a$), diffuse ($k_d$), and specular ($k_s$) coefficients [S1, unofficial].

**Steps:**

1.  **Preprocessing:**
    *   Read opacity values from storage [S1, unofficial].
    *   Estimate normals for each voxel $(x, y, z)$ using a simple gradient approach based on neighboring opacity values [S1, unofficial]:
        $$ n(x, y, z) = \frac{1}{2} \begin{pmatrix} op(x + 1, y, z) - op(x - 1, y, z) \\ op(x, y + 1, z) - op(x, y - 1, z) \\ op(x, y, z + 1) - op(x, y, z - 1) \end{pmatrix} $$
    *   Store opacity and normals in GPU memory as a 3D texture [S1, unofficial].

2.  **Pass 1 (Shearing and Shading):**
    *   Construct the view matrix $M_{view}$ as the product of the OpenGL modelview and projection matrices:
        $$ M_{view} = M_{GLModelView} \times M_{GLProjection} $$
    *   Derive the 3D shearing matrix $M_{shear3D}$ from $M_{view}$ [S1, unofficial].
    *   Send $M_{shear3D}$ to the GPU Vertex Shader [S1, unofficial].
    *   The Vertex Shader applies $M_{shear3D}$ to the quadrilaterals representing the volume slices [S1, unofficial].
    *   The Fragment Shader fetches opacity and normal data from the 3D texture for each fragment [S1, unofficial].
    *   Compute shading using the Phong model [S1, unofficial]. The outgoing radiance $L_o(p, \omega_o)$ at point $p$ with normal $n$ is:
        $$ L_o(p, \omega_o) = k_a + \frac{k_d}{\pi} L_i(p, \omega_i) (\omega_i \cdot n) + k_s (R(\omega_i, n) \cdot \omega_o)^n $$
        where $\omega_i$ and $\omega_o$ are incoming and outgoing directions, $L_i$ is incident light, and $R(\omega_i, n)$ is the reflection direction [S1, unofficial].
    *   Composite slices back-to-front using hardware alpha-blending to produce an intermediate, distorted image [S1, unofficial].

3.  **Pass 2 (Warping):**
    *   Apply the warping matrix $M_{warp}$ to a textured quadrilateral representing the intermediate image in the GPU Vertex Shader [S1, unofficial].
    *   The Fragment Shader maps the intermediate image onto this warped quadrilateral to yield the final image [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_volume(volume_data):
    """Preprocesses volume data: estimates normals and packs (normal, opacity) into a 3D texture [S1, unofficial]."""
    shape = len(volume_data)
    texture = [[[None for _ in range(shape[2])] for _ in range(shape[1])] for _ in range(shape[0])]
    for x in range(shape[0]):
        for y in range(shape[1]):
            for z in range(shape[2]):
                opacity = volume_data[x][y][z]
                nx = volume_data[x+1][y][z] - volume_data[x-1][y][z] if 0 < x < shape[0]-1 else 0.0
                ny = volume_data[x][y+1][z] - volume_data[x][y-1][z] if 0 < y < shape[1]-1 else 0.0
                nz = volume_data[x][y][z+1] - volume_data[x][y][z-1] if 0 < z < shape[2]-1 else 0.0
                normal = [nx/2.0, ny/2.0, nz/2.0]
                texture[x][y][z] = normal + [opacity]
    return texture

def phong_shading(normal, incident_dir=[0, 0, -1], ambient=0.2, diffuse=0.5, specular=0.5):
    """Computes outgoing radiance using the Phong model [S1, unofficial]."""
    n_dot_i = sum(a*b for a,b in zip(normal, incident_dir))
    reflection = [2*n_dot_i*n - i for n,i in zip(normal, incident_dir)]
    r_dot_o = sum(a*b for a,b in zip(reflection, [-d for d in incident_dir]))
    return ambient + (diffuse / 3.14159) * n_dot_i + specular * (r_dot_o ** 2)

def composite(back_color, front_color, alpha):
    """Front-to-back alpha compositing [S1, unofficial]."""
    return [b*(1-alpha) + f*alpha for b,f in zip(back_color, front_color)]

def render_gpu_shear_warp(view_matrix, sampling_rate, gpu_texture, image_width, image_height):
    """Simulates the GPU-based Shear-Warp pipeline [S1, unofficial]."""
    # Pass 1: Shearing and Shading
    # M_view = M_GLModelView * M_GLProjection [S1, unofficial]
    # M_shear3D is derived from M_view [S1, unofficial]
    M_shear3D = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]] # Exact derivation not provided in sources [G]
    num_slices = len(gpu_texture[0][0])
    total_slices = num_slices * sampling_rate
    intermediate_image = [[0.0, 0.0, 0.0, 0.0] for _ in range(image_height * image_width)]

    # Process slices back-to-front
    for i in range(total_slices - 1, -1, -1):
        d = i / total_slices
        slice_idx = int(d * num_slices)
        # Define slice quad in object space
        quad = [[0, 0, d], [1, 0, d], [1, 1, d], [0, 1, d]]
        # Apply shear matrix to quad vertices
        sheared_quad = []
        for v in quad:
            sx = sum(M_shear3D[r][c]*v[c] for r in range(3) for c in range(4))
            sy = sum(M_shear3D[r][c]*v[c] for r in range(3,4) for c in range(4))
            sheared_quad.append([sx, sy, d])

        # Rasterize sheared quad to screen (simplified bounding box)
        min_x, max_x = max(0, int(min(v[0] for v in sheared_quad) * image_width)), min(image_width, int(max(v[0] for v in sheared_quad) * image_width))
        min_y, max_y = max(0, int(min(v[1] for v in sheared_quad) * image_height)), min(image_height, int(max(v[1] for v in sheared_quad) * image_height))

        for y in range(min_y, max_y):
            for x in range(min_x, max_x):
                # Compute screen coordinates
                sx, sy = x / image_width, y / image_height
                # Inverse transform to find volume coordinates (simplified)
                vol_x = int(sx * len(gpu_texture))
                vol_y = int(sy * len(gpu_texture[0]))
                vol_z = slice_idx

                # Boundary check
                vol_x = max(0, min(vol_x, len(gpu_texture) - 1))
                vol_y = max(0, min(vol_y, len(gpu_texture[0]) - 1))

                data = gpu_texture[vol_x][vol_y][vol_z]
                normal = data[:3]
                opacity = data[3]
                radiance = phong_shading(normal)
                idx = y * image_width + x
                intermediate_image[idx] = composite(intermediate_image[idx], radiance, opacity)

    # Pass 2: Warping
    # M_warp is derived from M_view [S1, unofficial]
    M_warp = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]] # Exact derivation not provided in sources [G]
    final_image = intermediate_image
    # Apply warp to intermediate image quad and map to final screen
    return final_image
```

## Subtopics

### [VolumePro 1000 Implementation](8162-volumepro-1000-implementation.md)
A hardware-accelerated method using a "shear-image order" approach that casts rays through pixel centers in an intermediate sample space, eliminating the post-rendering warping step and reducing artifacts.

### GPU-based Gaussian Volume Renderer (Shear-warp)
A fast GPU-based renderer based on the Shear-warp algorithm for real-time visualization of learned Gaussian representations [S2]. It enables efficient visualization of multimodal medical datasets while preserving anatomical structures [S2]. The method achieves up to 43.86 FPS rendering with a compression ratio of 11.31:1 [S2].

## Operating characteristics
*   **Performance:** The method achieves real-time rendering for small volumes [S1, unofficial]. A skull model (320×320×46 voxels) renders at 95 fps with a sampling rate of 1 [S1, unofficial]. A knee model (512×512×73 voxels) renders at 134 fps [S1, unofficial].
*   **Scaling:** Frame rate drops linearly as the sampling rate increases [S1, unofficial]. For the skull model, increasing the sampling rate from 1 to 20 reduces the frame rate from 95 fps to 11 fps (opacity only) or 15 fps (with Phong shading) [S1, unofficial].
*   **Comparison:** It is slower than GPU-based Ray Marching for equivalent quality [S1, unofficial]. For the skull model, Shear-Warp at sampling rate 10 achieves 15 fps, whereas Ray Marching with 400 steps achieves 48 fps [S1, unofficial].
*   **Strengths:** Provides a more convincing volumetric appearance than simple opacity rendering when combined with Phong shading [S1, unofficial].
*   **Limitations:** Slice visibility artifacts appear at low sampling rates (e.g., s=1) [S1, unofficial]. Normal estimation using simple gradients may lack precision compared to more complex methods [S1, unofficial].

## Background
This method was presented as the first GPU implementation of the Shear-Warp algorithm for volume rendering [S1, unofficial]. It utilizes the programmability of graphics hardware (vertex and fragment shaders) to execute the shear, shade, and warp steps in parallel [S1, unofficial]. The approach is particularly suited for medical imaging systems where data is provided as opacity values per voxel [S1, unofficial].

## Sources
[S1] GPU-Based Volume Rendering for Medical Imagery, https://scholarly.org/pdf/display/gpu-based-volume-rendering-for-medical-imagery, fetched 2026-10-28 (unofficial)
[S2] Gaussian Volumetric Representation for Efficient Shear-Warp Visualization, https://doi.org/10.1007/978-3-032-37461-5_35, fetched 2026-10-26
