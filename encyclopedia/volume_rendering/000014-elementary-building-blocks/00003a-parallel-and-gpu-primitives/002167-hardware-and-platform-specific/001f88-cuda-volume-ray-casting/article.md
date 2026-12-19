# CUDA Volume Ray Casting

Also called: CUDA Raycasting, VRCUDA, cudaRC

## Overview
CUDA Volume Ray Casting is a direct volume rendering method that parallelizes the ray casting algorithm on the NVIDIA GPU using the CUDA architecture, avoiding intermediate geometric entities and directly generating 2D images from 3D data sets [S1, S2, S3][S6, unofficial]. It differs from standard OpenGL shader-based ray casting by providing explicit control over memory management (textures vs. global memory) and kernel launch parameters, allowing for optimized data access patterns such as using global memory for ray endpoints to ensure coalesced reads while using texture memory for filtered volume sampling [S2]. It differs from its sibling [GPU Raycasting](6192-gpu-raycasting.md) by leveraging the specific CUDA programming model (blocks, grids, shared memory) rather than the generic compute shader model, and from [GPU-based Ray-casting for Unstructured Grids](1118-gpu-based-ray-casting-for-unstructured-grids.md) by typically assuming structured 3D grid data mapped to 3D textures [S1, S2].

## How it works
**Inputs and Outputs:**
- **Input:** A 3D volume dataset (scalar field), a 1D transfer function (mapping scalar values to RGBA), camera parameters (eye position, view direction, near/far planes), and image dimensions (width, height) [S6, unofficial].
- **Output:** A 2D image buffer (color and opacity) stored in a Pixel Buffer Object (PBO) or surface object, which is then displayed via OpenGL [S1, S4][S6, unofficial].

**Data Structures:**
- **Volume Data:** Stored in device memory as a 1D unsigned char array, mapped to a CUDA 3D Array and bound to a 3D texture object for trilinear interpolation [S1, S4][S6, unofficial].
- **Transfer Function:** Stored in a 2D texture object or global memory. The format typically consists of control points (scalar value, R, G, B, A) in ascending scalar order, with linear interpolation between points [S6, unofficial][S1].
- **Ray Endpoints:** Pre-computed entry and exit points for each pixel, stored in 2D textures or global memory buffers. Using global memory is preferred for these unfiltered values to allow coalesced access [S2, S4][S6, unofficial].
- **Output Buffer:** A 2D surface object mapped from an OpenGL PBO or CUDA array to allow writing from the kernel, as CUDA cannot write directly to textures [S4][S6, unofficial].

**Parameters:**
- `constantH`: Step size along the ray, typically calculated as $1.0 / \text{diagonal of the volume bounding box}$ [S6, unofficial].
- `opacityThreshold`: Threshold for early ray termination, typically 0.99 [S4][S6, unofficial].
- `boxMin`, `boxMax`: Bounding box of the volume, typically $(0,0,0)$ to $(1,1,1)$ in texture space or $(-1,-1,-1)$ to $(1,1,1)$ in world space depending on the intersection method [S1][S8, unofficial].
- `c_invViewMatrix`: Inverse view matrix used to transform ray directions from screen space to world space [S6, unofficial].

**Numbered Steps:**
1.  **Thread Indexing:** Calculate the unique linear index for each thread/ray using `index = blockIdx.x * blockDim.x + threadIdx.x` and `y = blockIdx.y * blockDim.y + threadIdx.y` [S1, S4][S8, unofficial].
2.  **Bounds Check:** Verify that `x < width` and `y < height` [S4].
3.  **Ray Setup:**
    -   **Option A (Pre-computed):** Fetch ray start (`first`) and end (`last`) points from `texFirst` and `texLast` textures [S4][S6, unofficial].
    -   **Option B (Dynamic):** Calculate ray origin and direction from screen coordinates $(u, v)$ using the inverse view matrix and camera parameters. Compute intersection with the volume bounding box to find entry (`lin`) and exit (`lout`) distances [S1][S6, S8, unofficial].
4.  **Ray Initialization:** Compute ray direction `direction = normalize(last - first)` (or normalized eye ray), length `D = length(last - first)`, and step vector `rayStep = direction * constantH`. Initialize position `tr = first` and accumulator `color = float4(0.0f, 0.0f, 0.0f, 1.0f)` [S4][S6, unofficial].
5.  **Ray Marching Loop:** Iterate `t` from 0 to `D` with increment `constantH`:
    a.  **Sample Volume:** Fetch scalar value `scalar = tex3D(volume, tr.x, tr.y, tr.z)` [S4][S6, unofficial].
    b.  **Transfer Function:** Fetch RGBA `samp = tex2D(transFunc, scalar, 0.5f)` [S4][S6, unofficial].
    c.  **Opacity Conversion:** Convert transfer function alpha to optical depth opacity: `samp.w = 1.0f - expf(-0.5f * samp.w)` [S4][S6, unofficial].
    d.  **Pre-multiply Color:** `samp.x *= samp.w; samp.y *= samp.w; samp.z *= samp.w;` [S4].
    e.  **Composite (Under Operator):**
        -   `color.x += samp.x * color.w;`
        -   `color.y += samp.y * color.w;`
        -   `color.z += samp.z * color.w;`
        -   `color.w *= (1.0f - samp.w);` [S4][S6, unofficial].
    f.  **Early Termination:** If `1.0f - color.w > opacityThreshold`, break loop [S4][S6, unofficial].
    g.  **Advance Ray:** `tr += rayStep` [S4][S6, unofficial].
6.  **Finalize:** Calculate final alpha `color.w = 1.0f - color.w` [S4][S6, unofficial].
7.  **Write Output:** Convert `color` to `uchar4` (multiply by 255) and write to the surface using `surf2Dwrite` [S4][S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def volume_rendering_kernel(width, height, volume_data, trans_func, first_tex, last_tex, step_size, opacity_threshold):
    # Runtime provides x, y based on blockIdx and threadIdx
    x = ... 
    y = ...

    if x < width and y < height:
        # 1. Get ray endpoints
        first = first_tex[x, y]
        last = last_tex[x, y]
        
        # 2. Compute ray direction and length
        dir_x = last.x - first.x
        dir_y = last.y - first.y
        dir_z = last.z - first.z
        dist = math.sqrt(dir_x**2 + dir_y**2 + dir_z**2)
        
        if dist > 0:
            dir_x /= dist
            dir_y /= dist
            dir_z /= dist
        else:
            dir_x, dir_y, dir_z = 0.0, 0.0, 0.0
            
        # 3. Initialize accumulation
        tr_x, tr_y, tr_z = first.x, first.y, first.z
        color_r, color_g, color_b, color_a = 0.0, 0.0, 0.0, 1.0
        step_x = dir_x * step_size
        step_y = dir_y * step_size
        step_z = dir_z * step_size

        # 4. Ray marching loop
        t = 0.0
        while t <= dist:
            # Sample volume
            scalar = volume_data[tr_x, tr_y, tr_z]
            
            # Lookup transfer function
            samp_r, samp_g, samp_b, samp_a = trans_func[scalar, 0.5]
            
            # Convert alpha to optical depth
            samp_a = 1.0 - math.exp(-0.5 * samp_a)
            
            # Pre-multiply color
            samp_r *= samp_a
            samp_g *= samp_a
            samp_b *= samp_a
            
            # Composite using under operator
            color_r += samp_r * color_a
            color_g += samp_g * color_a
            color_b += samp_b * color_a
            color_a *= (1.0 - samp_a)
            
            # Early termination
            if 1.0 - color_a > opacity_threshold:
                break
                
            # Advance
            tr_x += step_x
            tr_y += step_y
            tr_z += step_z
            t += step_size
            
        # Finalize alpha
        color_a = 1.0 - color_a
        
        # Write to output surface
        out_r = min(255, int(color_r * 255.0))
        out_g = min(255, int(color_g * 255.0))
        out_b = min(255, int(color_b * 255.0))
        out_a = min(255, int(color_a * 255.0))
        output_surface[x * 4, y] = (out_r, out_g, out_b, out_a)
```

**Edge Cases and Pitfalls:**
-   **Coordinate Transformation:** Volume data is often centered at $(0,0,0)$ with extent $[-0.5, 0.5]$, but texture coordinates are $[0, 1]$. Correct mapping requires shifting x/y by $+0.5$ and z by $1.0 - (z + 0.5)$ [S6, unofficial].
-   **Near Plane Clipping:** Rays must be clamped to the near plane distance to prevent sampling outside the volume or causing artifacts [S6, unofficial].
-   **Warp Divergence:** Early ray termination causes warp divergence because threads in a warp operate in lock-step; threads must wait for the slowest thread to finish [S2].
-   **Texture vs. Global Memory:** Do not use textures for ray endpoints if filtering is not required, as global memory allows for coalesced access which is faster [S2].
-   **Writing to Output:** CUDA cannot write to textures; the output must be mapped to a surface object [S4].

## Subtopics

### [GPU Volume Rendering with Shared Memory Caching and Phong Shading](21421-gpu-volume-rendering-with-shared-memory-caching-and-phong-sh.md)
An interactive CUDA-based method that batches sample fetches into shared memory to reduce global memory bandwidth pressure when computing gradients for Phong shading. Choose this when lighting calculations are required and memory bandwidth is a bottleneck.

### [1D Volume Ray Casting with Z-Buffer Clipping](22426-1d-volume-ray-casting-with-z-buffer-clipping.md)
A technique using a pre-computed Z-buffer to determine exact ray segment bounds. Choose this when precise ray clipping is needed without dynamic ray-box intersection calculations.

## Operating characteristics
-   **Time Complexity:** $O(W \times H \times N)$, where $W, H$ are image dimensions and $N$ is the number of samples per ray [G]. Early termination reduces the average $N$ [G].
-   **Memory Complexity:** $O(V)$ for the volume data, where $V$ is the number of voxels [G].
-   **Performance:** On an NVIDIA GeForce 8400M GS, CUDA-based ray casting achieved 0.703s for a 64x64x64 volume and 0.735s for a 256x256x256 volume, showing a 1.15-1.16x speedup over standard GPU-based (OpenGL shader) implementations [S1]. A 15x speedup over Intel Xeon was reported on an 8800GTX [S5, unofficial].
-   **Strengths:** High parallelism, direct memory access control, interoperability with OpenGL via PBOs, and efficient use of texture hardware for filtering [S1, S2, S4].
-   **Limitations:** Warp divergence due to early termination, high memory bandwidth requirements for large volumes, and complexity in managing CUDA-OpenGL interoperability [S2, S4].
-   **When to use:** Real-time or interactive volume rendering on NVIDIA hardware where fine-grained control over memory access and kernel execution is needed [G].
-   **When not to use:** When cross-platform compatibility is required (use OpenGL Compute Shaders or OpenCL), or when rendering unstructured grids without structured texture mapping [G].

## Background
CUDA Volume Ray Casting was developed as part of the broader adoption of General-Purpose computing on GPUs (GPGPU) in the mid-2000s [G]. The method leverages the CUDA programming model introduced by NVIDIA to parallelize the inherently parallel ray casting algorithm [S5, unofficial]. Early implementations demonstrated significant performance gains over CPU-based and CELL processor implementations [S5, unofficial] and standard OpenGL shader-based approaches by optimizing memory access patterns and utilizing the specific features of the CUDA architecture, such as texture caching and surface writes [S1, S2].

## Sources
[S1] Algorithm of Ray Casting Volume Rendering Based on CUDA, https://doi.org/10.12792/iciae2014.011, fetched 2026-10-24
[S2] AN ADVANCED VOLUME RAYCASTING TECHNIQUE ..., https://pdfs.semanticscholar.org/102e/328f78bd5f5f07b13b172fae5f6cf58c818e.pdf, fetched 2026-10-26
[S3] Enhanced volumetric visualization for real time 4D intraoperative ophthalmic swept-source OCT, https://doi.org/10.1364/boe.7.001815, fetched 2026-11-08
[S4] (PDF) A Comparison between GPU-based Volume Ray Casting ..., https://www.researchgate.net/publication/321454253_A_Comparison_between_GPU-based_Volume_Ray_Casting_Implementations_Fragment_Shader_Compute_Shader_OpenCL_and_CUDA, fetched 2026-10-26
[S5] Volume Ray Casting Techniques and Applications using ..., https://halogenica.net/bin/graphics/volume-rendering-using-gpgpu/Thesis.pdf, fetched 2026-10-27 (unofficial)
[S6] franjaviersans/VRCUDA, https://github.com/franjaviersans/VRCUDA, fetched 2026-10-27 (unofficial)
[S7] ojaisnielsen/dtu-2010-cuda-volume-rendering, https://github.com/ojaisnielsen/dtu-2010-cuda-volume-rendering, fetched 2026-10-27 (unofficial)
[S8] PDF Slide 1, https://www.nvidia.com/content/GTC/documents/1102_GTC09.pdf, fetched 2026-10-29 (unofficial)
