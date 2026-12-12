# CUDA Volume Ray Casting

Also called: CUDA Raycasting, VRCUDA, cudaRC

## Overview
CUDA Volume Ray Casting is a direct volume rendering method that parallelizes the ray casting algorithm on the NVIDIA GPU using the CUDA architecture, avoiding intermediate geometric entities and directly generating 2D images from 3D datasets [S1, S2][S6, unofficial]. It differs from standard OpenGL shader-based ray casting by providing explicit control over memory management (textures vs. global memory) and kernel launch parameters, allowing for optimized data access patterns such as using global memory for ray endpoints to ensure coalesced reads while using texture memory for filtered voxel sampling [S2]. It differs from its sibling [GPU Raycasting](6192-gpu-raycasting.md) by leveraging CUDA-specific features like CUDA arrays, surface objects for output, and explicit interoperability with OpenGL resources [S4][S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume data (scalar field), a 1D transfer function (mapping scalar values to RGBA), camera parameters (eye position, view direction, near/far planes), and optionally pre-computed ray entry/exit points [S6, unofficial].
*   **Output:** A 2D image buffer (color and opacity) stored in a Pixel Buffer Object (PBO) or surface object [S1, S4][S6, unofficial].

**Data Structures:**
1.  **Volume Data:** Stored in device memory as a 1D unsigned char array, mapped to a CUDA 3D Array (`cudaArray`) and bound to a 3D texture object (`texture<VolType, 3, cudaReadModeNormalizedFloat>`) [S1, S4][S6, unofficial].
2.  **Transfer Function:** Stored in device memory as a 2D array of `float4`, bound to a 2D texture object (`texture<float4, 2, cudaReadModeElementType>`) [S4][S6, unofficial].
3.  **Ray Endpoints (Optional):** If pre-computed, stored in global memory or 2D textures (`texFirst`, `texLast`) containing the entry and exit coordinates for each pixel [S4][S6, unofficial].
4.  **Output Buffer:** An OpenGL texture mapped to a CUDA surface object (`surface<void, cudaSurfaceType2D>`) to allow writing from the kernel, as CUDA cannot write directly to textures [S4].

**Parameters:**
*   `constantH`: Step size along the ray. Typically calculated as $1.0 / \text{diagonal of the volume bounding box}$ [S6, unofficial].
*   `opacityThreshold`: Threshold for Early Ray Termination (ERT). Typical value: $0.99$ [S4][S6, unofficial].
*   `blockSize`: Thread block dimensions. Example: `dim3(8, 16)` or `dim3(16, 16)` [S4][S8, unofficial].
*   `boxMin`, `boxMax`: Bounding box of the volume. Example: `(-1, -1, -1)` to `(1, 1, 1)` [S1] or `(0, 0, 0)` to `(1, 1, 1)` [S8, unofficial].

**Algorithm Steps:**

1.  **Initialization (Host):**
    *   Allocate 3D CUDA array for volume data and copy data from host to device using `cudaMalloc3DArray` and `cudaMemcpy3D` [S8, unofficial].
    *   Bind the 3D array to a 3D texture object with linear filtering and clamp addressing [S6, unofficial].
    *   Bind the transfer function to a 2D texture object [S6, unofficial].
    *   If using pre-computed hit points, render proxy geometry into OpenGL textures and register them with CUDA using `cudaGraphicsGLRegisterImage` and map to CUDA arrays [S4][S6, unofficial].
    *   Map the output OpenGL texture to a CUDA surface using `cudaBindSurfaceToArray` [S4].

2.  **Kernel Launch:**
    *   Launch the CUDA kernel with grid dimensions calculated from the image width and height, and block dimensions specified by `blockSize` [S4][S8, unofficial]. Each thread corresponds to one pixel/ray [S3].

3.  **Ray Setup (Per Thread):**
    *   Calculate thread coordinates:
        $$x = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$$
        $$y = \text{blockIdx.y} \times \text{blockDim.y} + \text{threadIdx.y}$$
    *   Check bounds: If $x \ge \text{width}$ or $y \ge \text{height}$, terminate [S4].
    *   Determine ray origin and direction:
        *   *Option A (Pre-computed):* Fetch entry (`first`) and exit (`last`) points from `texFirst` and `texLast` textures [S4][S6, unofficial].
        *   *Option B (Dynamic):* Calculate normalized screen coordinates $u, v \in [-1, 1]$ [S7, unofficial]. Compute ray direction using the inverse view matrix and camera parameters [S7, unofficial]. Intersect the ray with the volume bounding box to find entry ($t_{near}$) and exit ($t_{far}$) distances [S1][S6, S8, unofficial].
    *   Normalize direction: $\vec{d} = \text{normalize}(\vec{last} - \vec{first})$ [S4].
    *   Compute ray length: $D = \text{length}(\vec{last} - \vec{first})$ [S4].
    *   Compute step vector: $\vec{step} = \vec{d} \times \text{constantH}$ [S4].
    *   Initialize accumulator: $\text{color} = (0, 0, 0, 1)$ (where $w$ is accumulated transmittance) [S4].

4.  **Ray Marching Loop:**
    *   Iterate $t$ from $0$ to $D$ (or $t_{near}$ to $t_{far}$) with increment $\text{constantH}$:
        1.  **Sample Volume:** Calculate sample position $\vec{pos} = \vec{first} + \vec{step} \times t$ [S1]. Convert to texture coordinates:
            *   If box is $[-1, 1]^3$: $\vec{texPos} = (\vec{pos} + 1) / 2$ [S1].
            *   If box is $[0, 1]^3$ or centered at origin with extent $[-0.5, 0.5]$: Adjust $x, y$ by $+0.5$ and $z$ by $1.0 - (z + 0.5)$ to map to $[0, 1]$ texture space [S6, unofficial].
        2.  **Fetch Scalar:** $\text{scalar} = \text{tex3D}(\text{volume}, \vec{texPos})$ [S4].
        3.  **Lookup Transfer Function:** $\text{samp} = \text{tex2D}(\text{transFunc}, \text{scalar}, 0.5)$ [S4].
        4.  **Compute Opacity:** Convert transfer function alpha to optical depth opacity:
            $$\alpha_{now} = 1.0 - \exp(-0.5 \times \text{samp}.w)$$ [S6, unofficial].
        5.  **Pre-multiply Color:**
            $$\text{samp}.rgb = \text{samp}.rgb \times \alpha_{now}$$ [S4][S6, unofficial].
        6.  **Composite (Front-to-Back Under Operator):**
            $$\text{color}.rgb += \text{samp}.rgb \times \text{color}.w$$
            $$\text{color}.w = 1.0 - \alpha_{now}$$ [S4][S6, unofficial].
        7.  **Early Termination:** If $1.0 - \text{color}.w > \text{opacityThreshold}$, break loop [S4][S6, unofficial].
        8.  **Advance Ray:** $\vec{pos} += \vec{step}$ [S4].

5.  **Finalization and Output:**
    *   Compute final alpha: $\alpha_{final} = 1.0 - \text{color}.w$ [S4].
    *   Convert to 8-bit integer: $\text{ucolor} = (\text{color}.rgb \times 255, \alpha_{final} \times 255)$ [S4].
    *   Write to output surface: $\text{surf2Dwrite}(\text{ucolor}, \text{surf}, x \times \text{sizeof}(uchar4), y)$ [S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_box_intersect(origin, direction, box_min, box_max):
    t_near = -float('inf')
    t_far = float('inf')
    for i in range(3):
        if direction[i] != 0:
            t1 = (box_min[i] - origin[i]) / direction[i]
            t2 = (box_max[i] - origin[i]) / direction[i]
            t_near = max(t_near, min(t1, t2))
            t_far = min(t_far, max(t1, t2))
        else:
            if origin[i] < box_min[i] or origin[i] > box_max[i]:
                return False, 0.0, 0.0
    if t_near > t_far or t_far < 0:
        return False, 0.0, 0.0
    return True, t_near, t_far

def texture_sample_3d(tex, pos):
    # Performs trilinear interpolation on the 3D texture at pos
    return tex[pos]

def texture_sample_2d(tex, uv):
    # Performs bilinear interpolation on the 2D texture at uv
    return tex[uv]

def volume_rendering_kernel(width, height, volumeTex, transFuncTex, outputSurf, stepSize, opacityThreshold, boxMin, boxMax):
    x = blockIdx.x * blockDim.x + threadIdx.x
    y = blockIdx.y * blockDim.y + threadIdx.y

    if x >= width or y >= height:
        return

    u = (x / width) * 2.0 - 1.0
    v = (y / height) * 2.0 - 1.0
    
    origin = compute_ray_origin(u, v)
    direction = normalize(compute_ray_direction(u, v))
    
    hit, t_near, t_far = ray_box_intersect(origin, direction, boxMin, boxMax)
    if not hit:
        return

    rayPos = origin + direction * t_near
    rayStep = direction * stepSize
    
    color = (0.0, 0.0, 0.0, 1.0) # (R, G, B, transmittance)

    t = t_near
    while t <= t_far:
        # Convert world position to texture coordinates [0, 1]
        # Assuming volume bounding box is [-1, 1]^3 as per [S1]
        texPos = (rayPos + 1.0) / 2.0
        
        scalar = texture_sample_3d(volumeTex, texPos)
        samp = texture_sample_2d(transFuncTex, (scalar, 0.5))
        
        alpha_now = 1.0 - exp(-0.5 * samp[3])
        
        samp_rgb = (samp[0] * alpha_now, samp[1] * alpha_now, samp[2] * alpha_now)
        
        color = (
            color[0] + samp_rgb[0] * color[3],
            color[1] + samp_rgb[1] * color[3],
            color[2] + samp_rgb[2] * color[3],
            1.0 - alpha_now
        )
        
        if 1.0 - color[3] > opacityThreshold:
            break
        
        rayPos += rayStep
        t += stepSize
    
    color = (color[0], color[1], color[2], 1.0 - color[3])
    
    ucolor = (
        int(color[0] * 255),
        int(color[1] * 255),
        int(color[2] * 255),
        int(color[3] * 255)
    )
    
    surface_write(outputSurf, ucolor, x * 4, y)
```

**Edge Cases and Pitfalls:**
*   **CUDA Texture Write Limitation:** CUDA kernels cannot write directly to texture objects. The output must be mapped to a surface object [S4].
*   **Coordinate Transformation:** Incorrect mapping between world space and texture space (e.g., failing to shift by +0.5 for x/y or invert z) results in distorted images [S6, unofficial].
*   **Warp Divergence:** Early Ray Termination (ERT) causes warp divergence because threads in a warp must synchronize. Threads waiting for others to terminate stall [S2].
*   **Near Plane Clipping:** Rays must be clamped to the near plane distance to prevent sampling artifacts outside the volume [S6, unofficial].

## Subtopics

### [GPU Volume Rendering with Shared Memory Caching and Phong Shading](21421-gpu-volume-rendering-with-shared-memory-caching-and-phong-sh.md)
An interactive CUDA-based method that batches sample fetches into shared memory to reduce global memory bandwidth pressure when computing gradients for Phong shading. Choose when lighting calculations are required and memory bandwidth is a bottleneck.

### [1D Volume Ray Casting with Z-Buffer Clipping](22426-1d-volume-ray-casting-with-z-buffer-clipping.md)
Uses a pre-computed Z-buffer to determine exact ray segment bounds rather than relying on shared memory caching. Choose when precise ray bounding is needed without the overhead of dynamic ray-box intersection or shared memory management.

## Operating characteristics
*   **Time Complexity:** $O(W \times H \times N)$, where $W, H$ are image dimensions and $N$ is the number of samples per ray. Early Ray Termination reduces the average $N$ [G].
*   **Memory Complexity:** $O(V)$ for volume data, where $V$ is the number of voxels. Texture memory is used for caching [G].
*   **Performance:** On an NVIDIA GeForce 8400M GS, CUDA-based ray casting achieved 0.703s for a 64x64x64 volume and 0.735s for a 256x256x256 volume, showing a 1.15-1.16x speedup over standard GPU-based (OpenGL shader) implementations [S1]. A 15x speedup over Intel Xeon and 1.5x over CELL processors was reported on an 8800GTX [S5, unofficial].
*   **Strengths:** High parallelism, explicit memory control, interoperability with OpenGL via PBOs and CUDA arrays [S1, S4].
*   **Limitations:** Warp divergence due to ERT, as threads in a warp operate in lock step and must wait for others to terminate [S2]. Complexity of managing CUDA-OpenGL interoperability [S4].
*   **When to Use:** When maximum control over GPU memory and kernel execution is needed, or when integrating with existing OpenGL pipelines [S4].

## Background
CUDA Volume Ray Casting was introduced to parallelize the ray casting algorithm on the GPU, avoiding intermediate geometric entities and directly generating 2D images from 3D datasets [S1]. Early implementations demonstrated significant performance gains over CPU-based and standard OpenGL shader-based approaches by leveraging the massive parallelism of CUDA cores [S1][S5, unofficial]. The method is widely used in medical imaging (e.g., OCT visualization) and scientific data analysis where real-time feedback is required [S3]. It builds on the foundational ray casting algorithm [Parent](2517-hardware-and-platform-specific.md) but adapts it to the CUDA execution model [S1]. [G]

## Sources
[S1] Algorithm of Ray Casting Volume Rendering Based on CUDA, https://doi.org/10.12792/iciae2014.011, fetched 2026-10-24
[S2] AN ADVANCED VOLUME RAYCASTING TECHNIQUE ..., https://pdfs.semanticscholar.org/102e/328f78bd5f5f07b13b172fae5f6cf58c818e.pdf, fetched 2026-10-26
[S3] Enhanced volumetric visualization for real time 4D intraoperative ophthalmic swept-source OCT, https://doi.org/10.1364/boe.7.001815, fetched 2026-11-08
[S4] (PDF) A Comparison between GPU-based Volume Ray Casting ..., https://www.researchgate.net/publication/321454253_A_Comparison_between_GPU-based_Volume_Ray_Casting_Implementations_Fragment_Shader_Compute_Shader_OpenCL_and_CUDA, fetched 2026-10-26
[S5] Volume Ray Casting Techniques and Applications using ..., https://halogenica.net/bin/graphics/volume-rendering-using-gpgpu/Thesis.pdf, fetched 2026-10-27 (unofficial)
[S6] franjaviersans/VRCUDA, https://github.com/franjaviersans/VRCUDA, fetched 2026-10-27 (unofficial)
[S7] ojaisnielsen/dtu-2010-cuda-volume-rendering, https://github.com/ojaisnielsen/dtu-2010-cuda-volume-rendering, fetched 2026-10-27 (unofficial)
[S8] PDF Slide 1, https://www.nvidia.com/content/GTC/documents/1102_GTC09.pdf, fetched 2026-10-29 (unofficial)
