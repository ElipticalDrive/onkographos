# GPU Raycasting

Also called: Basic Raycasting, Direct volume ray casting on GPUs, Hardware-accelerated Volume Raycasting, Ray-casting algorithm base on GPU, Ray-casting algorithm based GPU, Stegmaier's approach, rectilinear volume ray caster on GPU

## Overview
GPU Raycasting is a direct volume rendering technique that generates 2D images from 3D data fields by casting rays through the volume, processed by the GPU fragment shader for parallel calculation of resampling and image synthesis [S2, S4]. It approximates the volume rendering integral by sampling at a finite number of positions along each ray [S1, unofficial]. Unlike object-order techniques like slice rendering, it generates high-quality visual results and supports acceleration methods like early ray termination, but suffers from highly irregular memory access patterns that can undermine caching [S4]. It appears to sidestep the visibility order limitations and polygonization (PT) accuracy issues inherent in surface-based methods, though it introduces its own accuracy limitations related to ray-triangle intersections [S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D volume data (scalar field), transfer functions (color and opacity), ray entry point ($p_{in}$), ray exit point ($p_{out}$), and ray direction parameters [S2].
*   **Outputs:** A 2D color and opacity value for each pixel (fragment) [S2].

**Data Structures:**
*   **3D Texture:** The volume dataset is loaded into GPU memory as a 3D texture [S2].
*   **1D Texture:** Transfer functions (mapping scalar values to color and opacity) are loaded as 1D textures [S2].
*   **Shader Programs:** The implementation typically consists of a vertex shader (e.g., `mpr_ray_casting.vs`) to handle geometry/projection and a fragment shader (e.g., `mpr_ray_casting.fs`) to perform the ray marching and compositing [S3, unofficial].
*   **CPU Control:** A CPU-side class (e.g., `VolumePainter`) configures the textures and dispatches the rendering commands [S3, unofficial].

**Parameters:**
*   $p_{in}$: Position of the ray entering the data volume [S2].
*   $p_{out}$: Position of the ray running out of the data volume [S2].
*   $rayDir$: The step size or distance between resampling points [S2].
*   $t_{Max}$: The total number of sampling points (maximum traversal distance in steps) [S2].
*   Threshold: Opacity accumulation threshold for early termination, typically $1/255 \approx 0.0039$ [S2].

**Algorithm Steps:**
1.  **Initialization:** For each fragment (pixel), calculate the ray entry point ($p_{in}$) and exit point ($p_{out}$) in volume texture coordinates [S2]. Initialize the accumulated color $destColor$ to the background color and remaining opacity $remainOpacity$ to $1.0 - destColor.a$ [S2].
2.  **Ray Marching Loop:** Iterate while the sampling point is inside the volume and the remaining opacity is above the threshold:
    a.  **Position Calculation:** Calculate the current sampling position $pos$ using the formula:
        $$pos = p_{in} + i \cdot rayDir \cdot \text{normalize}(p_{out} - p_{in})$$
        where $i \in \mathbb{N}$ is the index of the resampling point [S2].
    b.  **Boundary Check:** If the distance along the ray exceeds the volume extent ($i \cdot rayDir > \|p_{out} - p_{in}\|$), the point is outside the volume; terminate the loop [S2].
    c.  **Sampling:** Sample the 3D volume texture at $pos$ to get the scalar value:
        $$value \leftarrow \text{sample\_3d\_texture}(dataSetTexture, pos)$$
        [S2].
    d.  **Transfer Function:** Map the scalar value to opacity using the 1D transfer texture:
        $$opacity \leftarrow \text{sample\_1d\_texture}(opacityTexture, \text{extract\_scalar}(value))$$
        [S2].
    e.  **Shading and Compositing:** If $opacity > 0.0$:
        i.  Calculate the color contribution (shading): $color \leftarrow \text{compute\_shading}(value) \cdot opacity$ [S2].
        ii. Update accumulated color:
            $$destColor_i = destColor_{i-1} + color \cdot remainOpacity_{i-1}$$
            [S2].
        iii. Update remaining opacity:
            $$remainOpacity_i = remainOpacity_{i-1} \cdot (1.0 - opacity)$$
            [S2].
    f.  **Advance:** Increment the position index $i \leftarrow i + 1$ [S2].
    g.  **Termination Check:** The loop continues if $i < t_{Max}$ AND $remainOpacity \ge 0.0039$ [S2].
3.  **Output:** Write the final $destColor$ and $remainOpacity$ (as alpha) to the framebuffer [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard graphics operations defined for self-containment
def sample_3d_texture(vol, pos):
    return vol.trilinear_sample(pos)  # Standard 3D texture sampling
def extract_scalar(val):
    return val  # Standard scalar extraction
def sample_1d_texture(tex, scalar):
    return tex.lookup(scalar)  # Standard 1D texture lookup
def compute_shading(val):
    return vec3(0.5, 0.5, 0.5)  # Standard lighting model (e.g., Phong)

def trace(pin, pout, rayDir, tMax, vol, tex):
    destColor = vec4(0.0, 0.0, 0.0, 0.0)
    remainOpacity = 1.0 - destColor.a
    dirVec = normalize(pout - pin)
    maxDist = length(pout - pin)
    i = 0
    inside = True

    while inside:
        pos = pin + i * rayDir * dirVec
        if i * rayDir > maxDist:
            inside = False
            break

        value = sample_3d_texture(vol, pos)
        scalar = extract_scalar(value)
        opacity = sample_1d_texture(tex, scalar)

        if opacity > 0.0:
            color = compute_shading(value) * opacity
            destColor = destColor + color * remainOpacity
            remainOpacity = remainOpacity * (1.0 - opacity)

        i += 1
        if i >= tMax or remainOpacity < 0.0039:
            inside = False

    return vec4(destColor.rgb, 1.0 - remainOpacity)
```

**Edge Cases and Pitfalls:**
*   **Precision:** Ray-triangle intersection accuracy limitations can lower image quality compared to polygonization methods [S6, unofficial].
*   **Memory Constraints:** All data must reside in GPU memory, which limits the size of datasets that can be rendered, unlike polygonization techniques that stream data from CPU memory [S6, unofficial].
*   **Irregular Access:** The ray traversal leads to highly irregular memory access, which can undermine caching efficiency [S4].

## Subtopics

### [GPU Ray Casting with Fast Intersection](7032-gpu-ray-casting-with-fast-intersection.md)
Implements a single-pass technique testing each ray for intersection exactly once, avoiding complex hierarchical structures for empty space skipping. It differs from general GPU ray casting by optimizing for single-intersection scenarios and using specific normalized coordinate camera geometry.

### [GPU-based Ray Casting](7131-gpu-based-ray-casting.md)
Computes ray intersections using fragment shaders, advancing one intersection inside the mesh at a time. It avoids explicit visibility order computation but requires all data to be resident in GPU memory.

### [GPU Ray Casting with Depth Peeling and Tile-Based Subdivision](7813-gpu-ray-casting-with-depth-peeling-and-tile-based-subdivisio.md)
Addresses non-convex meshes and varying intersection densities by combining screen-space tiling with depth peeling. It replaces 3D texture mesh representations with compact 2D textures and uses hardware occlusion queries for automatic termination.

### [Recursive Ray-casting for Global Illumination](8544-recursive-ray-casting-for-global-illumination.md)
Extends GPU ray casting to compute specular reflection and refraction effects at interactive frame rates by processing the ray-caster multiple times with different entry/exit points, supporting both DVR and isosurface rendering.

### [FPGA-based Raycasting](8615-fpga-based-raycasting.md)
Refers to specialized hardware architectures (UVIZARD, VIZARD II) using FPGAs for perspective volume raycasting. It features early ray termination and table-based gradient lookup but requires long pre-processing times for configuration.

### [Single Scattering Illumination](9628-single-scattering-illumination.md)
A volumetric lighting model computing radiance for exactly one scattering event (Direct and Indirect). It provides analytic formulations for occlusion handling via shadow volumes, enabling real-time hardware rendering.

### [Distributed Volume Raycasting with Bricks](9869-distributed-volume-raycasting-with-bricks.md)
Subdivides volumetric data into convex subvolumes (bricks) assigned to separate cluster nodes for independent GPU raycasting. It uses software-based compositing to avoid hardware blending limitations and `glReadPixels` bottlenecks.

### Stochastic Ray Shifting
A technique applied during ray casting to reduce banding artifacts by shifting ray origins stochastically [S7]. It is controlled by a boolean parameter (e.g., "Apply Noise") in the user interface that toggles the application of the shift [S7].

### RTX Hardware Acceleration
RTX GPUs (starting with Turing architecture) have specialized hardware dedicated to ray casting, accelerating ray queries beyond general GPU parallelization [S8, unofficial]. The principal RTX engine accelerates determining the first hit in a BVH [S8, unofficial]. Pre-RTX GPUs (e.g., Volta K80, GV100) lack this dedicated hardware [S8, unofficial]. Acceleration is exposed via OptiX, DirectX, and Vulkan APIs, providing higher speeds and lower power, but is not exposed via CUDA [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples per ray and the number of pixels [G]. Performance scales with the complexity of the transfer function and shading calculations [S1, unofficial].
*   **Memory Complexity:** Requires the entire 3D volume dataset and transfer functions to be resident in GPU memory [S6, unofficial]. This limits the maximum dataset size compared to CPU-streaming methods [S6, unofficial].
*   **Measured Performance:** Can provide interactive results for reasonably sized datasets, even with on-the-fly gradient calculation and local illumination [S4]. However, highly irregular memory access patterns can undermine caching, impacting performance on some hardware [S4].
*   **Strengths:** High image quality, inherent flexibility, simple implementation on programmable GPUs, and support for acceleration techniques like early ray termination (ERT) and empty space skipping [S4].
*   **Limitations:** Accuracy limitations due to ray-triangle intersections; high memory bandwidth requirements; inability to easily handle very large datasets that do not fit in GPU VRAM without tiling or distribution [S6, unofficial].
*   **When to Use:** When high-quality direct volume rendering is required and the dataset fits in GPU memory [S4][S6, unofficial]. Suitable for interactive visualization where image quality outweighs the cost of irregular memory access [S4].
*   **When Not to Use:** When datasets exceed available GPU memory and hardware acceleration (like RTX) or distributed rendering is not available; when strict geometric accuracy of boundaries is more critical than volumetric appearance [S6, unofficial].

## Background
GPU Raycasting was introduced by Kruger in 2003, becoming feasible from a computational standpoint due to advances in graphics hardware and algorithms [S5, unofficial]. It was initially applied to medical visualization, such as studying the evolution of brain white matter lesions, setting a milestone for multi-subject medical visualization [S5, unofficial]. The technique leverages general-purpose GPU programming (GPGPU) techniques, often using fragment shaders to perform raycasting through volume data sets, skipping most of the traditional geometry functionality of the hardware [S4]. Modern implementations also utilize stream processing models like CUDA or OpenCL for more general hardware access [S4].

## Sources
[S1] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S2] Volume Rendering of 3D Borehole Data Based on GPU, https://doi.org/10.2991/icsem.2013.181, fetched 2026-10-26
[S3] oprogramadorreal/vize, https://github.com/oprogramadorreal/vize, fetched 2026-10-26 (unofficial)
[S4] AN ADVANCED VOLUME RAYCASTING TECHNIQUE ..., https://pdfs.semanticscholar.org/102e/328f78bd5f5f07b13b172fae5f6cf58c818e.pdf, fetched 2026-10-26
[S5] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S6] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S7] VStudio - A Framework for Interactive Volume Visualization, https://www.cg.tuwien.ac.at/courses/Visualisierung/2008-2009/Beispiel1/Hausmair/index.html, fetched 2026-10-27
[S8] Is Hardware Accelerated Min/Max Ray Casting Available with Cuda/Optix?, https://stackoverflow.com/questions/66978061/is-hardware-accelerated-min-max-ray-casting-available-with-cuda-optix, fetched 2026-10-26 (unofficial)
