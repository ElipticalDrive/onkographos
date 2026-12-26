# GPU Implementation Pipeline

Also called: Single-pass GPU Raycasting, Fragment Shader Volume Rendering

## Overview
A GPU implementation pipeline for volume rendering executes ray casting directly within fragment shaders, tracing rays from the camera through each pixel into a 3D volume to compute color and opacity in a single pass [S2, unofficial]. It solves the problem of visualizing volumetric data without generating intermediate polygonal meshes or relying on CPU-side sorting, differing from splatting ([Splatting](10-splatting.md)) by avoiding blending overheads for dense volumes and from isosurface extraction (e.g., Marching Cubes) by preserving internal volume information [S1]. Unlike hardware-specific pipelines constrained by legacy texture limitations [5630-nvidia-geforce3-volume-rendering-pipeline.md], this general approach leverages modern programmable shaders to handle arbitrary transfer functions and lighting models [S2, unofficial].

## How it works
The pipeline consists of two primary phases: initialization/state setup and the per-pixel ray casting loop. It supports multiple rendering modes (Isosurface, Alpha Blending, MIP) via uniform configuration [S2, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Volume data: 3D texture (e.g., `volume` in texture unit 0) containing scalar density/intensity values [S2, unofficial].
    *   Jitter data: 2D texture (e.g., `jitter` in texture unit 1) for anti-aliasing [S2, unofficial].
    *   Camera parameters: View matrix, Model-View-Projection (MVP) matrix, ray origin, aspect ratio, focal length, viewport size [S2, unofficial].
    *   Rendering parameters: Step length, threshold, gamma, background color, light position, material color [S2, unofficial].
*   **Outputs:**
    *   Final color buffer with alpha channel, composited against the background [S2, unofficial].

### Data Structures
*   **Ray:** Defined by origin $O$ and direction $D$ [S2, unofficial].
*   **AABB (Axis-Aligned Bounding Box):** Defined by `top` and `bottom` vectors representing the volume bounds in texture coordinates [S2, unofficial].
*   **Color:** `vec4` representing RGBA components [S2, unofficial].

### Numbered Steps

1.  **Initialize OpenGL State:** Create the volume data structure and generate noise if required [S2, unofficial].
2.  **Compute Matrices:**
    *   Compute the view matrix by translating along the Z-axis based on an exponential distance exponent:
        $$ \text{translate}(0, 0, -4.0 \cdot \exp(\frac{m\_distExp}{600.0})) $$
        [S2, unofficial]
    *   Compute the MVP matrix using perspective projection with field of view $m\_fov$, aspect ratio $\frac{scaled\_width()}{scaled\_height()}$, near plane $0.1$, and far plane $100.0$ [S2, unofficial].
3.  **Compute Ray Origin:** Invert the view matrix and transform the world origin $(0,0,0)$ to get the ray origin in world space [S2, unofficial].
4.  **Bind Shader and Set Uniforms:** Bind the selected shader program and set uniforms: `ViewMatrix`, `ModelViewProjectionMatrix`, `NormalMatrix`, `aspect_ratio`, `focal_length`, `viewport_size`, `ray_origin`, `top`, `bottom`, `background_colour`, `light_position`, `material_colour`, `step_length`, `threshold`, `gamma`, `volume` (unit 0), and `jitter` (unit 1) [S2, unofficial].
5.  **Clear Buffer:** Clear the color buffer with the background color [S2, unofficial].
6.  **Execute Raycasting (Fragment Shader):** For each pixel:
    a.  **Compute Ray Direction:**
        $$ \text{ray\_direction}.xy = 2.0 \cdot \frac{\text{gl\_FragCoord}.xy}{\text{viewport\_size}} - 1.0 $$
        $$ \text{ray\_direction}.x \cdot= \text{aspect\_ratio} $$
        $$ \text{ray\_direction}.z = -\text{focal\_length} $$
        Transform direction to world space:
        $$ \text{ray\_direction} = (\text{vec4}(\text{ray\_direction}, 0) \cdot \text{ViewMatrix}).xyz $$
        [S2, unofficial]
    b.  **Ray-Box Intersection:** Determine entry ($t_0$) and exit ($t_1$) distances to the volume bounding box using the slab method [S2, unofficial]:
        $$ \text{direction\_inv} = 1.0 / \text{ray.direction} $$
        $$ t\_top = \text{direction\_inv} \cdot (\text{box.top} - \text{ray.origin}) $$
        $$ t\_bottom = \text{direction\_inv} \cdot (\text{box.bottom} - \text{ray.origin}) $$
        $$ t\_min = \min(t\_top, t\_bottom) $$
        $$ t = \max(t\_min.xx, t\_min.yz) $$
        $$ t_0 = \max(0.0, \max(t.x, t.y)) $$
        $$ t\_max = \max(t\_top, t\_bottom) $$
        $$ t = \min(t\_max.xx, t\_max.yz) $$
        $$ t_1 = \min(t.x, t.y) $$
        [S2, unofficial]
    c.  **Initialize Marching Parameters:**
        Convert $t_0, t_1$ to texture coordinates:
        $$ \text{ray\_start} = \frac{\text{ray.origin} + \text{ray.direction} \cdot t_0 - \text{bottom}}{\text{top} - \text{bottom}} $$
        $$ \text{ray\_stop} = \frac{\text{ray.origin} + \text{ray.direction} \cdot t_1 - \text{bottom}}{\text{top} - \text{bottom}} $$
        $$ \text{ray} = \text{ray\_stop} - \text{ray\_start} $$
        $$ \text{ray\_length} = \|\text{ray}\| $$
        $$ \text{step\_vector} = \text{step\_length} \cdot \frac{\text{ray}}{\text{ray\_length}} $$
        Apply jitter:
        $$ \text{ray\_start} += \text{step\_vector} \cdot \text{texture}(\text{jitter}, \frac{\text{gl\_FragCoord}.xy}{\text{viewport\_size}}).r $$
        [S2, unofficial]
    d.  **Ray Marching Loop:**
        Initialize `colour = vec4(0.0)`, `position = ray_start`.
        While `ray_length > 0` and `colour.a < 1.0`:
        i.  Sample volume: `intensity = texture(volume, position).r` [S2, unofficial].
        ii. Apply Transfer Function (e.g., simple exponential alpha blending):
            $$ \alpha = \frac{\exp(\text{intensity}) - 1.0}{\exp(1.0) - 1.0} $$
            $$ c = \text{vec4}(\text{intensity}, \alpha) $$
            [S2, unofficial]
        iii. Front-to-Back Compositing:
            $$ \text{colour.rgb} = c.a \cdot c.rgb + (1 - c.a) \cdot \text{colour.a} \cdot \text{colour.rgb} $$
            $$ \text{colour.a} = c.a + (1 - c.a) \cdot \text{colour.a} $$
            [S2, unofficial]
        iv. Advance:
            $$ \text{ray\_length} -= \text{step\_length} $$
            $$ \text{position} += \text{step\_vector} $$
            [S2, unofficial]
    e.  **Final Compositing:**
        Blend with background:
        $$ \text{colour.rgb} = \text{colour.a} \cdot \text{colour.rgb} + (1 - \text{colour.a}) \cdot \text{pow}(\text{background\_colour}, \text{vec3}(\text{gamma})).rgb $$
        $$ \text{colour.a} = 1.0 $$
        Apply gamma correction to output:
        $$ \text{output.rgb} = \text{pow}(\text{colour.rgb}, \text{vec3}(1.0 / \text{gamma})) $$
        [S2, unofficial]

### Parameters and Typical Values
*   **Step Length:** Determines sampling density. Smaller values increase accuracy but reduce performance [S2, unofficial].
*   **Threshold:** Can be used to terminate early if intensity is below a certain value (not explicitly in the loop condition above, but mentioned as a uniform) [S2, unofficial].
*   **Gamma:** Typically 2.2 for standard displays [S2, unofficial].
*   **Distance Exponent ($m\_distExp$):** Controls camera zoom [S2, unofficial].

### Edge Cases and Pitfalls
*   **Precision:** Floating-point precision in texture lookups can cause artifacts at boundaries.
*   **Empty Blocks:** In multi-resolution structures, rays passing through empty blocks may miss neighboring content if not handled by advancing to the next non-empty block [S1].
*   **Occlusion Loss:** Local rays originating in empty blocks might cover parts of neighboring non-empty blocks, leading to lost occlusion artifacts [S1].

## Subtopics

### [Volume Rendering with 3D Textures and Ray Marching](2584-volume-rendering-with-3d-textures-and-ray-marching.md)
This method performs object-order volume rendering by ray marching through a 3D texture stored in GPU memory, applying a transfer function to map scalar values to color and opacity, and compositing the result front-to-back. It solves the problem of visualizing volumetric data (such as medical DICOM series or synthetic density fields) directly on the GPU without generating intermediate polygonal meshes. It differs from isosurface extraction (e.g., Marching Cubes) by preserving internal volume information, and from splatting ([Splatting](10-splatting.md)) by avoiding sorting and blending overheads for dense volumes, though it is computationally heavier per pixel than texture-based splatting [G].

### [NVIDIA GeForce3 Volume Rendering Pipeline](5630-nvidia-geforce3-volume-rendering-pipeline.md)
The NVIDIA GeForce3 Volume Rendering Pipeline is a hardware-accelerated method for interactive volume rendering that utilizes per-fragment dependent texture reads and four-way multi-texturing to eliminate the need for intermediate scratch buffers. It solves the performance bottleneck of previous hardware approaches (such as the SGI Octane2 method) by avoiding expensive memory copy operations, enabling real-time interaction with multi-dimensional transfer functions. Unlike sibling methods that rely on 3D textures and ray marching [2584-volume-rendering-with-3d-textures-and-ray-marching.md] or virtual memory management [8407-real-time-rendering-pipeline-with-virtual-memory.md], this pipeline is constrained by the GeForce3's hardware limitation of supporting only 2D dependent texture reads, forcing the 3D transfer function to be separable into a 2D component and a 1D component.

### [Real-Time Rendering Pipeline with Virtual Memory](8407-real-time-rendering-pipeline-with-virtual-memory.md)
This method implements a real-time rendering pipeline for 3D Gaussian Splatting that streams Gaussian data to GPU memory on demand using a virtual memory system. It solves the memory capacity bottleneck of large scenes by mapping logical page IDs to physical GPU memory pages, replacing unused pages based on a least-recently-used (LRU) policy. Unlike software-based tile-sorting approaches (e.g., Kerbl et al.), this method performs global distance sorting of Gaussians in a GLSL compute shader before splatting them via the hardware rasterizer.

### Memory-efficient Implementation
Treats rays as basic entities and fuses operations in a single GPU kernel, where each kernel instance is responsible for a single ray [S3]. It stores only rendered features and accumulated transmittance of the ray, obviating the need for storing intermediate results for each point [S3]. To save memory during the forward pass, it recomputes intermediate results during backpropagation for gradient calculation [S3]. This reduces memory usage from $O(M K R L)$ to $O(M K)$, where $M$ is image size, $K$ is feature dimension, $R$ is samples per ray, and $L$ is layers [S3].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples per ray and the number of pixels. Performance depends on the size of the Super-Voxel Representation (SVR), piecewise segment length, and data reduction [S1].
*   **Memory Complexity:** Depends on the volume resolution and the number of light propagation passes. For a 512^3 volume, storage can be reduced to 256x256x128 voxels using multi-resolution structures without significant visual loss [S1]. Memory-efficient implementations reduce this further by recomputing intermediate results [S3].
*   **Measured Performance:** On an Nvidia GeForce 8800 Ultra with 768 MB graphics texture memory, for a 512^3 volume with 8.9:1 data reduction and SVR size 256^3: Global light integration (A) takes 284-552 ms. First order scattering incremental refinements (B) take 62-233 ms. High frame rates (15-22 fps) are reached after light updates [S1].
*   **Strengths:** Real-time interaction, no intermediate mesh generation, flexible transfer functions [S2, unofficial].
*   **Limitations:** Computationally heavy per pixel compared to splatting for dense volumes [G]. Sensitive to empty block artifacts in multi-resolution structures [S1].

## Background
The GPU implementation pipeline evolved from early hardware-accelerated volume rendering techniques that relied on texture mapping and fixed-function pipelines. The NVIDIA GeForce3 pipeline demonstrated the viability of dependent texture reads for interactive volume rendering [S1][S2, unofficial]. Modern implementations leverage fragment shaders to perform single-pass raycasting, allowing for complex lighting models and transfer functions [S2, unofficial]. Recent advancements focus on memory efficiency for neural 3D fields, treating rays as basic entities to reduce memory footprint [S3].

## Sources
[S1] Interactive Global Light Propagation in Direct Volume Rendering using Local Piecewise Integration, https://doi.org/10.2312/vg/vg-pbg08/105-112, fetched 2026-10-26
[S2] GitHub - m-pilia/volume-raycasting: Simple visualiser based on GPU ..., https://github.com/m-pilia/volume-raycasting, fetched 2026-10-27 (unofficial)
[S3] Lightplane: Highly-Scalable Components for Neural 3D Fields, https://doi.org/10.1109/3dv66043.2025.00058, fetched 2026-10-29
