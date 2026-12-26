# Volume Ray Casting

Also called: Front-to-Back Ray Casting, Front-to-Back Volume Ray Casting, Levoy's Ray Casting, Volume Ray Tracing, Ray Casting (Volume Ray Casting)

## Overview
Volume ray casting is a direct volume rendering technique that traces rays from each pixel into object space to compute color values without converting volume data to surface geometry [S1, unofficial][S13, unofficial]. It solves the problem of rendering semi-transparent volumetric data by integrating light along camera rays, sampling a 3D scalar field, and compositing the results from the near intersection point ($t_{near}$) to the far intersection point ($t_{far}$) [S2, unofficial][S6, unofficial][S7, unofficial]. It sets itself apart from back-to-front methods by enabling early ray termination: once the accumulated opacity exceeds a threshold, the ray march stops, ignoring distant voxels that would contribute negligibly to the final pixel [S10, unofficial]. This optimization significantly reduces computation for opaque or semi-opaque regions compared to back-to-front approaches, which must process the entire ray segment to correctly composite against a background [S1, unofficial][S2, unofficial].

## How it works
**Inputs**: Camera origin $\mathbf{o}$, viewing direction $\mathbf{d}$, volume bounding box (min/max corners), 3D volume texture (scalar values), transfer function $T(V) \rightarrow (\mathbf{c}, \alpha)$, step size $\Delta t$, and early termination threshold $\alpha_{thresh}$ [S2, unofficial][S6, unofficial][S10, unofficial][S13, unofficial].
**Outputs**: Final pixel color $\mathbf{C}_{out}$ and accumulated opacity $\alpha_{out}$ [S6, unofficial][S10, unofficial].

**Data Structures**:
*   **Volume Texture**: 3D array or texture storing scalar voxel values [S22, unofficial][S25, book].
*   **Accumulators**: $\mathbf{C}_{acc}$ (RGB) and $\alpha_{acc}$ (A), initialized to $(0, 0)$ [S10, unofficial][S13, unofficial].
*   **Ray State**: Current position $\mathbf{p}$, parameter $t$ [S13, unofficial].

**Steps**:
1.  **Ray-BBox Intersection**: Calculate $t_{near}$ and $t_{far}$ where $r(t) = \mathbf{o} + t\mathbf{d}$ intersects the volume bounding box [S2, unofficial][S10, unofficial][S13, unofficial]. If no intersection, return background color [S13, unofficial].
2.  **Initialization**: Set $\mathbf{C}_{acc} = (0, 0, 0)$, $\alpha_{acc} = 0$, and compute the number of steps $N = \lceil (t_{far} - t_{near}) / \Delta t \rceil$ [S10, unofficial][S13, unofficial].
3.  **Marching Loop**: Iterate $i$ from $0$ to $N-1$:
    a.  **Position**: Set $t = t_{near} + (i + 0.5) \Delta t$ and $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ to sample at the midpoint of each step [S16, unofficial].
    b.  **Sample**: Retrieve scalar value $V$ from the volume texture at $\mathbf{p}$ using trilinear interpolation [S2, unofficial][S6, unofficial][S12, unofficial].
    c.  **Classification**: Map $V$ to color $\mathbf{c}_i$ and opacity $\alpha_i$ using the transfer function $T(V)$ [S1, unofficial][S6, unofficial][S12, unofficial].
    d.  **Compositing**: Update accumulators using the front-to-back over operator [S1, unofficial][S10, unofficial][S22, unofficial]:
        $$ \mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{c}_i \cdot \alpha_i $$
        $$ \alpha_{acc} \leftarrow \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha_i $$
    e.  **Early Termination**: If $\alpha_{acc} \ge \alpha_{thresh}$, break the loop [S10, unofficial].
4.  **Final Output**: Return $\mathbf{C}_{acc}$ as the pixel color [S10, unofficial][S13, unofficial].

**Formulas**:
The continuous volume rendering integral (low albedo, no scattering) is approximated by the Riemann sum [S1, unofficial]:
$$ \mathbf{C}_{out} = \sum_{i=1}^{N} \mathbf{c}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
$$ \alpha_{out} = 1 - \prod_{i=1}^{N} (1 - \alpha_i) $$
The iterative form used in implementation is [S1, unofficial][S10, unofficial][S22, unofficial]:
$$ \mathbf{C}_{acc}^{(i)} = \mathbf{C}_{acc}^{(i-1)} + (1 - \alpha_{acc}^{(i-1)}) \mathbf{c}_i \alpha_i $$
$$ \alpha_{acc}^{(i)} = \alpha_{acc}^{(i-1)} + (1 - \alpha_{acc}^{(i-1)}) \alpha_i $$
where $\mathbf{C}_{acc}^{(0)} = 0$ and $\alpha_{acc}^{(0)} = 0$ [S10, unofficial][S13, unofficial].

**Parameters**:
*   **Step Size ($\Delta t$)**: Determines sampling density [S2, unofficial][S13, unofficial][S15, unofficial]. Can be fixed in world units or derived from resolution [S2, unofficial][S13, unofficial][S15, unofficial].
*   **Early Termination Threshold ($\alpha_{thresh}$)**: Set to a value close to 1.0 (e.g., $1-\zeta$) to stop marching when the pixel is effectively opaque [S10, unofficial].
*   **Transfer Function**: Maps scalar values to $(\mathbf{c}, \alpha)$ [S1, unofficial][S6, unofficial].

**Edge Cases and Pitfalls**:
*   **Inside Camera**: If the camera is inside the volume, $t_{near}$ may be negative. The ray should start sampling from the entry point or $t=0$ [G].
*   **Precision**: Floating-point accumulation errors can cause $\alpha_{acc}$ to slightly exceed 1.0. Clamping to 1.0 is standard practice [G].
*   **Degenerate Input**: If the volume has zero opacity everywhere, the accumulated alpha remains low, and the pixel is rendered as background [G].
*   **Back-to-Front vs Front-to-Back**: Back-to-front is mathematically equivalent but does not support early termination because the background contribution depends on the total transmittance of the entire ray [S1, unofficial][S2, unofficial].

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def front_to_back_volume_rendering(ray_origin, ray_direction, volume_texture, transfer_function, t_near, t_far, step_size, alpha_threshold=0.99):
    acc_color = vec3(0.0, 0.0, 0.0)
    acc_alpha = 0.0
    
    # Calculate exact number of steps to cover the interval without off-by-one errors
    num_samples = int(round((t_far - t_near) / step_size))
    
    for i in range(num_samples):
        # Sample at midpoint of each step
        t = t_near + (i + 0.5) * step_size
        current_pos = ray_origin + ray_direction * t
        
        # 1. Sample volume
        scalar_value = volume_texture.sample_trilinear(current_pos)
        
        # 2. Classify (Transfer Function)
        sample_color, sample_alpha = transfer_function(scalar_value)
        
        # 3. Composite
        contribution = sample_color * sample_alpha * (1.0 - acc_alpha)
        acc_color = acc_color + contribution
        acc_alpha = acc_alpha + sample_alpha * (1.0 - acc_alpha)
        
        # 4. Early Termination
        if acc_alpha >= alpha_threshold:
            break
            
    return acc_color, acc_alpha
```

## Subtopics

### [Volume Ray Casting with Barycentric Interpolation and Phong Lighting](2419-volume-ray-casting-with-barycentric-interpolation-and-phong-.md)
A direct volume rendering technique that casts parallel rays from a viewing plane through a 3D voxel grid, sampling data values using barycentric interpolation within unit cubes and accumulating lighting contributions. It sets itself apart by using barycentric coordinates for smoother sampling within voxels and applying Phong lighting models for enhanced surface-like shading. It is chosen when high-quality shading and smooth interpolation are prioritized over raw traversal speed.

### [Front-to-Back Rendering with Dynamic Screen](2637-front-to-back-rendering-with-dynamic-screen.md)
A direct volume ray casting method that accelerates image-order rendering by combining front-to-back voxel traversal with a dynamic screen data structure to track un-lit pixels. It sets itself apart from standard front-to-back volume rendering by explicitly managing pixel occupancy via free runs, thereby ignoring voxels that project to already-lit areas and eliminating the need for a Z-buffer for hidden voxel removal. It is chosen for scenes with high opacity where large portions of the ray can be skipped.

### [Backward Mapping (Ray Tracing)](3009-backward-mapping-ray-tracing.md)
A volume rendering technique that uses computer graphics ray-tracing to form the image by projecting a ray from each pixel through the data volume, where intersecting voxels influence the pixel value. It is an image-space method that considers all voxels in an oblique path, differing from object-order methods by avoiding data transformation. It is chosen when accurate perspective projection and view-dependent shading are required without resampling artifacts.

### [Hybrid Ray-Casting](3180-hybrid-ray-casting.md)
A volume rendering technique that combines object-order data access with image-order final projection by rendering an intermediate image aligned with a volume face and warping it to the view plane. It solves the problem of irregular memory access patterns in standard image-order ray casting by aligning data access with the view direction. It is chosen when memory bandwidth is a bottleneck and the view direction allows efficient slab alignment.

### [Van Hook-Levoy Ray-Casting](3594-van-hook-levoy-ray-casting.md)
A direct volume rendering technique that visualizes the entire volume by casting rays from the image plane into the data set, accumulating optical properties without generating intermediate representations. It is distinguished from its siblings by its straightforward implementation of the volume rendering integral using simple trilinear interpolation and front-to-back compositing. It is chosen for educational purposes and baseline implementations due to its simplicity and direct mapping to the rendering equation.

### [Single-pass Raycasting](6121-single-pass-raycasting.md)
A direct volume rendering technique that generates one ray per pixel, samples a 3D texture along the ray, and composites the results in a single GPU rendering pass to produce a 2D image. It distinguishes itself from multi-pass approaches by avoiding temporal accumulation and reducing memory bandwidth overhead. It is chosen for real-time applications on modern GPUs where fragment shaders can efficiently handle the marching loop.

### [Object-Order Ray-Casting](6204-object-order-ray-casting.md)
A volume rendering technique that transforms the volumetric data to align with the view direction prior to ray-casting, such that resample locations coincide with integer grid points. It combines the speed advantages of object-order methods (optimized volume run, easy culling) with the visual quality of ray casting. It is chosen when the view direction is fixed or changes slowly, allowing efficient pre-transformation and cache-friendly memory access.

### [RaycastBrightnessControl](6526-raycastbrightnesscontrol.md)
A back-to-front direct volume raycasting technique that modulates voxel brightness based on a threshold parameter. It renders back-facing polygons to sample from the furthest voxels first, distinguishing it from front-to-back methods. It is chosen when specific artistic control over depth-based brightness attenuation is required, though it sacrifices early termination benefits.

### Front-to-Back Rendering via Volume Rotation
A technique used in particle-based or block-based rendering to achieve front-to-back order without sorting every primitive [S88, unofficial]. It involves rotating the rendering volume perpendicularly to the viewer so the sweep happens in the desired direction, while rotating particles in the opposite direction to keep them world-aligned [S88, unofficial]. It sets itself apart by leveraging spatial coherence and block subdivision, rendering blocks in distance order and using preprocessed lookup tables to ensure consistent polygon winding for back-face culling [S88, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot P)$, where $N$ is the number of samples per ray and $P$ is the number of pixels [S2, unofficial][S13, unofficial]. Early termination reduces the average $N$ for opaque regions, making it faster than back-to-front for many scenes [S1, unofficial][S10, unofficial].
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: Highly parallelizable on GPUs, as each pixel's ray is independent [S13, unofficial][S20, unofficial].
*   **Strengths**: Correct handling of transparency and occlusion; early ray termination provides significant speedups in opaque regions; simple implementation [S1, unofficial][S10, unofficial].
*   **Limitations**: Order-dependent (must be front-to-back); performance degrades in highly transparent volumes (no early termination); aliasing artifacts if step size is too large [S1, unofficial][S6, unofficial].
*   **When to Use**: Not given in the sources.
*   **When Not to Use**: Not given in the sources.

## Background
Volume ray casting is a standard direct volume rendering method that discretizes the volume rendering integral into a Riemann sum [S1, unofficial]. It became the standard for direct volume rendering due to its correctness in handling transparency and direct integration of the volume data [S5, unofficial][S6, unofficial]. It is widely used in medical imaging, scientific visualization, and computer graphics for rendering volumetric effects [S1, unofficial][S6, unofficial][S16, unofficial].

## Sources
[S1] Direct Volume Rendering (DVR): Ray-casting PowerPoint Presentation - ID:465503, https://slideserve.com/jariath/direct-volume-rendering-dvr-ray-casting, fetched 2026-10-24 (unofficial)
[S2] PPT - Volume Rendering, Part 2 PowerPoint Presentation, free download - ID:2205448, https://slideserve.com/walter/volume-rendering-part-2-powerpoint-ppt-presentation, fetched 2026-10-24 (unofficial)
[S3] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S4] A differential volume rendering method with second-order difference for time-varying volume data, https://doi.org/10.1016/s1045-926x(03)00020-x, fetched 2026-10-25
[S5] Direct Volume Rendering Direct Volume Rendering. What is volume rendering?. Accumulate information along 1 dimension line through volume. Volume rendering vs. isosurfaces. No intermediate geometry No, https://www.slideserve.com/lenci/direct-volume-rendering, fetched 2026-10-25 (unofficial)
[S6] Volume Rendering Volume Rendering. Lecture 21. Acknowledgements. These slides are collected from many sources. A particularly valuable source is the IEEE Visualization conference tutorials. Sources fr, https://www.slideserve.com/hayes-levine/volume-rendering-powerpoint-ppt-presentation, fetched 2026-10-25 (unofficial)
[S7] "Volume Rendering for Developers" Group Read Part 1 [2023-03-30], https://www.youtube.com/watch?v=mZzMVD4LQvk, fetched 2026-10-26 (unofficial)
[S8] Volume Rendering Computer Graphics Demo, https://www.youtube.com/watch?v=6wNd0C79AKY, fetched 2026-10-25 (unofficial)
[S9] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
[S10] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S11] Direct Volume Rendering Techniques, https://www.scribd.com/presentation/380929057/10-raycasting, fetched 2026-10-25 (unofficial)
[S12] Direct Volume Rendering Data, https://www.scribd.com/document/1050958395/Direct-Volume-Rendering-Data, fetched 2026-10-25 (unofficial)
[S13] 体渲染 (Volume Rendering)与光线投射 (Ray Casting)算法详解, https://blog.csdn.net/Aaron9489/article/details/127899392, fetched 2026-10-25 (unofficial)
[S14] Direct Volume Rendering (DVR): Ray-casting | PPT - SlideShare, https://www.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-26 (unofficial)
[S15] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S16] volume rendering (using glsl) with ray casting algorithm, https://stackoverflow.com/questions/9482572/volume-rendering-using-glsl-with-ray-casting-algorithm, fetched 2026-10-26 (unofficial)
[S17] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S18] Optimization of Breast Tomosynthesis Visualization through 3D Volume Rendering, https://doi.org/10.3390/jimaging6070064, fetched 2026-10-26
[S19] DTIC ADA248167: Distributed Ray Casting for High-Speed Volume Rendering, https://archive.org/details/DTIC_ADA248167, fetched 2026-10-26 (unofficial)
[S20] GPU volume rendering, http://www.slideserve.com/hilliard/volume-rendering-using-graphics-hardware, fetched 2026-10-26 (unofficial)
[S21] Antara: An Interactive 3D Volume Rendering and Visualization Framework, https://arxiv.org/abs/1812.04233v1, fetched 2026-10-26 (unofficial)
[S22] Volume Raycasting mit OpenCL, https://arxiv.org/abs/1609.01317v1, fetched 2026-10-26 (unofficial)
[S23] GPU-Based Volume Rendering for Medical Imagery, https://inria.hal.science/inria-00461484v1, fetched 2026-10-26 (unofficial)
[S25] Chapter 39. Volume Rendering Techniques | NVIDIA Developer, https://developer.nvidia.com/gpugems/gpugems/part-vi-beyond-triangles/chapter-39-volume-rendering-techniques, fetched 2026-10-26 (book)
[S88] Introduction to volume rendering, https://slidetodoc.com/introduction-to-volume-rendering-presented-by-zvi-devir/, fetched 2026-10-29 (unofficial)
