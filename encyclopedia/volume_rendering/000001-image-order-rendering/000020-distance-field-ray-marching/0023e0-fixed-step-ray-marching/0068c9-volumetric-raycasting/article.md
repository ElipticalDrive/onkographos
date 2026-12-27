# Volumetric Raycasting

Also called: Direct Ray Casting, Direct Volume Rendering Ray Casting, Direct Volume Rendering via Ray Casting, Ray Casting (Volume Rendering), Ray Marching Volume Rendering, 光线投射算法

## Overview
Volumetric Raycasting is a direct volume rendering technique that visualizes 3D scalar or vector fields by casting rays from the camera through the volume for each pixel, sampling density and color along the path, and compositing the results front-to-back using alpha blending [S1, S2, S3, unofficial][S4, book][S5, S10, S24, S30, unofficial]. It solves the problem of rendering translucent, heterogeneous volumes (such as smoke, clouds, or medical CT data) where internal structures must be visible simultaneously, without converting the volume into a polygonal mesh [S9][S17, unofficial][S23][S31, unofficial]. Unlike image-space techniques that reconstruct rays from screen-space depth, Volumetric Raycasting explicitly computes ray-volume intersections in world or object space, allowing for precise control over sampling density and integration accuracy [S1, unofficial][S22]. It differs from its sibling [Ray Marching Volume Rendering with Henyey-Greenstein Scattering](2545-ray-marching-volume-rendering-with-henyey-greenstein-scatter.md) by typically focusing on absorption/emission compositing rather than complex scattering phase functions, and from [Ray Evaluation Stepping DVR](3461-ray-evaluation-stepping-dvr.md) by using a fixed or adaptive step size along the ray rather than evaluating specific discrete points [S2, S10, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A 3D volume texture (scalar field for density, optionally vector field for color/emission), camera parameters (position $\mathbf{o}$, direction $\mathbf{d}$, projection matrices), volume bounding box (AABB), and rendering parameters (step size $\Delta t$ or number of steps $N$, transfer function, light sources) [S2, unofficial][S4, book][S5, S10, S24, S30, unofficial].
*   **Outputs:** A 2D image where each pixel contains the accumulated color and opacity of the volume along the corresponding ray [S1, unofficial][S4, book][S10, S24, unofficial].

**Data Structures:**
*   **Volume Texture:** Typically a 3D texture (or 2D texture array/sliced 2D texture for older APIs) storing density values. In some implementations, color is stored in a separate 3D texture or computed on-the-fly [S4, book][S6, S10, S13, S30, unofficial].
*   **Bounding Box:** An Axis-Aligned Bounding Box (AABB) defined by minimum and maximum coordinates (e.g., $[-0.5, 0.5]^3$ or $[0, 1]^3$) used for ray intersection tests [S5, S7, S10, S14, unofficial].
*   **Transfer Function:** A 1D or 2D texture mapping density values to RGBA color and opacity [S11, S13, S24, unofficial].

**Numbered Steps:**

1.  **Ray Generation:** For each pixel $(u, v)$ in the image, compute the ray origin $\mathbf{o}$ (camera position) and direction $\mathbf{d}$ in world or object space. This is done by unprojecting the pixel's normalized device coordinates (NDC) through the inverse projection and model-view matrices [S2, S5, S7, S10, S29, unofficial].
    *   $\mathbf{d} = \text{normalize}(\mathbf{P}^{-1} \mathbf{p} - \mathbf{o})$, where $\mathbf{p}$ is the pixel coordinate and $\mathbf{P}^{-1}$ is the camera-to-world matrix [S29, unofficial].
    *   Alternatively, in clip space: $\mathbf{rayClip} = (u, v, -1, 1)$, then transform to eye space and normalize [S2, unofficial].

2.  **Ray-Box Intersection:** Compute the intersection of the ray with the volume's bounding box to determine the entry ($t_{near}$) and exit ($t_{far}$) distances.
    *   Using the slab method: $t_{min} = (box_{min} - o) / d$, $t_{max} = (box_{max} - o) / d$ [S10, S14, unofficial].
    *   $t_{near} = \max(\min(t_{min,x}, t_{max,x}), \min(t_{min,y}, t_{max,y}), \min(t_{min,z}, t_{max,z}))$, $t_{far} = \min(\max(t_{min,x}, t_{max,x}), \max(t_{min,y}, t_{max,y}), \max(t_{min,z}, t_{max,z}))$ [S10, S14, unofficial].
    *   If $t_{near} > t_{far}$ or $t_{far} < 0$, the ray misses the volume; discard the pixel [S10, S14, unofficial].
    *   Adjust $t_{near}$ slightly inward (e.g., $t_{near} += \epsilon$) to avoid boundary precision errors [S10, unofficial].

3.  **Initialization:** Initialize accumulation variables:
    *   Transmittance $T = 1.0$ (or accumulated opacity $\alpha_{acc} = 0$) [S3, S10, S30, unofficial].
    *   Accumulated Color $C_{acc} = (0, 0, 0)$ [S3, S10, S30, unofficial].
    *   Current position $\mathbf{pos} = \mathbf{o} + t_{near} \mathbf{d}$ [S10, S30, unofficial].

4.  **Ray Marching Loop:** Iterate for a fixed number of steps $N$ or until the ray exits the volume ($t > t_{far}$) or transmittance drops below a threshold [S2, S10, S30, unofficial].
    *   **Step Size Calculation:** Determine the distance to advance per step.
        *   Fixed step size: $\Delta t = (t_{far} - t_{near}) / N$ [S3, S10, unofficial].
        *   Pixel-based step size: $\Delta t = \text{pixel\_size} \times \text{factor}$, where pixel size depends on volume resolution [S6, unofficial].
        *   Diagonal normalization: $\Delta t = \sqrt{3} / N$ for a unit cube to ensure consistent sampling density regardless of view angle [S10, S16, unofficial].
    *   **Sampling:** Sample the volume density $\rho$ at the current position $\mathbf{pos}$ using trilinear interpolation [S23][S30, unofficial].
        *   If color is stored in the volume, sample color $c$ as well [S30, unofficial].
        *   If color is computed, apply a transfer function to map $\rho$ to $c$ and opacity $\alpha_{sample}$ [S24, unofficial].
    *   **Opacity/Alpha Calculation:** Compute the opacity contribution of the current step.
        *   Linear approximation: $\alpha_{sample} = \rho \cdot \Delta t$ [S2, S11, S30, unofficial].
        *   Exponential (Beer-Lambert): $\alpha_i = 1 - e^{-\sigma_i \Delta t}$, where $\sigma_i$ is the extinction coefficient (often equal to density) [S3, S29, unofficial].
    *   **Compositing (Front-to-Back):** Update the accumulated color and transmittance.
        *   Update Color: $C_{acc}^{new} = C_{acc}^{old} + T \cdot \alpha_{sample} \cdot c$ [S3, S27, S30, unofficial].
            *   Note: Some implementations use $C_{acc} += (1 - \alpha_{acc}) \cdot c \cdot \alpha_{sample}$ [S30, unofficial].
        *   Update Transmittance: $T^{new} = T^{old} \cdot (1 - \alpha_{sample})$ [S3, S10, S27, S30, unofficial].
            *   Or update accumulated opacity: $\alpha_{acc}^{new} = \alpha_{acc}^{old} + (1 - \alpha_{acc}^{old}) \cdot \alpha_{sample}$ [S2, S30, unofficial].
    *   **Advance:** $\mathbf{pos} = \mathbf{pos} + \mathbf{d} \cdot \Delta t$ [S10, S30, unofficial].

5.  **Final Composition:** Combine the accumulated volume color with the background color $C_{bg}$ (e.g., sky color or clear color) [S10, unofficial].
    *   $C_{out} = T \cdot C_{bg} + C_{acc}$ [S10, unofficial].
    *   Output the final color and opacity $1 - T$ [S10, S30, unofficial].

**Formulas:**
*   **Ray Equation:** $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [S27, unofficial].
*   **Step Size (Unit Cube):** $\Delta t = \frac{\sqrt{3}}{N}$ [S10, unofficial].
*   **Opacity per Step:** $\alpha_{sample} = \rho \cdot \Delta t$ [S2, S11, S30, unofficial].
*   **Transmittance:** $T = e^{-\tau}$, where $\tau = \sum \rho_i \Delta t_i$ [S26, unofficial].
*   **Accumulated Color:** $C = \sum_{i=1}^{M} T_i \alpha_i c_i$, where $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [S27, unofficial].

**Parameters:**
*   **Number of Steps ($N$ or `maxSteps`):** Controls sampling density. Typical values: 32–128 for real-time, higher for offline [S3, S5, S7, S10, S11, S14, S20, S29, S30, unofficial].
*   **Step Size ($\Delta t$):** Distance between samples. Smaller values increase quality but reduce performance [S4, book][S6, S15, S30, unofficial].
*   **Density Multiplier (`densityMult` or `DENSITY_MULTIPLIER`):** Scales sampled density to adjust visibility. Typical value: 1.0–50.0 [S2, S5, S7, S14, unofficial].
*   **Background Color (`background_color`):** Color behind the volume. Typical value: Sky blue or black [S3, S10, S30, unofficial].

**Edge Cases and Pitfalls:**
*   **Aliasing/Moiré:** If the step size is too large relative to the volume features or transfer function gradients, aliasing artifacts appear. Reducing the sample distance and using trilinear interpolation can mitigate this [S23].
*   **Boundary Errors:** Rays starting exactly on the volume boundary may sample incorrectly. Adjusting $t_{near}$ by a small epsilon ($\epsilon$) prevents this [S10, unofficial].
*   **Overshooting:** Fixed step sizes may skip thin structures. Refinement techniques like binary search can help but add cost [S32, unofficial].
*   **Performance:** The number of samples is proportional to the image resolution and the number of steps. High-resolution volumes require careful optimization (e.g., frustum culling, early ray termination) [S4, book][S6, S20, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from math import floor

def trilinear_interpolate(V, pos):
    ix, iy, iz = int(floor(pos[0])), int(floor(pos[1])), int(floor(pos[2]))
    fx, fy, fz = pos[0] - ix, pos[1] - iy, pos[2] - iz
    ix = max(0, min(ix, len(V) - 2))
    iy = max(0, min(iy, len(V[0]) - 2))
    iz = max(0, min(iz, len(V[0][0]) - 2))
    
    def lerp(a, b, t): return a * (1 - t) + b * t
    
    c000 = V[ix][iy][iz]
    c100 = V[ix+1][iy][iz]
    c010 = V[ix][iy+1][iz]
    c110 = V[ix+1][iy+1][iz]
    c001 = V[ix][iy][iz+1]
    c101 = V[ix+1][iy][iz+1]
    c011 = V[ix][iy+1][iz+1]
    c111 = V[ix+1][iy+1][iz+1]
    
    l1 = lerp(c000, c100, fx)
    l2 = lerp(c010, c110, fx)
    l3 = lerp(c001, c101, fx)
    l4 = lerp(c011, c111, fx)
    l5 = lerp(l1, l2, fy)
    l6 = lerp(l3, l4, fy)
    return lerp(l5, l6, fz)

def volumetric_ray_casting(ray_origin, ray_direction, volume, bbox_min, bbox_max, num_steps, transfer_function, background_color):
    inv_dir = (1.0 / ray_direction[0], 1.0 / ray_direction[1], 1.0 / ray_direction[2])
    t_min = ((bbox_min[0] - ray_origin[0]) * inv_dir[0], (bbox_min[1] - ray_origin[1]) * inv_dir[1], (bbox_min[2] - ray_origin[2]) * inv_dir[2])
    t_max = ((bbox_max[0] - ray_origin[0]) * inv_dir[0], (bbox_max[1] - ray_origin[1]) * inv_dir[1], (bbox_max[2] - ray_origin[2]) * inv_dir[2])
    
    t_enter = max(min(t_min[0], t_max[0]), min(t_min[1], t_max[1]), min(t_min[2], t_max[2]))
    t_exit = min(max(t_min[0], t_max[0]), max(t_min[1], t_max[1]), max(t_min[2], t_max[2]))
    
    if t_enter > t_exit or t_exit < 0:
        return background_color, 1.0
        
    t_enter = max(t_enter, 0.0) + 1e-6
    step_size = (t_exit - t_enter) / num_steps
    pos = (ray_origin[0] + ray_direction[0] * t_enter, ray_origin[1] + ray_direction[1] * t_enter, ray_origin[2] + ray_direction[2] * t_enter)
    accumulated_color = (0.0, 0.0, 0.0)
    transmittance = 1.0
    
    for _ in range(num_steps):
        if not (bbox_min[0] <= pos[0] <= bbox_max[0] and bbox_min[1] <= pos[1] <= bbox_max[1] and bbox_min[2] <= pos[2] <= bbox_max[2]):
            break
        if transmittance < 0.01:
            break
            
        density = trilinear_interpolate(volume, pos)
        alpha_sample = density * step_size
        color_sample = transfer_function(density)
        
        accumulated_color = (accumulated_color[0] + transmittance * alpha_sample * color_sample[0],
                             accumulated_color[1] + transmittance * alpha_sample * color_sample[1],
                             accumulated_color[2] + transmittance * alpha_sample * color_sample[2])
        transmittance *= (1.0 - alpha_sample)
        
        pos = (pos[0] + ray_direction[0] * step_size, pos[1] + ray_direction[1] * step_size, pos[2] + ray_direction[2] * step_size)

    final_color = (accumulated_color[0] + transmittance * background_color[0],
                   accumulated_color[1] + transmittance * background_color[1],
                   accumulated_color[2] + transmittance * background_color[2])
    return final_color, 1.0 - transmittance
```

## Subtopics

### [Ray Marching Volume Rendering with Geometry Occlusion](2066-ray-marching-volume-rendering-with-geometry-occlusion.md)
A front-to-back ray marching technique that renders a 3D volume texture by stepping along rays from the camera, compositing color and opacity, and using pre-rendered opaque geometry to occlude the volume and adjust sampling rates. It solves the problem of self-occlusion in volume rendering by decoupling the occlusion estimation from the ray step, using spatial averaging of a pre-rendered occlusion texture to modulate the current slice's contribution. Unlike standard front-to-back ray casting which integrates opacity along the ray, this method stops the volume march at opaque geometry surfaces, preventing the volume from rendering "through" solid objects. It differs from its sibling [Volumetric Raycasting](3462-volumetric-raycasting.md) by explicitly handling geometry occlusion via depth buffer checks, and from [Image-space Volume Ray Marching](20131-image-space-volume-ray-marching.md) by relying on explicit bounding box intersection rather than screen-space ray reconstruction.

### [Volumetric Ray Marching for Fire](2578-volumetric-ray-marching-for-fire.md)
Volumetric Ray Marching for Fire is a GPU-based technique for rendering fire and smoke simulations by ray marching through 3D volume textures. It decouples the simulation from the rendering pipeline, allowing multiple fire instances to share a fixed pool of simulation resources while rendering them via fragment shaders that sample temperature and smoke density fields. It composites emissive fire and absorptive smoke using front-to-back alpha blending while using a scene depth buffer for occlusion culling. The final pixel color is calculated as the average of the samples weighted by the length of the ray inside the target volume. It builds on Ray Marching Volume Rendering by adding specific fire physics (temperature-based emission) and a shared simulation slot architecture.

### [Raycasting with Transfer Function and Shading](3773-raycasting-with-transfer-function-and-shading.md)
This method performs direct volume ray casting by sampling a 3D texture and a 1D transfer function texture, applying gradient-based diffuse shading and jittered ray stepping to render a volume defined by 3D textures. It distinguishes itself from standard raycasting by using an isovalue threshold to gate the transfer function lookup and opacity correction, and by decoding pre-sampled gradient vectors for lighting calculations. It builds on [Volumetric Raycasting](3462-volumetric-raycasting.md) by replacing on-the-fly gradient computation with texture lookups and adding isovalue-based selection logic.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot R)$, where $N$ is the number of pixels (resolution) and $R$ is the number of samples per ray. Performance depends on the image resolution and the step size (number of samples per ray) [S4, book][S20, unofficial].
*   **Memory Complexity:** $O(V)$, where $V$ is the size of the 3D volume texture. Additional memory is required for intermediate buffers if multi-pass techniques are used [S4, book][S12, unofficial].
*   **Scaling:** Scales well with GPU parallelism as each pixel's ray is independent. Performance depends on the size of the volume and the resolution with which the ray samples the volume [S4, book].
*   **Strengths:** High visual quality, handles complex internal structures, supports arbitrary transfer functions, and integrates naturally with lighting and shadowing [S9][S17, unofficial][S23].
*   **Limitations:** Computationally expensive for high-resolution volumes, prone to aliasing if step size is not tuned, and difficult to accelerate with traditional triangle-based spatial structures (requires voxel-based acceleration like 3D grids or octrees) [S4, book][S23].
*   **When to Use:** Ideal for scientific visualization (CT/MRI scans), atmospheric effects (smoke, clouds), and real-time volumetric effects in games where visual fidelity is prioritized over extreme performance [S4, book][S6, unofficial][S9, S23].
*   **When Not to Use:** When rendering extremely large volumes (e.g., global climate models) where performance is critical, or when the volume is sparse and sparse voxel octrees (SVO) or ray marching with depth testing are more appropriate [S1, S18, unofficial].

## Background
Volumetric Raycasting originated in the early 1990s as a method for visualizing 3D scalar fields without surface extraction [S1, unofficial]. Key early works include the "Projected Tetrahedra" method by Shirley and Tuchman (1990) and the development of direct volume rendering techniques that integrated opacity and color along rays [S1, unofficial]. The technique became widely adopted with the advent of GPU hardware acceleration, allowing real-time ray marching through 3D textures in fragment shaders [S4, book][S6, unofficial]. It is now a standard technique in medical imaging, scientific visualization, and real-time graphics engines [S9][S17, unofficial][S23].

## Sources
[S1] Unstructured Volume Rendering Unstructured Volume Rendering. Grid Types. Structured Grids:. uniform. regular. rectilinear. curvilinear. Unstructured Grids:. regular. irregular. hybrid. curv, https://www.slideserve.com/tmauriello/unstructured-volume-rendering-powerpoint-ppt-presentation, fetched 2026-10-25 (unofficial)
[S2] MangoButtermilch/texturinator, https://github.com/MangoButtermilch/texturinator, fetched 2026-10-26 (unofficial)
[S3] Rintarooo/volume_rendering_plot, https://github.com/Rintarooo/volume_rendering_plot, fetched 2026-10-26 (unofficial)
[S4] 3D Volume Visualization of Environmental Data in the Web, https://doi.org/10.1007/978-3-319-89935-0_38, fetched 2026-10-26 (book)
[S5] GitThirteen/vis-magnus-2018, https://github.com/GitThirteen/vis-magnus-2018, fetched 2026-10-26 (unofficial)
[S6] ShengzhiWu/taichi-volume-renderer, https://github.com/ShengzhiWu/taichi-volume-renderer, fetched 2026-10-26 (unofficial)
[S7] tzhazuma/Fluid_simulation, https://github.com/tzhazuma/Fluid_simulation, fetched 2026-10-26 (unofficial)
[S8] JaneliaSciComp/web-vol-viewer, https://github.com/JaneliaSciComp/web-vol-viewer, fetched 2026-10-26 (unofficial)
[S9] Volume Rendering - File Referenced Smoke - SideFX, https://www.sidefx.com/docs/houdini/examples/nodes/out/ifd/Volume_Smoke.html, fetched 2026-10-26
[S10] jarusified/WebGL-Volume-rendering, https://github.com/jarusified/WebGL-Volume-rendering, fetched 2026-10-27 (unofficial)
[S11] 1vx-437312114/webgl_volume_renderer, https://github.com/1vx-437312114/webgl_volume_renderer, fetched 2026-10-27 (unofficial)
[S12] Volumetric Fog Using 3D Textures in OpenGL - opengl, https://salivity.github.io/opengl/article/volumetric-fog-using-3-d-textures-in-open-gl, fetched 2026-10-27 (unofficial)
[S13] pyx61198/volume_rendering, https://github.com/pyx61198/volume_rendering, fetched 2026-10-27 (unofficial)
[S14] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)
[S15] ldarnbr/volumetric-cloud-renderer, https://github.com/ldarnbr/volumetric-cloud-renderer, fetched 2026-10-27 (unofficial)
[S16] Linyou/taichi-ngp-renderer, https://github.com/Linyou/taichi-ngp-renderer, fetched 2026-10-27 (unofficial)
[S17] A visual guide to voxels - Tiger's Place, https://tigerabrodi.blog/a-visual-guide-to-voxels, fetched 2026-10-27 (unofficial)
[S18] Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, https://github.com/Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, fetched 2026-10-27 (unofficial)
[S19] More on Volume Rendering, https://www.heavy.ai/technical-glossary/volume-rendering, fetched 2026-10-28
[S20] here, https://github.com/Donitzo/three.js-volume-renderer, fetched 2026-10-28 (unofficial)
[S21] The Shear-Warp algorithm. Rendering a sliced volume is replaced by ..., https://www.researchgate.net/figure/The-Shear-Warp-algorithm-Rendering-a-sliced-volume-is-replaced-by-shearing-the-volume_fig1_228912978, fetched 2026-10-28 (unofficial)
[S22] Hybrid Parallelism for Volume Rendering on Large, Multi-core Systems, https://digital.library.unt.edu/ark:/67531/metadc1014417/?q=scientific volume visualization, fetched 2026-10-28
[S23] Project 3 - Volume Rendering and Transfer Functions, https://www.cs.purdue.edu/homes/xmt/classes/CS530/spring2018/project3.html, fetched 2026-10-28
[S24] Qwen version of Ct Volume Rendering, https://www.flyriver.com/q/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S25] Participating media, https://imaging.cs.cmu.edu/15-468/2024_spring/lectures/lecture_12.pdf, fetched 2026-10-29 (unofficial)
[S26] Volumetric Cloud Rendering - Jack Tollenaar, https://www.jacktollenaar.top/articles/clouds.html, fetched 2026-10-29 (unofficial)
[S27] A Visual Exploration of Neural Radiance Fields, https://djrhails.github.io/post--radiance-fields/, fetched 2026-10-29 (unofficial)
[S28] Volumetric Clouds with 3D Perlin-Worley Noise in OpenGL, https://salivity.github.io/opengl/article/volumetric-clouds-with-3-d-perlin-worley-noise-in-open-gl, fetched 2026-10-29 (unofficial)
[S29] PVA: Pixel-aligned Volumetric Avatars, https://doi.org/10.48550/arxiv.2101.02697, fetched 2026-10-30 (unofficial)
[S30] 体绘制（Volume Rendering）概述- jack船长大哥, https://www.cnblogs.com/skiwnchiwns/p/10167897.html, fetched 2026-10-30 (unofficial)
[S31] Volume Rendering in Unity3D - Speaker Deck, https://speakerdeck.com/mlavik1/volume-rendering-in-unity3d, fetched 2026-10-30 (unofficial)
[S32] How does notch's new graphics engine work?, https://computergraphics.stackexchange.com/questions/6193/how-does-notchs-new-graphics-engine-work, fetched 2026-10-26 (unofficial)
