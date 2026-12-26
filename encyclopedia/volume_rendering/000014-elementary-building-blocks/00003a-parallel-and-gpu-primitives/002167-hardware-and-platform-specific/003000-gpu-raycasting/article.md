# GPU Raycasting

Also called: Basic Raycasting, Direct volume ray casting on GPUs, Hardware-accelerated Volume Raycasting, Ray-casting algorithm base on GPU, Ray-casting algorithm based GPU, Stegmaier's approach, rectilinear volume ray caster on GPU

## Overview
GPU Raycasting is a direct volume rendering technique that generates 2D images from 3D data fields by casting rays through the volume, processed by the GPU fragment shader for parallel calculation of resampling and image synthesis [S2, S4]. It approximates the volume rendering integral by sampling at a finite number of positions along each ray [S1, unofficial]. Unlike object-order techniques like slice rendering, it generates high-quality images and supports acceleration methods like early ray termination, but suffers from highly irregular memory access that undermines caching [S4]. It appears to sidestep the visibility order limitations and polygonization (PT) accuracy issues but has its own accuracy limitations regarding ray-triangle intersections [S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume data (scalar field), transfer function (color and opacity mapping), ray entry point ($p_{in}$), ray exit point ($p_{out}$), and ray direction step size ($rayDir$) [S2].
*   **Output:** Final color ($destColor$) and opacity ($remainOpacity$) for each pixel [S2].

**Data Structures:**
*   **3D Texture:** Stores the volume dataset [S2].
*   **1D Texture:** Stores the transfer function (opacity and color mapping) [S2].
*   **Shader Files:** Implementation typically consists of a vertex shader (`mpr_ray_casting.vs`) and a fragment shader (`mpr_ray_casting.fs`) [S3, unofficial].
*   **CPU Class:** A C++ class named `VolumePainter` configures and dispatches the ray casting, with execution in `_paintImpl` [S3, unofficial].

**Numbered Steps:**
1. Calculate incident point of current direction of line of sight, the most distant point, and convert them into volume texture coordinates [S2].
2. Calculate sampling step $rayDir$ according to volume data [S2].
3. Sample volume texture and accumulate the value of color synthesis and opacity [S2].
4. Decide whether the sampling distance is greater than the maximum distance or the accumulation of opacity is more than 1 [S2].
5. Output the value of color [S2].

**Formulas:**
The position of the $i$-th resampling point is calculated as [S2]:
$$ pos = p_{in} + i \cdot rayDir \cdot \frac{p_{out} - p_{in}}{\|p_{out} - p_{in}\|} $$
where $i \in \mathbb{N}$ is the index of the resampling point [S2]. If $pos - p_{in} > p_{out} - p_{in}$, the resampling point is out of volume data [S2].

The color and opacity are accumulated using front-to-back compositing [S2]:
$$ destColor_i = destColor_{i-1} + color \cdot remainOpacity_{i-1} $$
$$ remainOpacity_i = remainOpacity_{i-1} \cdot (1.0 - opacity) $$
where $destColor_i$ is the color value after passing through the $i$-th volume element, and $remainOpacity_i$ is the opacity value after passing through the $i$-th volume element [S2].

**Parameters:**
*   $p_{in}$: Position of ray entering data volume [S2].
*   $p_{out}$: Position of ray running out of data volume [S2].
*   $rayDir$: Step vector (normalized direction scaled by sampling distance) [S2].
*   $t_{Max}$: Total number of sampling points [S2].

**Edge Cases and Pitfalls:**
*   **Out of Bounds:** If $pos - p_{in} > p_{out} - p_{in}$, the point is outside the volume [S2].
*   **Termination:** The loop terminates if $t \ge t_{Max}$ or $remainOpacity < 0.0039$ (equivalent to $1/255$) [S2].
*   **Accuracy:** Accuracy limitations of ray-triangle intersections can lower image quality [S6, unofficial].
*   **Memory:** Requires all data to be resident in GPU memory, limiting dataset size compared to CPU-streaming methods [S6, unofficial].

**Pseudocode:**
The following pseudocode represents the fragment shader logic for a single ray [S2]. All helper calls are replaced with standard operations to ensure self-containment.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard helper definitions
def sample_3d_texture(tex, pos):
    return tex[pos]  # Standard 3D texture lookup

def map_value_to_scalar(value):
    return value  # Standard scalar extraction

def sample_1d_texture(tex, scalar):
    return tex[scalar]  # Standard 1D texture lookup

def compute_shading(value):
    return (value, value, value)  # Standard shading approximation

# Initialization
destColor = (0.0, 0.0, 0.0, 0.0)  # initialColor()
remainOpacity = 1.0 - destColor[3]
t = 0
pos = p_in
inside = True

# Main Loop
while inside:
    # Check if current position is within volume bounds
    if (pos - p_in) > (p_out - p_in):
        inside = False
        break
    
    # Sample volume data
    value = sample_3d_texture(dataSetTexture, pos)
    
    # Map value to scalar property
    scalar = map_value_to_scalar(value)
    
    # Get opacity from transfer function
    opacity = sample_1d_texture(opacityTexture, scalar)
    
    # Accumulate if opaque
    if opacity > 0.0:
        # Calculate lighting/shading
        color = compute_shading(value)
        color = color * opacity
        
        # Composite color
        destColor = destColor + color * remainOpacity
        
        # Update remaining opacity
        remainOpacity = remainOpacity * (1.0 - opacity)
    
    # Advance ray
    pos = pos + rayDir
    t = t + 1
    
    # Termination conditions
    # 1/255 = 0.0039
    if t >= tMax or remainOpacity < 0.0039:
        inside = False

# Output
gl_FragColor = destColor
gl_FragColor.a = 1.0 - remainOpacity
```

## Subtopics

### [GPU Ray Casting with Fast Intersection](7032-gpu-ray-casting-with-fast-intersection.md)
This method implements a single-pass GPU ray casting technique that tests each ray for intersection with the volume exactly once per rendering pass, supporting one object per pass. It solves the problem of efficiently rendering volumetric data by avoiding complex hierarchical data structures for empty space skipping, relying instead on a simplified fast intersection test effective for single-intersection scenarios. It differs from its sibling [GPU-based Ray Casting](7131-gpu-based-ray-casting.md) by explicitly optimizing for a single intersection per ray and utilizing a specific camera projection geometry defined in normalized coordinates, whereas general GPU ray casting may employ more complex traversal structures or multiple passes.

### [GPU-based Ray Casting](7131-gpu-based-ray-casting.md)
GPU-based ray casting is a rendering technique that computes ray intersections using fragment shaders, advancing one intersection inside the mesh at a time while evaluating the volume rendering integral. It appears to sidestep the limitations of visibility orders and polygonization (PT) by avoiding explicit visibility order computation and many PT accuracy issues. Unlike PT, it does not stream data from CPU memory but requires all data to be resident in GPU memory, which limits the size of datasets that can be rendered.

### [GPU Ray Casting with Depth Peeling and Tile-Based Subdivision](7813-gpu-ray-casting-with-depth-peeling-and-tile-based-subdivisio.md)
This method addresses the problem of rendering non-convex meshes and handling varying intersection densities in GPU-based ray casting. It combines screen-space tiling to optimize fragment processing with a depth-peeling technique to correctly handle ray re-entry into non-convex volumes without requiring convexification or imaginary cells. It sets itself apart from earlier GPU ray casters by replacing 3D texture mesh representations with more compact 2D textures and by using hardware occlusion queries for automatic termination of the peeling process.

### [Recursive Ray-casting for Global Illumination](8544-recursive-ray-casting-for-global-illumination.md)
Recursive Ray-casting for Global Illumination is an extension of GPU-based volume ray-casting that computes specular reflection and refraction effects at interactive frame rates by processing a ray-caster multiple times with different entry and exit points, supporting both Direct Volume Rendering (DVR) and isosurface rendering. Unlike techniques that focus on the exchangeability of ray-casters, this method aims to combine specular reflection and refraction effects within a single image.

### [FPGA-based Raycasting](8615-fpga-based-raycasting.md)
FPGA-based raycasting refers to specialized hardware architectures, specifically the UVIZARD and VIZARD II systems developed at the University of Tübingen, designed to accelerate perspective volume raycasting on custom PCI boards. Unlike later general-purpose GPU solutions, these systems require long pre-processing times to configure the hardware. The architecture is distinguished by its implementation of early ray-termination and a table-based gradient vector lookup scheme on field-programmable gate arrays (FPGAs).

### [Single Scattering Illumination](9628-single-scattering-illumination.md)
Single Scattering Illumination is a volumetric lighting model that computes the radiance contribution of light undergoing exactly one scattering event within a participating medium. It distinguishes between light scattered along the view ray (Direct Single Scattering, DSS) and light scattered along illumination rays from scene points (Indirect Single Scattering, ISS). Unlike basic volume rendering that often ignores volumetric shadows, this method provides an analytic formulation for both contributions, including occlusion handling via shadow volumes, enabling real-time hardware rendering.

### [Distributed Volume Raycasting with Bricks](9869-distributed-volume-raycasting-with-bricks.md)
Distributed Volume Raycasting with Bricks is a parallel rendering technique that subdivides a volumetric dataset into convex subvolumes (bricks), assigning each to a separate node in a cluster for independent GPU raycasting. It differs from single-GPU methods by distributing the computational load across multiple machines and using software-based compositing to handle the final image assembly, thereby avoiding hardware blending limitations and `glReadPixels` performance bottlenecks.

### Stochastic Ray Shifting
A technique applied during ray casting to reduce banding artifacts by shifting ray origins stochastically [S7]. It is controlled by a boolean parameter "Apply Noise" in the UI that toggles the application of stochastic ray-shifting [S7].

### RTX Hardware Acceleration
RTX GPUs (starting with Turing architecture) have specialized hardware dedicated to ray casting, accelerating ray queries beyond what is achievable with general GPU parallelization alone [S8, unofficial]. The principal RTX engine provides hardware acceleration for determining the first thing a ray hits in a BVH [S8, unofficial]. Pre-RTX GPUs (e.g., Volta K80, GV100) do not have hardware specifically dedicated to ray casting; acceleration relies on general parallelism or leveraging bits of somewhat special-purpose hardware not dedicated to ray casting [S8, unofficial]. RTX hardware acceleration is exposed via OptiX, DirectX, and Vulkan APIs, but not via CUDA [S8, unofficial]. Using these APIs provides higher speeds, lower power requirements, and reduces effort by providing built-in intersection and traversal logic [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of sampling points per ray and the number of pixels [S1, unofficial][S2].
*   **Memory Complexity:** Requires the entire volume dataset to be resident in GPU memory [S6, unofficial]. This limits the size of datasets that can be rendered compared to methods that stream data from CPU memory [S6, unofficial].
*   **Performance:** Can give interactive results for reasonably sized data sets, even with on-the-fly gradient calculation and local illumination [S4]. More advanced techniques such as gradient filtering or ambient occlusion are still problematic because of the large number of volume samples required [S4].
*   **Strengths:** High image quality, inherent flexibility, simple implementation on programmable GPUs, and support for acceleration techniques like early ray termination (ERT) or empty space skipping [S4].
*   **Limitations:** Highly irregular memory access undermines caching [S4]. Accuracy limitations of ray-triangle intersections can lower image quality [S6, unofficial]. Requires all data in GPU memory [S6, unofficial].
*   **When to Use:** When high visual quality is required and the dataset fits in GPU memory [S6, unofficial]. Suitable for interactive visualization where flexibility in transfer functions and lighting is needed [S4].
*   **When Not to Use:** When datasets are too large to fit in GPU memory, or when strict geometric accuracy is required and ray-triangle intersection errors are unacceptable [S6, unofficial].

## Background
GPU Raycasting was introduced by Kruger in 2003, making it feasible from a computational standpoint due to advances in graphics hardware and algorithms [S5, unofficial]. It was initially applied to medical visualization, such as studying the evolution of brain white matter lesions over time, setting a milestone for multi-subject medical visualization [S5, unofficial]. The technique leverages the extremely parallel architecture of GPUs, implemented within projects like 'vize' [S3, unofficial]. It is often implemented using general-purpose GPU programming techniques (GPGPU), skipping most geometry functionality and using fragment shaders [S4].

## Sources
[S1] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S2] Volume Rendering of 3D Borehole Data Based on GPU, https://doi.org/10.2991/icsem.2013.181, fetched 2026-10-26
[S3] oprogramadorreal/vize, https://github.com/oprogramadorreal/vize, fetched 2026-10-26 (unofficial)
[S4] AN ADVANCED VOLUME RAYCASTING TECHNIQUE ..., https://pdfs.semanticscholar.org/102e/328f78bd5f5f07b13b172fae5f6cf58c818e.pdf, fetched 2026-10-26
[S5] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S6] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S7] VStudio - A Framework for Interactive Volume Visualization, https://www.cg.tuwien.ac.at/courses/Visualisierung/2008-2009/Beispiel1/Hausmair/index.html, fetched 2026-10-27
[S8] Is Hardware Accelerated Min/Max Ray Casting Available with Cuda/Optix?, https://stackoverflow.com/questions/66978061/is-hardware-accelerated-min-max-ray-casting-available-with-cuda-optix, fetched 2026-10-26 (unofficial)
