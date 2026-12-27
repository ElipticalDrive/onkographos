# VOGUE Architecture


## Overview
The VOGUE architecture is a modular, add-on hardware accelerator designed for high-performance, interactive volume ray-casting on single-user workstations [S2, S4]. It maps an efficient image-order ray-casting algorithm directly onto a fully pipelined, custom VLSI architecture to achieve high rendering performance [S4]. Unlike general-purpose GPU approaches, VOGUE uses four dedicated chips to autonomously process complete rays, supporting unrestricted Phong illumination and depth cueing [S2]. It is distinguished from siblings like VIRIM (which replicates memory) and Cube-3 (which uses a single skewed memory) by partitioning the dataset and distributing subvolumes over multiple units [S4].

## How it works
**Inputs and Outputs:**
*   **Input:** The host computer defines a ray for each pixel (initial position and incremental values to the next resampling location) and sends it to the accelerator [S1, unofficial][S2][S3, unofficial].
*   **Output:** The final pixel color, composited from the ray samples, is returned to the host [S1, S3, unofficial].

**Data Structures:**
*   **VoluMem:** A fully-parallel, eight-way interleaved memory system. It stores the volume dataset. The interleaving allows eight voxels surrounding a trilinear resampling location to be retrieved in parallel [S2].
*   **Classification LUTs:** Three Lookup Tables store:
    1.  Specular coefficient
    2.  Color
    3.  Opacity
    These are indexed using the sample value, gradient vector, and gradient magnitude [S2].
*   **Sub-block Partitioning:** In multi-module configurations, the global dataset is partitioned into sub-blocks [S2]. Each sub-block is locally partitioned using eight-way memory interleaving and stored in a specific module's VoluMem [S2]. Boundary voxels are replicated among adjacent rendering modules to handle edge cases [S2].

**Numbered Steps:**
1.  **Address Generation (ASQ):** The Address SeQuencer (ASQ) receives the ray's initial position and incremental values from the host. It computes the addresses for the eight voxels surrounding the current resampling location [S2].
2.  **Memory Access (VoluMem):** The VoluMem retrieves the eight neighboring voxels in parallel [S2].
3.  **Interpolation (REX):** The Reconstructor EXtractor (REX) performs trilinear interpolation:
    *   Adjacent voxels are used in linear interpolations to compute edge-values [S2].
    *   Pairs of edge-values are used in linear interpolations to compute face-values [S2].
    *   A final linear interpolation uses a pair of opposite face-values to compute the final sample value [S2].
    *   The unit is pipelined, producing one interpolation value per clock cycle [S2].
4.  **Gradient Computation (REX):**
    *   **Fast Mode (8-voxel):** Uses the opposite face-values computed during interpolation [S2]. Requires 1 memory access per sample [S2].
    *   **Intermediate Mode (32-voxel):** Requires 4 memory accesses [S2].
    *   **High Quality Mode (56-voxel):** Requires 7 memory accesses [S2].
    *   The REX produces one gradient vector and magnitude per clock cycle using three pipelined square units and one square root unit [S2].
5.  **Classification Lookup:** The sample value, gradient, and gradient magnitude are used to index the Classification LUTs to retrieve specular coefficient, color, and opacity [S2].
6.  **Shading (COLOSSUS):**
    *   Inputs: Specular coefficient (from LUT), gradient vector, light vector, and ambient coefficient [S2].
    *   Implementation: Unrestricted Phong illumination and depth cueing.
    *   Optimization: Operands are converted to logarithms to reduce multiplication/division to addition/subtraction. Exponentiation is reduced to a multiply [S2].
    *   *Pitfall:* Fast logarithmic converters are necessary for this stage [S2].
7.  **Compositing (COMET):**
    *   Inputs: Opacity (from LUT) and color values (from COLOSSUS) [S2].
    *   Process: Shaded samples are composited using standard volume rendering integration (e.g., front-to-back alpha blending) to produce the final pixel color [S2].
8.  **Return:** The final pixel color is passed to the frame buffer/host [S1, S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_ray(ray_origin, ray_direction, step_size, light_vector, ambient_coeff, luts):
    """
    Processes a single ray through the VOGUE pipeline.
    Returns the final pixel color.
    """
    current_pos = ray_origin
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    transmittance = 1.0

    while transmittance > 0.001:
        # 1. ASQ: Generate addresses for 8 neighboring voxels
        # Host computes initial position and increments; ASQ handles addressing
        voxel_neighbors = get_8_voxels(current_pos)
        
        # 2. REX: Trilinear Interpolation
        # Stage 1: Edge values
        edge_values = linear_interpolate_edges(voxel_neighbors)
        # Stage 2: Face values
        face_values = linear_interpolate_faces(edge_values)
        # Stage 3: Final sample value
        sample_value = linear_interpolate_faces(face_values)
        
        # 3. REX: Gradient Computation
        # Fast mode uses opposite face-values from interpolation
        gradient_vector = compute_gradient_fast_mode(face_values)
        gradient_magnitude = compute_magnitude(gradient_vector)
        
        # 4. Classification: Lookup LUTs
        specular_coeff = luts.specular.lookup(sample_value, gradient_magnitude)
        base_color = luts.color.lookup(sample_value, gradient_magnitude)
        opacity = luts.opacity.lookup(sample_value, gradient_magnitude)
        
        # 5. COLOSSUS: Shading (Phong Illumination)
        shaded_color = phong_shading(
            base_color, 
            specular_coeff, 
            gradient_vector, 
            light_vector, 
            ambient_coeff
        )
        
        # 6. COMET: Compositing
        alpha = opacity * transmittance
        accumulated_color += shaded_color * alpha
        accumulated_opacity += alpha * transmittance
        transmittance *= (1.0 - opacity)
        
        # Advance ray
        current_pos += ray_direction * step_size
        
    return accumulated_color

def get_8_voxels(pos):
    # Not given in the sources.
    pass

def linear_interpolate_edges(voxels):
    # Not given in the sources.
    pass

def linear_interpolate_faces(edge_values):
    # Not given in the sources.
    pass

def compute_gradient_fast_mode(face_values):
    # Not given in the sources.
    pass

def compute_magnitude(gradient_vector):
    # Not given in the sources.
    return sqrt(sum(v**2 for v in gradient_vector))

def phong_shading(color, specular, gradient, light, ambient):
    # Not given in the sources.
    pass
```

**Parameters:**
*   **Gradient Modes:**
    *   Fast: 8-voxel gradient, 1 memory access/sample [S2].
    *   Intermediate: 32-voxel gradient, 4 memory accesses/sample [S2].
    *   High Quality: 56-voxel gradient, 7 memory accesses/sample [S2].
*   **Parallelism:** Up to 64 basic units can be connected via a ring network [S4].
*   **Network:** Ring-connected cubic network with 5.2 GB/s throughput per link for 64 boards [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Logarithmic Conversion:** The COLOSSUS chip requires fast logarithmic converters to handle the conversion of operands to logarithms for the Phong model. Slow converters will bottleneck the shading stage [S2].
*   **Boundary Handling:** Boundary voxels must be replicated among adjacent rendering modules to ensure correct interpolation at sub-block boundaries [S2].

## Operating characteristics
*   **Time Complexity:** The architecture is fully pipelined, producing one interpolation value, one gradient vector/magnitude, and one shaded sample per clock cycle per module [S2].
*   **Memory Complexity:** VoluMem is organized as an eight-way interleaved system. In multi-module setups, the dataset is partitioned, requiring replication of boundary voxels [S2].
*   **Performance:**
    *   Single module: Estimated 2.5 frames per second for $256^3$ datasets [S1, S3, unofficial].
    *   Eight modules (Fast mode): Estimated 25 frames per second for $256^3$ datasets [S2].
    *   Eight modules (High quality mode): Estimated 10 frames per second for $256^3$ datasets [S2].
    *   64 modules: Estimated 20 projections per second for $512^3$ datasets [S3, unofficial].
*   **Strengths:** High image quality with unrestricted Phong illumination; compact design; modular scalability (trade machine size for performance) [S2, S4].
*   **Limitations:** Fixed-function hardware (less flexible than programmable GPUs); requires custom VLSI chips; logarithmic conversion hardware complexity [S2, S4].
*   **When to use:** Interactive volume visualization on single-user workstations where high image quality and specific lighting models (Phong) are required, and custom hardware is available [S2, S4].
*   **When not to use:** When flexibility for arbitrary shaders or non-Phong lighting is needed; when budget/preference favors general-purpose GPU solutions [S4].

## Background
The VOGUE architecture was developed at the University of Tübingen, Germany [S2]. It was designed as a special-purpose volume rendering architecture to provide high-quality, volume-rendered images with multiple light sources using four custom VLSI chips: Address SeQuencer (ASQ), VoluMem, Reconstructor EXtractor (REX), COLOSSUS, and COMET [S2]. The project aimed to make interactive volume visualization available in single-user workstations by mapping an efficient image-order ray-casting algorithm directly onto a pipelined architecture [S4]. It is one of the early research architectures for volume rendering, alongside VIRIM, Cube, and VIZARD [S1, unofficial][S2][S3, unofficial].

## Sources
[S1] Overview of Volume Rendering, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] Ray Casting Architectures for Volume Visualization, https://vcg.seas.harvard.edu/publications/19990101-ray-casting-architetures-for-volume-visualization/paper, fetched 2026-10-27
[S3] Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S4] Three Architectures for Volume Rendering, https://vcg.seas.harvard.edu/publications/19950801-three-architectures-for-volume-rendering/paper, fetched 2026-10-29
