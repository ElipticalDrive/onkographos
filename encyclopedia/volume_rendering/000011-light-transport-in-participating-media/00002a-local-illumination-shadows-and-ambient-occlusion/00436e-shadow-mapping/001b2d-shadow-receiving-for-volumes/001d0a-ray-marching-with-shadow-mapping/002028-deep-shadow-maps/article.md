# Deep Shadow Maps

Also called: Deep Shadow Mapping, Deep Opacity Maps [S1, unofficial]

## Overview
Deep Shadow Maps (DSM) are a shadow mapping technique for volume rendering that stores a curve of volume density (accumulated alpha/absorption) as a function of distance along the view ray, rather than just the depth to the nearest occluder [S1, unofficial][S2]. This allows for the efficient simulation of shadows cast by semi-transparent and complex volumetric structures [S2]. Unlike standard shadow maps which only handle opaque occlusion, or opacity shadow maps which store discrete alpha values, DSMs approximate the shadow function with linear segments, offering a more compact representation that requires fewer hardware resources while supporting semi-transparent occluders [S2]. It is a unidirectional technique, typically supporting only a single light source located outside the volume [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset (transfer function and density field), a single light source (directional or point, outside the volume), and an error threshold parameter $\epsilon$ controlling approximation precision [S2].
*   **Output:** A Deep Shadow Map texture stack (layers of 2D textures) and the final rendered image with volumetric shadows applied [S2].

**Data Structures:**
The Deep Shadow Map is a stack of 2D textures (layers) [S2]. Each layer stores information about a segment of the shadow ray's path [S2].
*   **Layer Layout:** Each texel in a layer stores:
    1.  Distance to the light source $d_i$ [S2].
    2.  Accumulated alpha value (absorption) at that distance, denoted $\alpha_i$ [S2].
    *   Not given in the sources.

**Mathematical Formulation:**
The general form for light transport in volumes using DSMs accounts for extinction along the path from the surface point to the volume point [S4, unofficial]:
$$DSM(\mathbf{x}, \hat{\mathbf{n}}) = \frac{H}{4\pi} \int d^2 \sigma \sqrt{g(\vec{\sigma})} \delta(\Pi(\hat{\mathbf{n}}) \cdot (\mathbf{x} - \mathbf{X}(\vec{\sigma}))) \times \exp \left\{ - \int_0^{\hat{\mathbf{n}} \cdot (\mathbf{x} - \mathbf{X}(\vec{\sigma}))} ds c(\mathbf{x} - \hat{\mathbf{n}}s) \right\} \times \theta_H(\hat{\mathbf{n}} \cdot (\mathbf{x} - \mathbf{X}(\vec{\sigma}))) F(\vec{\sigma}, \hat{\mathbf{n}})$$
where $H$ is light intensity, $\sigma$ is surface parameterization, $g$ is metric determinant, $\Pi$ projects to the shadow map plane, $\mathbf{X}(\vec{\sigma})$ is surface position, $c$ is extinction coefficient, $\theta_H$ is Heaviside step function, and $F$ is light term [S4, unofficial].

**Algorithm Steps:**
1.  **Initialize:** For each pixel in the shadow map (viewed from the light), cast a shadow ray into the volume [S2].
2.  **First Hit:** Compute the first hit point of the shadow ray with the volume [S2]. Store the distance to the light $d_0$ and the accumulated alpha value $\alpha_0$ (typically 0) in the first layer of the DSM [S2].
3.  **Traverse and Approximate:** Traverse the shadow ray through the volume samples [S2]. Maintain a linear approximation of the alpha function $\alpha(d)$ over the current depth interval [S2].
4.  **Error Check:** At each sample point $d_k$, calculate the accumulated alpha $\alpha_k$ [S2]. Determine if the alpha function lies within the error bounds defined by $\pm \epsilon$ around the current linear segment [S2]. The error threshold $\epsilon$ constrains the variance of the linear approximation [S2]. If the alpha function exceeds the range $[\alpha_{linear}(d_k) - \epsilon, \alpha_{linear}(d_k) + \epsilon]$, the current linear segment is insufficient [S2].
5.  **Store New Segment:** When the error threshold is exceeded:
    *   Store the distance of the *previous* sample $d_{k-1}$ and the accumulated alpha value $\alpha_{k-1}$ in the *next* layer of the DSM [S2].
    *   Start a new linear segment approximation from this point [S2].
6.  **Repeat:** Continue traversing and checking the error threshold until the ray exits the volume or all DSM layers are filled [S2].
7.  **Apply Shadows:** Use the resulting shadowing information during volume rendering [S2]. Commonly, this diminishes the diffuse reflectance $L_{diff}$ in gradient-based shading or directly modulates the emissive contribution $L_e$ at position $\tilde{x}$ [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_deep_shadow_map(volume_sampler, light_position, light_direction, error_threshold, max_layers=32):
    """
    Generates a Deep Shadow Map for a single light source.
    volume_sampler: function that returns (extinction, hit_distance) for a ray origin and direction.
    light_position: 3D position of the light source.
    light_direction: direction vector from volume to light.
    error_threshold: epsilon for linear approximation variance.
    max_layers: maximum number of texture layers to allocate.
    """
    layers = []
    width, height = 1024, 1024  # [G] Standard shadow map resolution
    step_size = 0.1  # [G] Sample step size, not specified in sources

    for y in range(height):
        for x in range(width):
            # [G] Shadow maps are rendered from the light's perspective
            ray_origin = light_position
            ray_direction = -light_direction

            # Find first hit with volume
            _, hit_dist = volume_sampler(ray_origin, ray_direction)
            if hit_dist is None:
                continue

            # Distance from first hit to light
            dist_to_light = hit_dist
            accumulated_alpha = 0.0

            # Layer 0: first hit point
            layers.append([[0.0, 0.0] for _ in range(width * height)])
            layers[-1][y * width + x] = [dist_to_light, 0.0]

            segment_start_dist = dist_to_light
            segment_start_alpha = 0.0
            prev_dist = dist_to_light
            prev_alpha = 0.0
            current_dist = dist_to_light
            layer_idx = 0

            while current_dist < dist_to_light and layer_idx < max_layers:
                current_dist += step_size
                ext, _ = volume_sampler(ray_origin + ray_direction * current_dist, ray_direction)
                if ext is None:
                    break
                accumulated_alpha += ext * step_size

                # Linear approximation error check
                if prev_dist > segment_start_dist:
                    slope = (prev_alpha - segment_start_alpha) / (prev_dist - segment_start_dist)
                    expected_alpha = segment_start_alpha + slope * (current_dist - segment_start_dist)
                    error = abs(accumulated_alpha - expected_alpha)
                else:
                    error = 0.0

                if error > error_threshold:
                    # Store previous sample in next layer
                    layer_idx += 1
                    if layer_idx < max_layers:
                        layers.append([[0.0, 0.0] for _ in range(width * height)])
                        layers[-1][y * width + x] = [prev_dist, prev_alpha]
                    else:
                        break

                    # Start new segment
                    segment_start_dist = current_dist
                    segment_start_alpha = accumulated_alpha

                prev_dist = current_dist
                prev_alpha = accumulated_alpha

    return layers
```

**Parameters:**
*   **Error Threshold ($\epsilon$):** Controls the approximation precision. A smaller value results in a closer approximation but requires more layers to represent the shadow function [S2].

**Edge Cases and Pitfalls:**
*   **Thin Opaque Occluders:** Thin structures may appear transparent in shadows because the alpha function approximation diminishes over too long depth intervals [S2].
*   **Extinction Zero:** If extinction is zero, the DSM exhibits translation symmetry $DSM(\mathbf{x} + \hat{\mathbf{n}}R, \hat{\mathbf{n}}) = DSM(\mathbf{x}, \hat{\mathbf{n}})$, allowing reduction to a single 2D map [S4, unofficial].
*   **Light Position:** The light source must be located outside the volume due to unidirectional shadow propagation [S2].

## Subtopics

### Cascaded Deep Opacity Maps
A variant of deep opacity maps that uses a series of cuboids covering different splits of the view frustum, similar to cascaded shadow maps, to handle varying distances and reduce artifacts in large scenes [S5, unofficial]. It is recommended for procedural volumetric clouds [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** The generation of the DSM is interactive, with time proportional to the number of samples traversed per ray and the number of layers required [S2].
*   **Memory Complexity:** The memory footprint is directly proportional to the number of used layers in the DSM stack [S2].
*   **Performance:** Supports directional and point lights. The update of the DSM data structure is interactive when lighting or transfer functions change [S2].
*   **Limitations:**
    *   Supports only a single light source due to unidirectional shadow propagation [S2].
    *   Artifacts with thin structures (transparency effects on opaque occluders) [S2].
    *   Requires re-baking if lighting or simulation changes [S1, unofficial].
*   **When to Use:** When shadowing semi-transparent, complex volumetric structures is required, and hardware resources for opacity shadow maps are limited [S2].
*   **When Not to Use:** When multiple light sources are required, or when thin opaque occluders must be rendered without approximation artifacts [S2].

## Background
Deep Shadow Maps were developed in 2000 by Tom Lokovic and Eric Veach from Pixar [S1, unofficial][S2]. The technique was first applied to volume rendering by Hadwiger et al. [HKSB06] and Ropinski et al. [RKH08] [S2]. It was designed to enable shadowing of complex, potentially semi-transparent structures, addressing the limitations of standard shadow mapping which only supports opaque occluders [S2]. The general mathematical form for light transport in volumes using DSMs accounts for extinction along the path from the surface point to the volume point [S4, unofficial].

## Sources
[S1] Volume Rendering Based On 3D Voxel Grids, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-voxel-grids.html, fetched 2026-10-24 (unofficial)
[S2] Interactive Volume Rendering with Volumetric Illumination, https://doi.org/10.2312/conf/eg2012/stars/053-074, fetched 2026-10-26
[S3] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S4] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
[S5] Procedural Volumetric Clouds · Jan Wedekind, https://www.wedesoft.de/software/2023/05/03/volumetric-clouds/, fetched 2026-10-28 (unofficial)
