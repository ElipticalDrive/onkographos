# Soft BiF Volumetric Shadows

Also called: Soft Bilateral Filtering Volumetric Shadows, SoftBiF-VS

## Overview
Soft BiF Volumetric Shadows (SoftBiF-VS) is a real-time technique for generating high-quality volumetric shadows by combining downsampled ray marching with bilateral interpolation along view rays [S1]. Unlike brute-force methods that compute light scattering for all sample points along a ray regardless of occlusion, SoftBiF-VS excludes points blocked by obstacles using cube shadow maps, thereby reducing computational cost while preserving the crispness of shadow boundaries [S1]. It addresses the trade-off between the smooth transition effects of soft shadows and the performance requirements of interactive applications [S1].

## How it works
**Inputs:** Camera view rays, point light source, scene geometry/volume data, cube shadow map [S1].
**Outputs:** Accumulated scattering values in an HDR buffer, which are tone-mapped for display [S1].

**Data Structures:**
*   **Cube Shadow Map:** Stores depth information from the light's perspective to determine occlusion [S1].
*   **HDR Buffer:** Stores accumulated light scattering values for tone mapping [S1].

**Steps:**
1.  **Cube Shadow Map Generation:** Apply a cube shadow map to determine a set of points blocked from the light source [S1].
2.  **Downsampled Ray Marching:** Cast view rays from the camera and select a reduced set of sample points along each ray instead of marching through every voxel [S1].
3.  **Occlusion Culling:** Exclude sample points blocked by obstacles from scattering calculations [S1].
4.  **Light Scattering Computation:** Compute light scattering for visible sample points and accumulate the results into the HDR buffer [S1].
5.  **Bilateral Interpolation:** Apply bilateral filtering along the view rays to smooth the transition of volumetric shadows while preserving edges (discontinuities in depth or density) [S1].
6.  **Tone Mapping:** Generate tone mapping from the HDR buffer [S1].

**Formulas:**
Not given in the sources.

**Parameters:**
*   **Number of Samples:** Reduced via downsampling compared to conventional ray marching; exact number not specified [S1].
*   **Bilateral Filter Weights:** Not specified in sources [S1].
*   **HDR Buffer:** Used to generate tone mapping [S1].

**Edge Cases and Pitfalls:**
*   **Boundary Preservation:** The bilateral filter preserves edges by weighting samples based on spatial proximity and intensity/depth difference, which maintains crisp shadow boundaries [S1].
*   **Real-time Constraints:** The method is designed for interactive applications, requiring efficient downsampling and filtering to maintain performance [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def soft_bif_volumetric_shadows(camera, light, scene):
    # 1. Cube Shadow Map Generation
    # Apply cube shadow map to determine points blocked from the light source [S1]
    cube_shadow_map = scene.render_from_light(light)

    # 2. Initialize HDR Buffer
    hdr_buffer = {}

    for pixel in camera.screen_pixels:
        ray = camera.cast_ray(pixel)

        # 3. Downsampled Ray Marching
        # Select a reduced set of sample points along the ray instead of exhaustive marching [S1]
        sample_points = downsample_ray(ray, num_samples=10)

        accumulated_scatter = 0.0

        for point in sample_points:
            # 4. Occlusion Check
            # Determine if point is visible from light using cube shadow map [S1]
            is_visible = not is_point_blocked(point, light, cube_shadow_map)

            if is_visible:
                # 5. Light Scattering Computation
                # Compute scattering contribution for visible points [S1]
                scatter = compute_scattering(point, light, scene)
                accumulated_scatter += scatter

            # 6. Bilateral Interpolation
            # Apply bilateral filter along view ray to smooth shadows while preserving edges [S1]
            # Weights depend on spatial distance and intensity/depth difference [S1]
            # Bilateral filtering implementation details not provided in sources [S1]
            final_scatter = accumulated_scatter

            hdr_buffer[pixel] = final_scatter

    # 7. Tone Mapping
    # Generate tone mapping from the HDR buffer [S1]
    final_image = tone_map(hdr_buffer)
    return final_image

def downsample_ray(ray, num_samples):
    return [ray.origin + ray.direction * (i * ray.length / num_samples) for i in range(1, num_samples + 1)]

def is_point_blocked(point, light, cube_shadow_map):
    return point.distance(light) > cube_shadow_map.get_depth(point, light)

def compute_scattering(point, light, scene):
    return scene.extinction_at(point) * light.intensity

def tone_map(hdr_buffer):
    return {k: min(v, 1.0) for k, v in hdr_buffer.items()}
```

## Subtopics

### [Image-Based Volumetric Shadows](22513-image-based-volumetric-shadows.md)
Image-Based Volumetric Shadows is a screen-space technique that computes volumetric shadows using image-based primitives and epipolar geometry.

## Operating characteristics
*   **Time Complexity:** Reduced compared to brute-force ray marching due to downsampling and occlusion culling [S1]. Exact complexity not given, but designed for real-time performance [S1].
*   **Memory Complexity:** Requires storage for the cube shadow map and HDR buffer [S1].
*   **Performance:** Claims high performance suitable for real-time and interactive applications [S1].
*   **Strengths:** Provides smooth transition effects while preserving boundary crispness; reduces computational cost by downsampling and reducing sample points, while excluding occluded samples [S1].
*   **Limitations:** Relies on cube shadow maps; specific scattering model is simplified [S1].
*   **When to Use:** Real-time applications requiring soft volumetric shadows with good performance [S1].
*   **When Not to Use:** Not given in the sources. [S1]

## Background
The Soft BiF Volumetric Shadows method was proposed by Ali et al. in 2017 [S1]. It is inspired by the appearance of penumbra space at the boundaries of volumetric shadows when a blocker is in front of a point light source [S1]. The technique builds upon the idea that light sources generate specific volumes and that the volume between occluders and shadow casters is critical for realistic shadows [S1]. It addresses deficiencies in traditional shadow maps by using bilateral filtering to improve shadow quality [S1].

## Sources
[S1] Soft bilateral filtering volumetric shadows using cube shadow maps, https://doi.org/10.1371/journal.pone.0178415, fetched 2026-10-26
