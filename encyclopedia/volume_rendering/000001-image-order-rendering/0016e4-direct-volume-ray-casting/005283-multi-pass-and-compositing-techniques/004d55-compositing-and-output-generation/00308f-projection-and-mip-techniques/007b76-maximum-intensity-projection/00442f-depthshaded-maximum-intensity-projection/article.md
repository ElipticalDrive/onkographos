# DepthShaded Maximum Intensity Projection

Also called: Depth-Shaded MIP, MIP with depth shading, DeMIP, DSMIP

## Overview
DepthShaded Maximum Intensity Projection (DSMIP) is a volume rendering technique that enhances depth perception in standard Maximum Intensity Projection (MIP) by modulating voxel intensities with their depth information before determining the maximum [S2, unofficial][S3, unofficial]. While standard MIP loses occlusion cues—causing high-intensity structures behind lower-intensity ones to appear in front—DSMIP provides spatial hints by making distant structures appear dimmer or differently colored, thereby revealing the arrangement of structures with minimal information loss [S1, unofficial][S2, unofficial]. It differs from [Local Maximum Intensity Projection (MIP)](6054-local-maximum-intensity-projection.md) by retaining the global maximum along the ray but altering its visual presentation via depth, whereas LMIP selects the first local maximum above a threshold [S2, unofficial][S3, unofficial].

## How it works
The method modifies the standard MIP pipeline by introducing a depth-dependent modulation factor. Two primary implementations are described in the literature: a value-modulation approach (DSMIP/DMIP) and a color-blending approach (DeMIP) [S2, unofficial][S3, unofficial][S4].

### Inputs and Outputs
*   **Input:** A 3D volume dataset $V(x,y,z)$, a viewing ray defined by origin $O$ and direction $D$, and a depth weight parameter $d_w$ [S4].
*   **Output:** A final color $C_{final}$ for each pixel on the image plane [S4].

### Data Structures
*   **Base Plane Image:** A 2D array storing the current maximum modulated intensity for each pixel [S2, unofficial].
*   **Depth Templates:** Precomputed 2D arrays or lookup tables that map voxel coordinates to their normalized depth values relative to the camera [S2, unofficial]. Three templates are typically generated to calculate the depth of each voxel's projection from its coordinates [S2, unofficial].
*   **Material/Intensity Buffer:** In some implementations, the material type or intensity value at the global maximum is stored to identify "similar" structures for depth calculation [S4].

### Algorithm Steps (Value Modulation Approach)
This approach, described in [S2, unofficial] and [S3, unofficial], modifies the data values themselves before the MIP comparison.

1.  **Initialize:** For each pixel $(u,v)$ in the output image, initialize $MaxVal_{uv} = -\infty$ [S2, unofficial].
2.  **Ray Casting:** For each pixel, cast a ray through the volume [S2, unofficial].
3.  **Sampling:** For each sample point $P_i$ along the ray at depth $d_i$ (normalized to $[0,1]$):
    a. Retrieve the voxel intensity $I_i = V(P_i)$ [S2, unofficial].
    b. Calculate the modulated intensity $I'_{i}$ by combining the original intensity and the depth. The sources describe this as "modulating the intensity of each sampled value within a volume by its depth" [S3, unofficial]. While [S2, unofficial] states the intensity is modulated by depth, it does not provide a specific formula for $I'_i$, only that it is written if $I'_i > MaxVal_{uv}$ [S2, unofficial]. [G] A common implementation of "modulation by depth" in this context is a linear attenuation: $I'_i = I_i \times (1 - d_i)$.
    c. If $I'_i > MaxVal_{uv}$, update $MaxVal_{uv} = I'_i$ and store the corresponding color/normal/depth for shading [S2, unofficial][S3, unofficial].
4.  **Final Mapping:** Map the final $MaxVal_{uv}$ to a color using the standard transfer function [S2, unofficial].

### Algorithm Steps (Color Blending Approach - DeMIP)
[S4] presents a method called DeMIP that calculates a final color by blending the standard MIP color with a depth-derived color.

1.  **First Pass (MIP):** Perform standard MIP ray casting to find the global maximum intensity $I_{max}$ and its associated color $C_{MIP}$ and depth $d_{max}$ [S4].
2.  **Second Pass (Depth Sampling):** Trace rays again (or use stored data) to find the depth of structures with similar material to the one with maximum intensity [S4].
3.  **Color Calculation:** Compute the final color using the formula:
    $$ C_{final} = C_{MIP} \cdot (1 - d_w) + 2 \cdot d_w \cdot (1 - depth) $$
    Where:
    *   $C_{MIP}$ is the color from the standard MIP [S4].
    *   $d_w$ is the depth weight parameter [S4].
    *   $depth$ is the normalized depth value of the fragment ($0$ for near, $1$ for far) [S4].
    *   The term $(1 - depth)$ maps depth to intensity (brighter for near, darker for far) [S4].
    *   The factor $2$ scales the depth contribution [S4].

### Parameters
*   **$d_w$ (Depth Weight):** Controls the influence of the depth cue.
    *   Typical values: $0.15$ or $0.3$ [S4].
    *   If $d_w = 0$, the result is the standard MIP color [S4].
*   **Depth Normalization:** Depth values are normalized to $[0, 1]$ [S4].

### Edge Cases and Pitfalls
*   **Obscuring Features:** Because values located far away have less chance of being projected (if using value modulation that penalizes depth), volumetric features with high intensity but large depth may be obscured [S3, unofficial].
*   **Tightly Grouped Structures:** Performance and visual quality can degrade for tightly grouped structures, as the depth shading may not resolve ambiguities effectively [S2, unofficial].
*   **Boundary Artifacts:** Some implementations produce artifacts near the bounding box boundaries, noticeable when rotating the object [S4].
*   **Preprocessed Data:** Applying this method to preprocessed volume data may produce results slightly differing from projecting non-preprocessed data, as the depicted maximum values do not directly correspond to raw data values [S2, unofficial].

### Pseudocode (Value Modulation Approach)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depth_shaded_mip_value_modulation(volume, width, height, camera_origin, camera_far_plane, transfer_function):
    # Initialize base plane with minimum value
    base_plane = [[float('-inf')] * width for _ in range(height)]
    
    for v in range(height):
        for u in range(width):
            ray_origin = camera_origin
            ray_dir = normalize((u, v, 0.0) - camera_origin) # [G] Standard ray generation
            max_modulated_val = float('-inf')
            best_color = (0.0, 0.0, 0.0)
            
            step_size = 1.0 / volume.resolution
            for t in range(int(volume.depth / step_size)):
                p = ray_origin + ray_dir * (t * step_size)
                intensity = volume.sample(p)
                depth = max(0.0, min(1.0, (p.z - camera_origin.z) / (camera_far_plane - camera_origin.z)))
                
                # Modulate intensity by depth
                # [G] Using a simple linear decay factor as standard interpretation of "modulated by depth"
                modulated_val = intensity * (1.0 - depth)
                
                # Update maximum if this modulated value is higher
                if modulated_val > max_modulated_val:
                    max_modulated_val = modulated_val
                    best_color = transfer_function(intensity)
                    
            base_plane[v][u] = max_modulated_val

    # Final color mapping
    final_image = []
    for v in range(height):
        row = []
        for u in range(width):
            color = transfer_function(base_plane[v][u])
            row.append(color)
        final_image.append(row)
    return final_image
```

### Pseudocode (Color Blending Approach - DeMIP)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depth_enhanced_mip_color_blending(volume, width, height, camera_origin, camera_far_plane, transfer_function, dw=0.3):
    # First pass: Standard MIP
    mip_image = [[(0.0, 0.0, 0.0)] * width for _ in range(height)]
    depth_image = [[0.0] * width for _ in range(height)]
    
    for v in range(height):
        for u in range(width):
            ray_origin = camera_origin
            ray_dir = normalize((u, v, 0.0) - camera_origin) # [G] Standard ray generation
            max_intensity = float('-inf')
            max_depth = 0.0
            
            step_size = 1.0 / volume.resolution
            for t in range(int(volume.depth / step_size)):
                p = ray_origin + ray_dir * (t * step_size)
                intensity = volume.sample(p)
                depth = max(0.0, min(1.0, (p.z - camera_origin.z) / (camera_far_plane - camera_origin.z)))
                
                if intensity > max_intensity:
                    max_intensity = intensity
                    max_depth = depth
                    
            mip_image[v][u] = transfer_function(max_intensity)
            depth_image[v][u] = max_depth

    # Second pass: Apply depth shading
    final_image = []
    for v in range(height):
        row = []
        for u in range(width):
            c_mip = mip_image[v][u]
            depth = depth_image[v][u]
            
            # Formula from [S4]
            # color = MIPcolor * (1 - dw) + 2 * dw * (1 - depth)
            # [G] Assuming the second term is a grayscale intensity added to the color channels
            depth_cue = 2.0 * dw * (1.0 - depth)
            final_color = (c_mip[0] * (1.0 - dw) + depth_cue,
                           c_mip[1] * (1.0 - dw) + depth_cue,
                           c_mip[2] * (1.0 - dw) + depth_cue)
            row.append(final_color)
        final_image.append(row)
    return final_image
```

## Subtopics

### Depth Perception in MIP via Polygonal Surfaces
A method to improve depth perception in MIP by extracting isosurfaces and modifying vertex coordinates before projection [S1, unofficial]. The z-coordinate of each vertex is replaced with its associated isovalue, modifying the depth buffer so that geometry with higher densities appears closer to the viewpoint. The modified z-buffer is then used to enhance the MIP visualization [S1, unofficial]. This approach requires polygon extraction, unlike DSMIP which operates directly on volume samples [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** DSMIP is slower than standard MIP because it requires an extra ray casting step or additional per-sample depth calculations [S4]. However, it is generally faster than Direct Volume Rendering (DVR) because the per-sample computation (simple modulation or color blending) is simpler than full volumetric integration and shading [S4].
*   **Memory Complexity:** Requires storage for the base plane image and potentially depth templates or material buffers [S2, unofficial][S4]. [S4] mentions a three-pass version initially considered, but notes that implementing a single-pass or two-pass version is more efficient.
*   **Measured Performance:** On an Intel Core 2 Duo E8400 and NVIDIA GeForce GTX 280, DeMIP achieved 53.8 fps for a 512x512x40 Jaw model, compared to 64.7 fps for standard MIP [S4]. For a 512x512x120 Aneurysm model, DeMIP achieved 54.5 fps vs 76.2 fps for MIP [S4].
*   **Strengths:** Enhances depth perception and reveals spatial arrangement with minimum information loss compared to other depth-cueing methods [S1, unofficial]. Provides hints on spatial relations of objects [S2, unofficial].
*   **Limitations:** Poor performance for tightly grouped structures [S2, unofficial]. Values located far away have less chance of being projected, potentially obscuring volumetric features even if they have high intensity values [S3, unofficial]. Artifacts may appear near bounding box boundaries [S4].
*   **When to Use:** When depth perception is critical and the scene contains structures with similar intensities at different depths, and interactive frame rates are required (faster than DVR) [S4].
*   **When Not to Use:** When the scene contains tightly grouped structures where depth shading fails to resolve ambiguity, or when exact intensity values must be preserved without depth-based attenuation [S2, unofficial][S3, unofficial].

## Background
Depth perception in volume visualization is a long-standing challenge [S1, unofficial]. Standard MIP, while fast and effective for highlighting high-intensity structures like blood vessels, lacks depth cues [S2, unofficial][S3, unofficial]. Early attempts to address this included the work of Heidrich et al., who proposed using polygonal surfaces to modify the depth buffer [S1, unofficial]. Sato et al. introduced Local Maximum Intensity Projection (LMIP) to overcome MIP's limitations by selecting local maxima [S1, unofficial]. Ropinski et al. also contributed to enhancing depth perception in angiography [S1, unofficial].

The specific technique of Depth-Shaded MIP (DSMIP) or Depth-Enhanced MIP (DeMIP) was developed to provide depth cues with minimal information loss [S1, unofficial]. [S4] presents DeMIP, which blends MIP color with depth-derived color. [S2, unofficial] and [S3, unofficial] describe DSMIP, which modulates intensity by depth. These methods aim to balance the speed of MIP with the spatial clarity of shaded volume rendering [S1, unofficial].

## Sources
[S1] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S2] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S3] Context-Preserving Volume Image Exploration Using A 3D Painting Metaphor, https://doi.org/10.32920/ryerson.14646888, fetched 2026-10-26 (unofficial)
[S4] Depth-Enhanced Maximum Intensity Projection, https://doi.org/10.2312/vg/vg10/093-100, fetched 2026-10-29
