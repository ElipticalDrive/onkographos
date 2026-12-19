# Simulated Fluorescence Process (SFP) Renderer
Also called: SFP Renderer, SFP volume rendering algorithm

## Overview
The Simulated Fluorescence Process (SFP) Renderer is a volume rendering algorithm that interprets image intensity as a distribution of fluorescent dye, modeling physical light-matter interaction to render scenes as they would appear under real fluorescence microscopy conditions [S1]. Unlike standard isosurface rendering or methods requiring surface detection and segmentation, SFP operates directly on 3D data by simulating two distinct light transport stages: excitation by a distant light source and subsequent emission propagation to the viewer [S1]. This approach allows for the visualization of internal structures with realistic shadowing and absorption effects without preprocessing [S1].

## How it works
The SFP algorithm simulates the physical process of fluorescence in two sequential stages [S1]. It treats the input volume data as a distribution of fluorescent dye where intensity values determine absorption and emission properties [S1].

**Inputs and Outputs**
*   **Input:** A 3D volume dataset (typically multi-channel microscopy data) where intensity represents dye concentration [S1].
*   **Input:** A light source located at infinity (directional) [S1].
*   **Input:** A virtual table plane below the object [S1].
*   **Input:** Penetration Depth parameter (scalar) [S1].
*   **Output:** A 2D image representing the scene as viewed by an observer [S1].

**Data Structures**
The algorithm processes the volume as a grid of voxels [S1]. Each voxel at position $\mathbf{p}$ contains intensity values for one or more channels [S1]. Each channel is interpreted as a distinct dye with specific properties: transparency, color, and brightness [S1].

**Parameters**
*   **Penetration Depth ($d_p$):** A scalar parameter that sets the absorption and emission transparencies for all channels simultaneously [S1].
    *   Low values: Objects appear solid with hard shadows; excitation light is absorbed immediately [S1].
    *   High values: Light penetrates deeper, revealing internal structures with softer shadows [S1].
*   **Cutting Planes:** Up to 6 cutting planes can be added at arbitrary positions and orientations to virtually remove parts of the image for internal visualization [S1].

**Algorithm Steps**
1.  **Excitation Stage (Lighting):** The fluorescent distribution is illuminated by a light source located at infinity [S1]. Areas facing the light source are more excited because the dye absorbs the excitation light [S1]. Each voxel in the light beam is affected by shadowing from its predecessors along the light ray [S1]. The excitation intensity at each voxel is determined by the transmittance of the excitation light through the volume from the light source to that voxel [S1].
2.  **Emission Stage (Rendering):** Light emitted by the object and the table below it propagates towards the viewer [S1]. The emitted light travels along the view ray towards the camera [S1]. As the light passes through the dye, it gets absorbed, so objects can be obscured from view by other objects [S1]. The final pixel color is the accumulated emission from all voxels along the view ray, attenuated by the absorption of the dye [S1].

**Pseudocode**
The following pseudocode outlines the core logic. Standard Beer-Lambert integration is used for optical depth as implied by the shadowing and absorption descriptions [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_sfp(volume, light_dir, view_dir, penetration_depth, table_normal, table_dist):
    """
    Renders a volume using the Simulated Fluorescence Process.
    
    Args:
        volume: 4D list [D, H, W, C] of floats representing voxel intensities per channel.
        light_dir: Tuple (x, y, z) unit vector for the light source at infinity.
        view_dir: Tuple (x, y, z) unit vector for the camera view direction.
        penetration_depth: Scalar controlling absorption/emission transparency.
        table_normal: Tuple (x, y, z) unit normal of the table plane.
        table_dist: Float distance from origin to table plane along normal.
        
    Returns:
        2D list [H, W, 3] representing the RGB image.
    """
    D, H, W, C = len(volume), len(volume[0]), len(volume[0][0]), len(volume[0][0][0])
    
    # [G] Map penetration depth to a uniform absorption coefficient
    sigma = 1.0 / max(penetration_depth, 1e-6)
    
    # [G] Per-channel brightness weights (default to 1.0 if not specified)
    brightness = [1.0] * C
    
    # Stage 1: Excitation
    # Compute excitation intensity at each voxel based on shadowing from light source
    excitation = [[[0.0] * C for _ in range(W)] for _ in range(H)]
    for z in range(D):
        for y in range(H):
            for x in range(W):
                optical_depth = 0.0
                t = 0.0
                step = 1.0
                # March from light source towards voxel
                while t < max(D, H, W) * step:
                    px = x - t * light_dir[0]
                    py = y - t * light_dir[1]
                    pz = z - t * light_dir[2]
                    if not (0 <= pz < D and 0 <= py < H and 0 <= px < W):
                        break
                    voxel = volume[int(pz)][int(py)][int(px)]
                    for c in range(C):
                        optical_depth += sigma * voxel[c] * step
                    t += step
                transmittance = math.exp(-optical_depth)
                for c in range(C):
                    excitation[z][y][x][c] = transmittance * volume[z][y][x][c]
    
    # Stage 2: Emission
    image = [[[0.0, 0.0, 0.0] for _ in range(W)] for _ in range(H)]
    for v in range(H):
        for u in range(W):
            accumulated = [0.0, 0.0, 0.0]
            view_transmittance = 1.0
            t = 0.0
            step = 1.0
            # Camera assumed at origin looking along view_dir [G]
            while t < max(D, H, W) * step:
                px = u + t * view_dir[0]
                py = v + t * view_dir[1]
                pz = 0 + t * view_dir[2]
                if not (0 <= pz < D and 0 <= py < H and 0 <= px < W):
                    break
                
                voxel = volume[int(pz)][int(py)][int(px)]
                exc = excitation[int(pz)][int(py)][int(px)]
                
                # Emitted light from voxel contributes to pixel
                for c in range(C):
                    accumulated[0] += exc[c] * brightness[c] * view_transmittance
                    accumulated[1] += exc[c] * brightness[c] * view_transmittance
                    accumulated[2] += exc[c] * brightness[c] * view_transmittance
                
                # Update view transmittance (absorption of emission light)
                voxel_optical_depth = 0.0
                for c in range(C):
                    voxel_optical_depth += sigma * voxel[c] * step
                view_transmittance *= math.exp(-voxel_optical_depth)
                
                # Table contribution if ray intersects table plane
                if abs(px * table_normal[0] + py * table_normal[1] + pz * table_normal[2] - table_dist) < 0.1:
                    table_emission = 1.0
                    accumulated[0] += table_emission * view_transmittance
                    accumulated[1] += table_emission * view_transmittance
                    accumulated[2] += table_emission * view_transmittance
                    
                t += step
            image[v][u] = accumulated
    return image
```

**Edge Cases and Pitfalls**
*   **No Surface Detection Required:** The algorithm does not require surface detection, sharp gradients, or segmentation, making it suitable for direct visualization of 3D microscopy data [S1].
*   **Multi-Channel Interpretation:** Each channel of a multi-channel image is interpreted as a dye with different properties (transparencies, color, brightness) [S1].
*   **Penetration Depth Sensitivity:** Low penetration depth results in solid objects with hard shadows, potentially hiding internal details [S1]. High penetration depth reveals internal structures but may reduce contrast [S1].

## Subtopics

### SFP Isosurface Integration
An isosurface added to the SFP scene that acts as a completely impenetrable barrier for both excitation and emission light [S1]. The isosurface casts hard shadows on the SFP material beneath it and on the table [S1]. It is partially obscured by SFP material located in front of it [S1]. The isosurface can also cast shadows on itself, allowing for complex lighting interactions even without fluorescent material [S1]. This feature creates a greater sense of space and depth compared to standard surface rendering [S1].

## Operating characteristics
*   **Performance:** The performance of the SFP Renderer greatly benefits from GPU acceleration [S1].
*   **Strengths:**
    *   Does not require surface detection, sharp gradients, or segmentation [S1].
    *   Suitable for direct visualization of 3D microscopy data [S1].
    *   Provides realistic lighting and shadowing effects (excitation and emission) [S1].
    *   Supports multi-channel data interpretation [S1].
    *   Supports cutting planes (up to 6) for internal visualization [S1].
*   **Limitations:**
    *   Relies on the assumption that image intensity maps to fluorescent dye distribution [S1].
    *   Specific performance metrics (FPS, memory usage) are not provided in the sources [S1].
*   **When to use:** Direct visualization of 3D microscopy data where realistic fluorescence appearance is desired without preprocessing [S1].

## Background
The SFP Renderer is part of the Huygens software suite [S1]. It was introduced in Huygens 19.10, which added features like cutting planes [S1]. The algorithm is designed for use with data acquired from microscopes, such as the Leica Digital Light Sheet microscope, and is often used in conjunction with deconvolution algorithms like CMLE [S1]. It is used in biological research, as evidenced by testimonials from institutions like Maastricht University and EMBL Heidelberg [S1].

## Sources
[S1] SFP Volume Renderer, https://svi.nl/Huygens-SFP-Renderer, fetched 2026-10-29
