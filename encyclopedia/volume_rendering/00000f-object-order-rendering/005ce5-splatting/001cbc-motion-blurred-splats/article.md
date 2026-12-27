# Motion-Blurred Splats

Also called: Motion Blur in Volume Rendering, Temporal Antialiasing Technique for Splatting

## Overview
Motion-Blurred Splats is a technique for approximating temporal integration in splatting by stretching the spatial footprint of each primitive along its projected motion vector, thereby smoothing flickering and scintillation artifacts caused by rapid movement or spinning [S1, unofficial]. It differs from standard splatting by integrating energy over the time domain rather than sampling at a single instant [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel dataset with an associated linear motion vector for each voxel, a static radial splat radius $s$, and a static footprint area $A_1$ [S1, unofficial].
*   **Output:** A rendered image where moving objects exhibit motion blur, with energy conserved relative to stationary splats [S1, unofficial].

**Data Structures:**
*   **Voxel Data:** Each voxel is associated with a 3D linear motion vector [S1, unofficial].
*   **Splat Footprint:** Defined by a radial profile $s$ and a geometric shape (circle for static, composite for motion) [S1, unofficial].

**Steps:**
1.  **Transform Motion Vector:** For each voxel, associate its linear motion vector $\mathbf{v}$ [S1, unofficial]. Transform $\mathbf{v}$ to eye space and project it onto the viewing plane to determine the projected direction and length $l$ [S1, unofficial].
2.  **Determine Footprint Geometry:** If the projected length $l$ is zero, draw a standard circular splat with radius $s$ and static opacity [S1, unofficial]. If $l > 0$, construct a motion-blurred footprint by conceptually cutting the original circular footprint in half and stretching it between the start position $t_{i-1}$ and end position $t_i$ of the motion interval [S1, unofficial]. This results in a composite shape consisting of two half-circles (A and B) of radius $s$ at the endpoints, connected by a rectangle (C) with length $l$ and width $2s$ [S1, unofficial].
3.  **Rotate Footprint:** For arbitrary projected velocity vector directions, rotate the motion-blurred splat footprint in the proper direction using a rotation scheme similar to Crawfis and Max [S1, unofficial].
4.  **Adjust Opacity for Energy Conservation:** To maintain constant energy contribution, the integrated intensity of the motion-blurred splat must equal that of a single stationary splat [S1, unofficial]. Calculate the area of the motion-blurred footprint $A_2$ and scale the splat opacity $\alpha$ accordingly [S1, unofficial].
5.  **Rasterize:** Draw the motion-blurred splat using the rotated composite footprint and the scaled opacity [S1, unofficial].

**Formulas:**
*   **Motion-Blurred Footprint Area:**
    $$A_2 = A_1 + 2ls$$
    Where:
    *   $A_1$ is the area of the static circular footprint ($\pi s^2$) [S1, unofficial].
    *   $l$ is the distance between $t_{i-1}$ and $t_i$ (projected motion length) [S1, unofficial].
    *   $s$ is the radial splat radius [S1, unofficial].
*   **Opacity Scaling:**
    $$\alpha_{new} = \alpha_{static} \times \frac{A_1}{A_2}$$
    Where:
    *   $\alpha_{static}$ is the original opacity of the voxel [S1, unofficial].
    *   $\alpha_{new}$ is the adjusted opacity for the motion-blurred splat [S1, unofficial].

**Parameters:**
*   **Splat Radius ($s$):** Not given in the sources.
*   **Motion Vector:** Provided per voxel [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Visibility/Popping:** The algorithm does not address the visibility problem (changing hidden surfaces) or popping artifacts caused by voxel sorting changes; it only addresses integrated energy across the time domain [S1, unofficial].
*   **High Velocity:** At very high velocities, the motion blur dominates the visual result, potentially masking the benefits of spatial anti-aliasing [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_motion_blurred_splat(voxel, camera, time_step):
    """
    Computes the rasterization primitive for a single motion-blurred splat.
    
    Args:
        voxel: Object containing screen_position, opacity (alpha), color, motion_vector (3D), and splat_radius.
        camera: Object containing pos (3D camera position).
        time_step: Tuple (t_prev, t_curr) representing the time interval.
        
    Returns:
        A dictionary describing the rasterization primitive.
    """
    # 1. Transform motion vector to eye space (subtract camera position)
    eye_vec = (voxel.motion_vector[0] - camera.pos[0], 
               voxel.motion_vector[1] - camera.pos[1], 
               voxel.motion_vector[2] - camera.pos[2])
    
    # 2. Project motion vector to viewing plane to get 2D direction and length l
    # Assuming orthographic projection for simplicity
    projected_vec = (eye_vec[0], eye_vec[1])
    l = math.hypot(projected_vec[0], projected_vec[1])
    direction = (projected_vec[0] / l, projected_vec[1] / l) if l > 0 else (0.0, 0.0)
    
    s = voxel.splat_radius
    A1 = math.pi * (s ** 2)
    alpha_static = voxel.opacity
    
    if l == 0:
        # Standard static splat
        return {"type": "circle", "center": voxel.screen_position, "radius": s, "opacity": alpha_static, "color": voxel.color}
    
    # 3. Calculate motion-blurred footprint area
    A2 = A1 + 2 * l * s
    
    # 4. Adjust opacity for energy conservation
    alpha_new = alpha_static * (A1 / A2)
    
    # 5. Construct footprint geometry: two half-circles connected by a rectangle
    # The footprint extends l/2 in both directions along the projected motion vector from the voxel's screen position
    start_point = (voxel.screen_position[0] - direction[0] * (l / 2), voxel.screen_position[1] - direction[1] * (l / 2))
    end_point = (voxel.screen_position[0] + direction[0] * (l / 2), voxel.screen_position[1] + direction[1] * (l / 2))
    
    # 6. Rasterize the composite footprint (capsule shape) with adjusted opacity
    # Rotation to align with arbitrary projected velocity directions is handled by the start/end point calculation
    return {"type": "capsule", "start": start_point, "end": end_point, "radius": s, "opacity": alpha_new, "color": voxel.color}
```

## Subtopics

### [Motion Blur via Splat Smearing](1593-motion-blur-via-splat-smearing.md)
Approximates motion blur by distributing sample values evenly across voxels touched by the motion vector in a voxel buffer. Choose this when working with voxel-based rendering pipelines that support buffer accumulation; it is less accurate for lighting but efficient.

### [Motion Blur via Vertex Displacement](11526-motion-blur-via-vertex-displacement.md)
Generates motion blur by shifting vertices along velocity vectors on the mesh geometry level. Choose this for procedurally generated fluid meshes with changing topology; it differs from footprint stretching by operating on geometry rather than rasterization [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Applied to a 512 x 512 x 76 nerve cell dataset from confocal microscopy [S1, unofficial]. Motion blur dominated the visual result, making the difference between antialiased and motion-blurred splats less visible for objects with high movement [S1, unofficial].
*   **Strengths:** Smooths temporal artifacts (flickering, scintillation, strobing) caused by rapid movement or spinning [S1, unofficial]. Simple to implement as a modification to existing splatting pipelines [G].
*   **Limitations:** Does not address visibility changes or popping artifacts from sorting [S1, unofficial]. Approximates motion as linear, which may be inaccurate for complex non-linear motion [G].
*   **When to Use:** When temporal aliasing is the primary artifact and motion is relatively linear and smooth [G].
*   **When Not to Use:** When visibility changes (occlusion) are frequent or when high-fidelity lighting integration over time is required [G].

## Background
Originating from work by Mueller et al. (1998), this technique extends splatting to handle motion blur by approximating the motion of a volume defined on a raster grid as a linear motion of the reconstruction basis functions at each voxel [S1, unofficial]. It was developed to address the lack of motion blurring techniques in volume rendering at the time, presenting a fruitful area for future research [S1, unofficial].

## Sources
[S1] DTIC ADA606764: Splatting Errors and Antialiasing, https://archive.org/details/DTIC_ADA606764, fetched 2026-10-26 (unofficial)
