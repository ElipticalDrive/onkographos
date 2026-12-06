# Temporal Depth Upsampling

Also called: Depth Upsampling, Jittered Depth Upsampling

## Overview
Temporal Depth Upsampling extends temporal reprojection techniques from color to depth in volumetric rendering, generating a high-resolution depth buffer from lower-resolution samples [S1, unofficial]. It enables depth-aware interactions (e.g., clouds occluding terrain) by blending reprojected previous-frame depth with current jittered samples [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Previous frame's depth buffer (`prevDepth`), current frame's jittered low-resolution depth samples (`jitteredDepth`), and a convergence speed scalar (`convergenceSpeed`) [S1, unofficial].
*   **Outputs:** A fragment output structure containing upsampled color and depth [S1, unofficial].

**Data Structures:**
The fragment output structure must contain both color and depth fields to be written in a single pass:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct ForwardFragmentOutput {
    float4 Color : SV_Target;
    float Depth : SV_Depth;
};
```

**Parameters:**
*   `convergenceSpeed`: A scalar value $c \in [0, 1]$ determining the weight given to the new jittered sample versus the previous frame's reprojection [S1, unofficial].
    *   Typical values vary by position. In volumetric cloud rendering, it is often interpolated based on the view direction: `lerp(convergenceSpeedZenith, convergenceSpeedHorizon, distanceFromZenith01)` [S1, unofficial].
    *   Alternatively, it can be influenced by depth values themselves [S1, unofficial].

**Steps:**
1.  **Compute Convergence Speed:** Calculate the scalar `convergenceSpeed` based on the chosen heuristic (e.g., zenith distance or depth magnitude) [S1, unofficial].
2.  **Linear Interpolation:** Blend the reprojected depth and the new jittered depth using the convergence speed:
    $$ \text{output.Depth} = \text{lerp}(\text{prevDepth}, \text{jitteredDepth}, \text{convergenceSpeed}) $$
3.  **Output:** Write the result to the depth buffer alongside the upsampled color [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def TemporalDepthUpsample(prev_depth: float, jittered_depth: float, convergence_speed: float) -> float:
    """
    Upsamples depth using temporal reprojection.
    
    Args:
        prev_depth (float): Depth value from the previous frame, reprojected to current coordinates.
        jittered_depth (float): Depth value from the current frame's low-resolution jittered sample.
        convergence_speed (float): Blending factor between 0 and 1.
        
    Returns:
        float: The upsampled depth value.
    """
    # Linear interpolation: lerp(a, b, t) = a * (1 - t) + b * t
    output_depth = prev_depth * (1.0 - convergence_speed) + jittered_depth * convergence_speed
    return output_depth
```

**Edge Cases and Pitfalls:**
*   **Skydome Rendering:** If the volume is rendered onto a skydome and does not interact with other objects, the depth buffer is unnecessary, and this upsampling step can be skipped entirely [S1, unofficial].
*   **Object Interaction:** If objects interact with the volume (e.g., occlusion), depth must be upsampled alongside color to ensure correct depth testing [S1, unofficial].
*   **Precision:** Standard floating-point depth precision is assumed. No specific bit-packing details are provided in the sources [S1, unofficial].

## Subtopics

### Temporal Self-Supervision (Full-Dt)
An extension of the full algorithm using a temporal discriminator $D_t$ proposed for fluid super-resolution, intended for settings without physical priors [S2]. It was evaluated in the context of global transport for fluid reconstruction [S2]. However, it does not yield substantial improvements for optimized motion, highlighting the constraining capabilities of global transport methods [S2].

## Operating characteristics
Rendering cost is reduced by processing a quarter-resolution buffer to update 1 out of 16 pixels per 4x4 block [S1, unofficial]. Time complexity, memory complexity, measured performance metrics, hardware scaling data, strengths, limitations, and usage guidelines are not given in the sources.

## Background
The method is described in the context of volumetric cloud rendering optimization, specifically referencing techniques used in *Horizon Zero Dawn* [S1, unofficial]. The approach leverages temporal reprojection to update a fraction of pixels per frame, extending the color upsampling logic to depth [S1, unofficial].

## Sources
[S1] Upsampling to Improve Volumetric Cloud Render Performance · Vertex Fragment, https://www.vertexfragment.com/ramblings/volumetric-cloud-upsampling/, fetched 2026-10-30 (unofficial)
[S2] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
