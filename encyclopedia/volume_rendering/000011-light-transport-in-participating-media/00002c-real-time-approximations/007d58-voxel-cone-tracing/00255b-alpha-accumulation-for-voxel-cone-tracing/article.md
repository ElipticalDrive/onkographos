# Alpha Accumulation for Voxel Cone Tracing

Also called: Correct alpha blending for voxel cone tracing, Front-to-back blending for cone tracing

## Overview
Alpha accumulation is a front-to-back blending method used during the cone tracing pass of voxel cone tracing to correctly handle transparency and prevent black staircase artifacts at voxel edges [S1, unofficial]. Unlike standard alpha blending, which allows unfilled (black) regions with zero alpha to bleed aggressively into the result, this method accumulates color and alpha multiplicatively [S1, unofficial]. It builds on [Voxel Cone Tracing](4558-voxel-cone-tracing.md) by modifying the light accumulation step to support volumetric or surface transparency [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Cone parameters (origin, direction, half-angle), a 3D voxel texture containing RGBA values, the base voxel size, and a maximum tracing distance [S1, S2, unofficial].
*   **Output:** The final accumulated color (RGB) and accumulated alpha for the shaded fragment [S1, unofficial].

**Data Structures:**
*   **Voxel:** A 4-component floating-point vector storing Red, Green, Blue, and Alpha channels [S1, unofficial].
*   **Accumulators:** A color vector and a scalar alpha, both initialized to zero [S1, unofficial].

**Algorithm:**
The method replaces the standard alpha blending equation with a front-to-back accumulation loop during cone tracing [S1, unofficial].

1.  Initialize accumulators:
    $$ \text{color} = 0 $$
    $$ \alpha = 0 $$
    [S1, unofficial]
2.  Step along the cone in world space using voxel-size increments [S1, unofficial].
3.  Calculate the cone diameter at the current distance from the cone origin:
    $$ d_{\text{cone}} = 2 \cdot \tan(\theta_{\text{half}}) \cdot d_{\text{origin}} $$
    where $\theta_{\text{half}}$ is the cone half-angle and $d_{\text{origin}}$ is the distance from the cone origin to the current sampling position [S1, unofficial].
4.  Determine the mip level for the 3D texture based on the cone diameter and the base voxel size $s_{\text{voxel}}$:
    $$ m = \log_2 \left( \frac{d_{\text{cone}}}{s_{\text{voxel}}} \right) $$
    [S1, unofficial]
5.  Sample the voxel $v$ at the current position and mip level [S1, unofficial].
6.  Calculate the remaining alpha (transmittance of the empty space behind the current voxel):
    $$ a_{\text{rem}} = 1 - \alpha $$
    [S1, unofficial]
7.  Update the accumulated color and alpha using front-to-back blending:
    $$ \text{color} \leftarrow \text{color} + a_{\text{rem}} \cdot v.\text{rgb} $$
    $$ \alpha \leftarrow \alpha + a_{\text{rem}} \cdot v.\text{a} $$
    [S1, unofficial]
8.  **Termination Condition:** Stop tracing if $\alpha$ reaches zero (the source specifies this condition, though standard front-to-back blending typically terminates at full opacity or zero transmittance) [S2, unofficial].

**Pitfalls:**
*   **Black Staircase Artifacts:** Using regular alpha blending causes black regions with zero alpha to bleed aggressively into the result at voxel edges [S1, unofficial].
*   **Thin Geometry:** Thin walls or geometry require higher resolution to avoid bleeding and cause a stepping problem where thin walls emit secondary rays of equal strength on each side [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def accumulate_alpha_cone_trace(cone_origin, cone_direction, cone_half_angle, voxel_texture, voxel_size, max_distance):
    """
    Performs alpha accumulation for voxel cone tracing.
    
    Args:
        cone_origin: list of 3 floats, origin of the cone.
        cone_direction: list of 3 floats, direction of the cone.
        cone_half_angle: float, half-angle of the cone in radians.
        voxel_texture: 3D texture object with sample function.
        voxel_size: float, size of the base voxel.
        max_distance: float, maximum tracing distance. Not given in the sources. [G]
        
    Returns:
        tuple: (color, alpha) as lists of 3 floats and a float.
    """
    color = [0.0, 0.0, 0.0]
    alpha = 0.0
    step_size = voxel_size
    current_pos = list(cone_origin)
    current_dist = 0.0

    while current_dist < max_distance:
        cone_diameter = 2.0 * math.tan(cone_half_angle) * current_dist
        mip = math.log2(cone_diameter / voxel_size)
        voxel = sample_3d_texture(current_pos, mip)

        a_rem = 1.0 - alpha
        color[0] += a_rem * voxel[0]
        color[1] += a_rem * voxel[1]
        color[2] += a_rem * voxel[2]
        alpha += a_rem * voxel[3]

        # Source specifies stopping if alpha is zero; standard practice stops at full opacity [S2, unofficial]
        if alpha >= 1.0:
            break

        current_pos = [current_pos[i] + cone_direction[i] * step_size for i in range(3)]
        current_dist += step_size

    return color, alpha

def sample_3d_texture(pos, mip):
    # Standard 3D trilinear texture sampling with mip level selection [G]
    # Returns [r, g, b, a]
    return [0.0, 0.0, 0.0, 0.0]
```

## Subtopics

### Voxel Cone Tracing with Transparency
This variant extends the basic alpha accumulation to support full transparency and refraction [S2, unofficial]. It requires storing alpha values in the voxels and using a multiplicative `(1-alpha)` accumulation during filtering and light accumulation [S2, unofficial]. The cone tracing steps along the cone, accumulating light while multiplying the result by alpha, and stops if alpha is zero [S2, unofficial]. For refraction, the cone direction is refracted, replacing the Bidirectional Reflectance Distribution Function (BRDF) with a Bidirectional Transmittance Distribution Function (BTDF) [S2, unofficial]. This approach requires higher resolution to handle thin geometry, which otherwise suffers from bleeding and stepping artifacts [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of steps in the cone trace [G].
*   **Memory Complexity:** Depends on the voxel texture size and mip levels [G].
*   **Strengths:** Prevents black artifacts at voxel edges, allowing for correct rendering of semi-transparent surfaces and volumetric effects within the voxel cone tracing framework [S1, unofficial].
*   **Limitations:** Thin geometry requires higher resolution to avoid bleeding and causes a stepping problem where thin walls emit secondary rays of equal strength on each side [S2, unofficial]. Refraction adds complexity by requiring cone direction changes and BTDF evaluation [S2, unofficial].
*   **When to use:** When the scene contains transparent or semi-transparent objects that need to interact with indirect lighting computed via voxel cone tracing [G].
*   **When not to use:** For scenes with very thin geometry where resolution constraints prevent accurate alpha representation, or when performance is critical and transparency is not required [G].

## Background
Alpha accumulation for voxel cone tracing was discussed in the context of real-time global illumination implementations [S1, S2, unofficial]. The method addresses the limitations of standard alpha blending in the specific context of voxel-based light transport, where empty space (zero alpha) can negatively impact the visual result [S1, unofficial].

## Sources
[S1] Voxel-based Global Illumination – Wicked Engine, https://turanszkij.wordpress.com/2017/08/30/voxel-based-global-illumination/, fetched 2026-10-28 (unofficial)
[S2] Realtime GI - Voxel cone tracing, https://www.stackoverflow.com/questions/18164550, fetched 2026-10-28 (unofficial)
