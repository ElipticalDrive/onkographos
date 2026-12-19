# Hairs

## Overview
Hairs is a visualization technique for representing steady-state flow fields near or around contour surfaces, specifically addressing the failure of fiber bundles (or line bundles) when the flow vector points slightly into the surface [S1][S2, unofficial]. It solves this by growing tiny, segmented hairs from the surface that bend according to the local velocity field [S1][S2, unofficial].

## How it works
**Inputs:**
* A 3D velocity vector field $\mathbf{V}$ [S1][S2, unofficial].
* A contour surface approximated by splats positioned near it [S1][S2, unofficial].
* A scalar field for deriving splat colors via a color table [S1][S2, unofficial].
* User parameters: number of segments $N_{seg}$, velocity scale $Velocity\_Scale$, segment weights $w_i$, interpolation coefficients $t_i$, root color $\mathbf{C}_{root}$, head color $\mathbf{C}_{head}$, jitter scales, and transparency values [S1][S2, unofficial].

**Outputs:**
* A set of rendered hairs, each defined by a sequence of connected line segments with associated endpoint colors and transparency values [S1][S2, unofficial].

**Data Structures:**
* Each hair consists of $N_{seg}$ connected line segments [S1][S2, unofficial].
* Each segment endpoint stores a color $\mathbf{C}$ and a transparency value $\alpha$ [S1][S2, unofficial].

**Steps:**
1. **Splat Initialization:** Scatter splats near the contour surface using Levoy's method [S1][S2, unofficial]. Move each splat towards the contour surface by a multiple of the gradient to anchor them to the surface [S2, unofficial].
2. **Hair Generation:** For each splat, generate a hair by computing $N_{seg}$ connected line segments [S1][S2, unofficial].
   a. **Direction Calculation:** At the current segment endpoint, retrieve the normalized surface normal $\mathbf{Normal}$ and the velocity vector $\mathbf{Velocity}$ [S1][S2, unofficial]. Compute the direction vector $\mathbf{Direction}$ using the formula:
   $$ \mathbf{Direction} = w_i \cdot \left( t_i \cdot \mathbf{Normal} + (1 - t_i) \cdot \mathbf{Velocity} \cdot Velocity\_Scale \right) $$
   where $w_i$ is the segment weighting factor, $t_i$ is the interpolation coefficient, and $Velocity\_Scale$ is the user-specified velocity scale [S1][S2, unofficial]. The normal vector is normalized, and the velocity is scaled by $Velocity\_Scale$ [S1][S2, unofficial].
   b. **Segment Extension:** Add $\mathbf{Direction}$ to the endpoint of the last line segment to define the next segment endpoint [S1][S2, unofficial].
   c. **Color Blending:** At each segment endpoint, compute the color as a weighted function of the root color $\mathbf{C}_{root}$, the splat color $\mathbf{C}_{splat}$ (derived from the scalar field via a color table), and the vector head color $\mathbf{C}_{head}$ [S1][S2, unofficial]. The user specifies the fractions of each color for the endpoint [S1][S2, unofficial].
   d. **HSV Jitter:** Add a random jitter to the blended color in HSV space, controlled by per-component scale factors [S1][S2, unofficial]. Wrap hue from 1 to 0, and clamp saturation and value to [0, 1] [S1][S2, unofficial].
   e. **Transparency Assignment:** Assign the user-specified transparency value to the segment endpoint [S1][S2, unofficial]. No jittering is applied to transparency [S1][S2, unofficial].
3. **Rendering:** Render the hairs as connected line segments using the computed colors and transparency values [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_hair(start_point, velocity_field, normal_field, scalar_field,
                  n_segments=6, velocity_scale=1.0, weights=None,
                  interpolation_coeffs=None, root_color=None, head_color=None,
                  splat_color=None, jitter_scales=None, transparencies=None):
    # Initialize defaults if not provided
    if weights is None:
        weights = [1.0] * n_segments
    if interpolation_coeffs is None:
        interpolation_coeffs = [0.5] * n_segments

    segments = []
    current_point = start_point

    for i in range(n_segments):
        # 1. Direction Calculation
        normal = normal_field(current_point)
        normal = normal / np.linalg.norm(normal)  # Normalize
        velocity = velocity_field(current_point)
        direction = weights[i] * (interpolation_coeffs[i] * normal +
                                  (1 - interpolation_coeffs[i]) * velocity * velocity_scale)

        # 2. Segment Extension
        next_point = current_point + direction
        segments.append((current_point, next_point))
        current_point = next_point

        # 3. Color Blending
        # User specifies fractions for root, splat, and head colors at each segment
        f_root, f_splat, f_head = 0.33, 0.33, 0.34  # [G] Example fractions; source requires user input
        blended_rgb = f_root * root_color + f_splat * splat_color + f_head * head_color
        hsv = rgb_to_hsv(blended_rgb)  # [G] Standard RGB to HSV conversion

        # 4. HSV Jitter
        hsv[0] = (hsv[0] + np.random.uniform(-jitter_scales[0], jitter_scales[0])) % 1.0
        hsv[1] = np.clip(hsv[1] + np.random.uniform(-jitter_scales[1], jitter_scales[1]), 0.0, 1.0)
        hsv[2] = np.clip(hsv[2] + np.random.uniform(-jitter_scales[2], jitter_scales[2]), 0.0, 1.0)
        endpoint_color = hsv_to_rgb(hsv)  # [G] Standard HSV to RGB conversion

        # 5. Transparency Assignment
        transparency = transparencies[i] if transparencies else 1.0  # [G] Default 1.0 if not specified
        segments[-1] = (segments[-1][0], segments[-1][1], endpoint_color, transparency)

    return segments
```

**Parameters:**
* $N_{seg}$: Number of connected line segments per hair. Default is six [S1][S2, unofficial].
* $Velocity\_Scale$: User parameter scaling the velocity vector [S1][S2, unofficial].
* $w_i$: Weighting factor per segment controlling apparent stiffness. Greater weights on initial segments favor the normal direction; lower weights on middle segments; large weights on the last one or two segments favor the velocity direction for longer hairs [S1][S2, unofficial].
* $t_i$: User-specified interpolation coefficients at each line segment point [S1][S2, unofficial].
* $\mathbf{C}_{root}$: User-specified root color [S1][S2, unofficial].
* $\mathbf{C}_{head}$: User-specified vector head color [S1][S2, unofficial].
* Jitter scales: Scale factors for each HSV component [S1][S2, unofficial].
* Transparency: Specified at each segment [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
* **Flow into Surface:** The method is designed for flow that is "slightly into" the surface, where fiber bundles break down [S1][S2, unofficial].
* **Precision:** HSV hue wrapping must be handled correctly to avoid discontinuities in color [S1][S2, unofficial].
* **Degenerate Input:** If the gradient is zero, the normal is undefined [G]. In practice, a fallback normal (e.g., view vector or previous normal) should be used, though not specified in the source [G].

## Operating characteristics
* **Time Complexity:** Not given in the sources [S1][S2, unofficial].
* **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
* **Strengths:** Effective for visualizing flow near surfaces where fiber bundles fail due to inward flow. Provides clear indication of flow direction and magnitude via bending [S1][S2, unofficial].
* **Limitations:** Not given in the sources [S1][S2, unofficial].
* **When to use:** Near-surface flow visualization, especially when flow vectors point into the surface [S1][S2, unofficial].
* **When not to use:** Not given in the sources [S1][S2, unofficial].

## Background
Hairs were introduced by Brian Cabral and Lieth Leedom in their work on visualizing 3D velocity fields near contour surfaces [S1][S2, unofficial]. The technique was developed to address limitations of fiber bundles in specific flow scenarios near surfaces [S1][S2, unofficial].

## Sources
[S1] Visualizing 3D velocity fields near contour surfaces, https://doi.org/10.5555/951087.951133, fetched 2026-10-26
[S2] Visualizing 3D velocity fields near contour surfaces. Revision 1, https://digital.library.unt.edu/ark:/67531/metadc1395286/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
