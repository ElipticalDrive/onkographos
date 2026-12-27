# Bounded Lens
Also called: Constrained Lens, Limited Lens
## Overview
The Bounded Lens restricts the volumetric magnification effect to a specific bounded region (such as a rectangle or circle) rather than affecting the entire viewport, thereby reducing computational load and focusing user interaction [S1]. It builds on the [Magnifier](6754-magnifier.md) by applying its ray-direction modification logic only within defined spatial limits, while leaving pixels outside the bounds unchanged [S1].
## How it works
**Inputs and Outputs:**
- Input: Ray origin $O$, ray direction $D$, viewport dimensions, lens center $C$, lens bounds (shape and size), transition width $T$, and focal point $F$ [G].
- Output: Modified ray direction $D'$ for pixels inside the bounds; original $D$ for pixels outside [G].

**Data Structures:**
- Lens Bounds: Defined by a shape (e.g., circle or rectangle) and a radius/diameter [S1]. For a circular lens, the center $C=(c_x, c_y)$ and radius $R$ are stored [G]. For a rectangular lens, the min/max coordinates are stored [G].

**Steps:**
1. For each pixel at screen coordinates $(x, y)$, determine its distance $d$ from the lens center $C$ [G].
2. Check if the pixel lies within the bounded region [S1]:
   - If $d > R$ (for circular) or outside the rectangle, the ray is unchanged: $D' = D$ [S1].
   - If $d \le R$, proceed to magnification [S1].
3. Compute the blend factor $w$ based on the distance $d$ and the transition width $T$ [S1]. The transition region exists between $R-T$ and $R$ [G].
   - If $d \le R-T$, $w = 1$ (full magnification) [G].
   - If $R-T < d \le R$, $w$ interpolates between 1 and 0 [G].
   - If $d > R$, $w = 0$ (no magnification) [G].
4. Apply the magnification transformation using $w$ [S1]. The source coordinate is mapped using simple, linear, or cubic interpolation depending on the chosen border transition type [S1].
5. Construct the new ray direction $D'$ passing through the virtual focal point, weighted by $w$ [G].

**Formulas:**
For a circular lens with radius $R$ and transition width $T$:
$$ w = \begin{cases} 1 & \text{if } d \le R - T \\ \frac{R - d}{T} & \text{if } R - T < d \le R \\ 0 & \text{if } d > R \end{cases} $$ [G]
The modified direction $D'$ is derived from the magnifier's core logic, scaled by $w$ to blend with the original direction $D$:
$$ D' = (1 - w)D + w D_{mag} $$ [G]
where $D_{mag}$ is the direction computed by the standard magnifier algorithm for the pixel's position relative to the focal point [G].

**Parameters:**
- Bounds: Shape and size of the bounded region. Typically matches the lens diameter or a user-defined rectangle [S1].
- Transition Width ($T$): Determines the smoothness of the edge. Not given in the sources. [G]

**Edge Cases and Pitfalls:**
- Precision: Ensure $d$ is computed accurately near the boundary to avoid flickering or gaps [G].
- Degenerate Input: If $T=0$, the transition is abrupt (simple step), which may cause visual artifacts [G]. If $R=0$, no magnification occurs [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bounded_lens_ray(origin, direction, pixel_x, pixel_y, lens_center, lens_radius, transition_width, focal_point):
    # Calculate distance from lens center
    dx = pixel_x - lens_center.x
    dy = pixel_y - lens_center.y
    d = sqrt(dx*dx + dy*dy)
    
    # Check if inside bounds
    if d > lens_radius:
        return direction
    
    # Compute blend factor w
    if transition_width <= 0:
        w = 1.0
    elif d <= lens_radius - transition_width:
        w = 1.0
    else:
        w = (lens_radius - d) / transition_width
        
    # Compute magnified direction (standard magnifier logic)
    # [G] Magnifier passes rays through a virtual focal point
    mag_dir = (focal_point.x - origin.x, focal_point.y - origin.y, focal_point.z - origin.z)
    mag_len = sqrt(mag_dir[0]**2 + mag_dir[1]**2 + mag_dir[2]**2)
    if mag_len > 0:
        D_mag = (mag_dir[0] / mag_len, mag_dir[1] / mag_len, mag_dir[2] / mag_len)
    else:
        D_mag = direction
        
    # Blend original and magnified directions
    new_direction = (
        (1.0 - w) * direction[0] + w * D_mag[0],
        (1.0 - w) * direction[1] + w * D_mag[1],
        (1.0 - w) * direction[2] + w * D_mag[2]
    )
    
    return new_direction
```
## Subtopics

### Border Transitions
Border transitions define how the magnification effect fades out at the edge of the bounded region [S1]. For each pixel at distance $d$ from the lens center, a blend factor $w$ is computed based on the transition width [S1]. Three types are available [S1]:
- **Simple (Step):** Causes hard edges; $w$ is 1 inside and 0 outside with no transition [S1].
- **Linear:** Provides a smooth gradient; $w$ decreases linearly from 1 to 0 across the transition width [S1].
- **Cubic:** Offers the highest visual quality but requires more computation; $w$ uses a cubic polynomial for smoother falloff [S1].

## Operating characteristics
- **Time Complexity:** $O(1)$ per pixel, as it involves basic distance checks and interpolation [G].
- **Memory Complexity:** $O(1)$, storing only lens parameters [G].
- **Performance:** Reduces computational load compared to global magnification by limiting the expensive ray modification to a subset of pixels [S1].
- **Strengths:** Focuses interaction, reduces artifacts from global distortion, and saves computation [G].
- **Limitations:** May cause discontinuities if transition width is too small or interpolation is poor [G].
- **When to Use:** When the user needs to inspect a specific region without distorting the entire view [G].
- **When Not to Use:** When global context preservation is critical and the bounded region might obscure important peripheral details [G].
## Background
The Bounded Lens was introduced in "A magnification lens for interactive volume visualization" (2001) as a variant of the magnification lens to address the computational cost and visual clutter of global magnification [S1]. It allows for interactive exploration of large volumetric datasets by focusing resources on areas of interest [S1].
## Sources
[S1] A magnification lens for interactive volume visualization, https://doi.org/10.1109/pccga.2001.962877, fetched 2026-10-26
