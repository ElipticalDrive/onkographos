# Auto-fit Camera Distance Calculation

Also called: Camera auto-fit calculation

## Overview
This method calculates the camera distance for an orbit camera to fit a target volume within the view frustum, deriving the distance directly from viewport dimensions and the field of view (FOV) [S1, unofficial]. It replaces manual positioning by computing the distance from the FOV and the maximum dimension of the viewport aspect ratio [S1, unofficial].

## How it works
**Inputs:**
- `asp`: A 2D vector or pair $(w, h)$ representing the viewport width and height [S1, unofficial].
- `fov_deg`: The field of view in degrees [S1, unofficial].

**Outputs:**
- `camera_distance`: The scalar distance from the camera eye position to the target center along the view vector [S1, unofficial].

**Data Structures:**
- No complex structures required; inputs and outputs are scalar or vector primitives [G].

**Steps:**
1. Determine the maximum dimension of the aspect ratio: $max\_dim = \max(asp[0], asp[1])$ [S1, unofficial].
2. Compute the half extent: $half\_max\_xy = max\_dim \times 0.5$ [S1, unofficial].
3. Convert the FOV to radians and halve it: $fov\_rad\_half = \text{radians}(fov\_deg \times 0.5)$ [S1, unofficial].
4. Compute the tangent of the half FOV: $t = \tan(fov\_rad\_half)$ [S1, unofficial].
5. Calculate the base distance and apply the safety margin: $camera\_distance = (half\_max\_xy / t) \times 1.25$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_auto_fit_distance(asp, fov_deg):
    """Calculate camera distance based on aspect dimensions and FOV [S1, unofficial]."""
    # Step 1-2: Compute half extent from the maximum aspect dimension
    half_max_xy = max(asp[0], asp[1]) * 0.5

    # Step 3-4: Compute tangent of half FOV in radians
    tan_half_fov = math.tan(math.radians(fov_deg * 0.5))

    # Guard against division by zero for zero FOV [G]
    if tan_half_fov == 0.0:
        return float('inf')

    # Step 5: Apply safety margin of 1.25
    camera_distance = (half_max_xy / tan_half_fov) * 1.25
    return camera_distance
```

**Parameters:**
- `fov_deg`: Field of view in degrees [S1, unofficial]. Typical values: Not given in the sources.
- Safety margin: 1.25 (constant) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero FOV:** Results in division by zero in the tangent calculation; handled by returning infinity [G].
- **Zero Aspect Dimensions:** If width or height is 0, `half_max_xy` becomes 0, yielding a zero distance; this is degenerate and should be guarded against [G].
- **Precision:** Floating-point division and trigonometric evaluation may introduce minor rounding errors near the frustum boundaries [G].

## Subtopics

### [Bounded Perspective Camera Setup](25079-bounded-perspective-camera-setup.md)
This method configures a perspective camera to fully contain a signed distance field (SDF) preview within the view frustum, ensuring the entire bounding sphere is visible from specified orbital viewpoints. It differs from standard camera setups by dynamically calculating the camera distance based on the field's bounding radius and a fixed field of view, while simultaneously tuning ray-marching parameters (epsilon and max distance) to the field's geometric scale and Lipschitz constant to prevent sampling artifacts or silent failures.

## Operating characteristics
- **Time Complexity:** $O(1)$ [G].
- **Memory Complexity:** $O(1)$ [G].
- **Strengths:** Computes distance directly from viewport dimensions and FOV without iterative search or manual tuning [S1, unofficial].
- **Limitations:** Uses a fixed heuristic margin of 1.25; does not account for volume shape beyond the maximum aspect dimension [G].
- **When to use:** Interactive orbit cameras where the viewport dimensions and FOV are known and a quick frustum-fit is required [G].
- **When not to use:** Scenes requiring precise frustum culling of non-axis-aligned volumes or extreme aspect ratios where the heuristic margin may cause clipping [G].

## Background
This method is derived from practical implementations in volume rendering viewers, specifically the ClearVolume-Plus project [S1, unofficial]. It addresses the need for automatic camera positioning in interactive 3D visualization tools where users orbit around a volume of interest [S1, unofficial].

## Sources
[S1] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
