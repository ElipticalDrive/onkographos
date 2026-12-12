# Camera Intrinsics Simplification — FOV from Intrinsics, Field of View Calculation, Simplified Camera Intrinsics, Square Pixel Camera Model, get_fov): Computes the horizontal and vertical field of view (FOV) angles from intrinsic camera matrices.

Also called: Aperture-Zoom Formula, FOV Conversion, Vertical FOV to Horizontal FOV Conversion, Zoom and Aperture Relation

## Overview
Computes the horizontal and vertical field of view (FOV) angles from intrinsic camera parameters, specifically converting between vertical and horizontal FOV based on image dimensions [S2, unofficial]. This method adjusts the angular width of the view without changing the camera's physical position, unlike standard perspective cameras that simulate zoom by moving the camera closer to the focus [G].

## How it works
**Inputs:**
- `vfov_deg`: Vertical field of view in degrees [S2, unofficial].
- `width`: Image width in pixels [S2, unofficial].
- `height`: Image height in pixels [S2, unofficial].

**Outputs:**
- `hfov_deg`: Horizontal field of view in degrees [S2, unofficial].

**Data Structures:**
No complex data structures are required; the operation is a direct scalar computation [G].

**Steps:**
1. Convert the vertical field of view from degrees to radians [S2, unofficial].
2. Compute the tangent of half the vertical field of view [S2, unofficial].
3. Scale this value by the aspect ratio (`width / height`) [S2, unofficial].
4. Compute the arctangent of the scaled value [S2, unofficial].
5. Multiply by 2 to get the horizontal field of view in radians [S2, unofficial].
6. Convert the result back to degrees [S2, unofficial].

**Formulas:**
The primary conversion formula is [S2, unofficial]:
$$ \text{hfov} = 2 \cdot \arctan\left(\frac{\text{width}}{\text{height}} \cdot \tan\left(\frac{\text{vfov}}{2}\right)\right) $$
where `vfov` and `hfov` are in radians before conversion to degrees [S2, unofficial].

An alternative parameterization used in visualization tools relates zoom and aperture [S1]:
$$ \text{zoom} = \frac{\tan(45^\circ / 2)}{\tan(\text{aperture} / 2)} $$
where `aperture` is the angle of view across the scene (default $45^\circ$) and `zoom` is the magnification of the scene [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def get_fov(vfov_deg: float, width: int, height: int) -> float:
    """
    Computes horizontal FOV from vertical FOV and image dimensions.
    
    Args:
        vfov_deg: Vertical field of view in degrees.
        width: Image width in pixels.
        height: Image height in pixels.
        
    Returns:
        Horizontal field of view in degrees.
    """
    vfov_rad = np.deg2rad(vfov_deg)
    hfov_rad = 2 * np.arctan((width / height) * np.tan(vfov_rad / 2))
    hfov_deg = np.rad2deg(hfov_rad)
    return hfov_deg
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** If `height` is 0, the aspect ratio is undefined [G].
- **Precision:** For very small FOVs, floating-point precision in `tan` and `arctan` should be sufficient, but extreme aspect ratios may introduce minor errors [G].
- **Units:** Ensure all trigonometric functions use radians internally if using libraries like NumPy, as shown in the pseudocode [G].

## Subtopics

### [Camera Intrinsics Simplification — FOV from Intrinsics, Field of View Calculation, Simplified Camera Intrinsics, Square Pixel Camera Model, get_fov](20474-camera-intrinsics-simplification-fov-from-intrinsics-field-o.md)
This method provides utilities to manipulate the field of view (FOV) of a camera model, specifically by adjusting the width of the FOV without changing the camera's physical position [G]. It addresses the need for dynamic view control in volume rendering and visualization, particularly for dome-based presentations or virtual reality applications [G]. Unlike standard perspective cameras that might simulate zoom by moving the camera closer to the focus, this approach strictly reduces the angular width of the view, maintaining the camera's location fixed relative to the scene focus [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Strengths:** Not given in the sources [G].
- **Limitations:** Not given in the sources [G].
- **When to Use:** Not given in the sources [G].
- **When Not to Use:** Not given in the sources [G].

## Background
The concept of relating zoom, aperture, and FOV has been used in visualization tools like Smokeview for visualizing fire dynamics simulation data [S1]. The default aperture of $45^\circ$ in Smokeview provides a "normal perspective" view [S1]. The conversion formula is implemented in open-source projects such as MonoGS for camera initialization [S2, unofficial].

## Sources
[S1] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume I : User’s Guide, https://doi.org/10.6028/nist.sp.1017-1, fetched 2026-10-26
[S2] muskie82/MonoGS, https://github.com/muskie82/MonoGS, fetched 2026-10-27 (unofficial)
