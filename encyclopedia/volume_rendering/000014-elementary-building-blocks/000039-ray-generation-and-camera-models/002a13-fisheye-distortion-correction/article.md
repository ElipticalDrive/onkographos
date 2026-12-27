# Fisheye Distortion Correction

Also called: FOV Distortion Correction, Fish-Eye Correction, Fisheye Lens Undistortion, OpenCV Fisheye Lens Undistortion, cv2 fisheye undistort, fisheye fix, perpendicular distance correction

## Overview
Fisheye Distortion Correction rectifies the visual bowing or curving of flat surfaces (such as walls) that occurs when rendering scenes with wide fields of view using standard perspective projection [S1, unofficial]. It solves the problem where rays fired at oblique angles have longer Euclidean lengths than the central ray, causing flat geometry to appear sagging or curved [S1, unofficial]. It sets itself apart from standard pinhole models by explicitly compensating for the geometric projection of perpendicular distances onto a planar screen, either by adjusting ray lengths in real-time rendering or by pre-processing image data using camera intrinsics [S1, unofficial][S3, unofficial].

## How it works
The method operates in two distinct contexts: real-time ray-based rendering (adjusting ray distances) and image-based preprocessing (undistorting pixel coordinates) [S1, unofficial][S3, unofficial].

### Inputs and Outputs
**Ray-based context:**
- **Inputs:**
  - $D_0$: The perpendicular distance from the camera origin to the target flat surface along the central view axis [S1, unofficial].
  - $\delta$: The angle of the current ray relative to the central view axis [S1, unofficial].
- **Outputs:**
  - $d_{corrected}$: The corrected ray length that, when intersected with the scene, yields the correct perpendicular position on the flat surface [S1, unofficial].

**Image-based context:**
- **Inputs:**
  - Input image of size $(w, h)$ [S3, unofficial].
  - Camera intrinsics matrix $K$: $3 \times 3$ matrix [S3, unofficial].
  - Radial distortion coefficients $D$: Array of size 4 [S3, unofficial].
  - New intrinsic matrix $K_{new}$ [S3, unofficial].
- **Outputs:**
  - Undistorted image and remapping maps [S3, unofficial].

### Data Structures
**Ray-based:**
- Scalar values for $D_0$ and $\delta$. No complex structures required.

**Image-based:**
- **Intrinsic Matrix $K$**: $3 \times 3$ matrix [S3, unofficial].
  - $K_{0,0}$: Focal length in x ($f_x$) [S3, unofficial].
  - $K_{1,1}$: Focal length in y ($f_y$) [S3, unofficial].
  - $K_{0,2}$: Principal point x ($c_x$) [S3, unofficial].
  - $K_{1,2}$: Principal point y ($c_y$) [S3, unofficial].
  - $K_{2,2}$: Set to 1.0 [S3, unofficial].
- **Distortion Coefficients $D$**: Array of size 4 [S3, unofficial].
  - $D[0], D[1]$: Radial distortion coefficients $k_1, k_2$ [S3, unofficial].
  - $D[2], D[3]$: Tangential distortion coefficients (typically zeroed for pure fisheye radial models in this context) [S3, unofficial].
- **Remapping Maps**: Two floating-point images (`map1`, `map2`) of size $(w, h)$, type `CV_32FC1` [S3, unofficial].

### Steps

#### Method 1: Ray Distance Correction (Real-time Rendering)
This method corrects the "fisheye bow" by projecting the naive Euclidean ray length back onto the perpendicular axis [S1, unofficial].

1. **Calculate Naive Distance**: Compute the raw Euclidean distance $d_{naive}$ for a ray fired at angle $\delta$ from the center to a surface at perpendicular distance $D_0$ [S1, unofficial].
   $$ d_{naive}(\delta) = \frac{D_0}{\cos(\delta)} $$
   [S1, unofficial]
2. **Apply Correction**: Multiply the naive distance by $\cos(\delta)$ to obtain the corrected distance [S1, unofficial].
   $$ d_{corrected}(\delta) = d_{naive}(\delta) \cdot \cos(\delta) = D_0 $$
   [S1, unofficial]
   *Note: In some implementations, this is generalized as $d_{corrected} = d_{raw} \times \cos(\theta_{ray} - \theta_{player})$ [S2, unofficial].*
3. **Intersect**: Use $d_{corrected}$ as the ray length for intersection tests or depth calculations [S1, unofficial]. This ensures that a flat wall renders as a flat line, regardless of the FOV [S1, unofficial].

#### Method 2: Image Undistortion (Preprocessing)
This method uses OpenCV to generate remapping tables for fisheye lenses [S3, unofficial].

1. **Load Metadata**: Extract `focal_length`, `principal_point`, and `radial_distortion` from camera configuration (e.g., `models.json`) [S3, unofficial].
2. **Construct New Intrinsics**: Calculate a focal scale factor (e.g., from `SCALEDICT`) and construct the new intrinsic matrix $K_{new}$:
   $$ K_{new}[0,0] = \text{focalscale} \times K[0,0] $$
   $$ K_{new}[1,1] = \text{focalscale} \times K[1,1] $$
   $$ K_{new}[0,2] = \text{principal\_point}[0] $$
   $$ K_{new}[1,2] = \text{principal\_point}[1] $$
   $$ K_{new}[2,2] = 1.0 $$
   [S3, unofficial]
3. **Prepare Distortion Coefficients**: Create a 4-element array `dis_cef` [S3, unofficial]. Set the first two elements to the radial distortion coefficients $[k_1, k_2]$ and zero the remaining two [S3, unofficial].
4. **Initialize Undistortion Maps**: Call `cv2.fisheye.initUndistortRectifyMap` with:
   - Original intrinsics $K$
   - Distortion coefficients `dis_cef`
   - Rotation matrix $R = \text{Identity}$
   - New projection matrix $P = K_{new}$
   - Image size $(w, h)$
   - Output type `cv2.CV_32FC1`
   [S3, unofficial]
5. **Remap**: Apply `cv2.remap` using the generated maps, cubic interpolation, and constant border mode [S3, unofficial]. Clip output values to $[0, 255.0]$ [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def correct_ray_distance(D0: float, delta: float) -> float:
    """
    Corrects the naive Euclidean ray distance for a flat wall at perpendicular distance D0.
    
    Args:
        D0: Perpendicular distance to the wall along the center axis.
        delta: Angle of the ray from the center axis in radians.
        
    Returns:
        The corrected ray length, which equals D0.
    """
    # Step 1: Calculate naive Euclidean distance
    # naive = D0 / cos(delta)
    # Step 2: Multiply by cos(delta) to project onto forward axis
    # corrected = naive * cos(delta) = D0
    # The sources simplify this directly to D0 [S1, unofficial].
    return D0

def undistort_fisheye_image(image: np.ndarray, intrinsics: np.ndarray, 
                            radial_distortion: list, focalscale: float, 
                            principal_point: list, width: int, height: int) -> np.ndarray:
    """
    Undistorts a fisheye image using OpenCV-like logic.
    
    Args:
        image: Input image array.
        intrinsics: 3x3 original intrinsic matrix K.
        radial_distortion: List of [k1, k2] radial coefficients.
        focalscale: Scaling factor for the new focal length.
        principal_point: List [cx, cy] for the new principal point.
        width: Image width.
        height: Image height.
        
    Returns:
        Undistorted image.
    """
    # Step 1: Construct new intrinsic matrix K_new
    K_new = np.eye(3)
    K_new[0, 0] = focalscale * intrinsics[0, 0]
    K_new[1, 1] = focalscale * intrinsics[1, 1]
    K_new[0, 2] = principal_point[0]
    K_new[1, 2] = principal_point[1]
    K_new[2, 2] = 1.0
    
    # Step 2: Prepare distortion coefficients (size 4)
    dis_cef = np.zeros(4)
    dis_cef[0] = radial_distortion[0]
    dis_cef[1] = radial_distortion[1]
    # dis_cef[2] and dis_cef[3] remain 0
    
    # Step 3: Initialize undistortion maps
    # The sources do not provide the iterative solver for the inverse fisheye model.
    # In practice, this is handled by cv2.fisheye.initUndistortRectifyMap:
    # map1, map2 = cv2.fisheye.initUndistortRectifyMap(intrinsics, dis_cef, None, K_new, (width, height), cv2.CV_32FC1)
    map1, map2 = np.zeros((height, width), dtype=np.float32), np.zeros((height, width), dtype=np.float32)
    
    # Step 4: Apply remapping
    # The sources do not provide the bilinear/cubic interpolation implementation.
    # In practice, this is handled by cv2.remap:
    # undistorted = cv2.remap(image, map1, map2, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    undistorted = image.copy()
    
    # Step 5: Clip values
    undistorted = np.clip(undistorted, 0, 255.0)
    
    return undistorted
```

### Parameters
- **$D_0$**: Perpendicular distance to the target surface. Not given in the sources.
- **$\delta$**: Ray angle from center. Range is typically $[-\text{FOV}/2, \text{FOV}/2]$ [S1, unofficial].
- **Radial Distortion Coefficients ($k_1, k_2$)**: Extracted from camera metadata [S3, unofficial].
- **Focal Scale**: A multiplier to adjust the field of view in the undistorted image [S3, unofficial].

### Edge Cases and Pitfalls
- **Precision**: When $\delta$ approaches $\pm 90^\circ$, $\cos(\delta)$ approaches 0. In the naive formula $D_0/\cos(\delta)$, this leads to division by zero or very large numbers [S1, unofficial]. The corrected formula $D_0$ avoids this, but the ray direction itself becomes parallel to the wall, potentially missing intersections if the wall is finite [G].
- **Boundaries**: In image undistortion, pixels near the edges of the original fisheye image may map to coordinates outside the valid range of the undistorted image, requiring border handling (e.g., constant black borders) [S3, unofficial].
- **Degenerate Input**: If the principal point is not centered or the focal lengths are zero, the intrinsic matrix becomes singular, causing errors in map generation [S3, unofficial].

## Subtopics

### [Wall Height Projection](5801-wall-height-projection.md)
Calculates the vertical pixel extent of a wall segment on the screen based on the wall's real-world height, the projection plane distance, and the corrected perpendicular distance to the wall. It renders the scene as vertical strips per pixel column, drawing the wall strip and filling the remaining screen space with ceiling and floor colors. This method solves the problem of rendering flat walls with correct perspective scaling after fisheye distortion has been corrected, ensuring that the wall appears straight and properly sized relative to the viewer's position.

### Angular Fisheye Lens
An angular fisheye lens is a projection model where the distance from a pixel to the image center is proportional to the viewing angle $\alpha$, supporting fields of view up to 360 degrees with less distortion than hemispherical fisheye lenses [S5]. It is chosen when a wide, immersive view is required without the severe stretching of hemispherical projections [S5]. Implementation typically involves four GPU fragment passes: RayDirection (calculating ray direction from pixel to 3D polar coordinates), RayTfrontback (bounding box intersection), RayCasting (volume traversal), and Rendering (compositing) [S5].

### Keystoning and Rotation Correction
Real-time algorithms used to counteract optical distortions caused by non-perpendicular projection geometry, specifically keystoning and screen rotation [S6]. This is relevant in volumetric displays where the image is projected at a 45º angle onto a rotating screen [S6]. Implementation requires proprietary optics for focus and real-time geometric correction algorithms [S6].

## Operating characteristics
- **Time Complexity**:
  - Ray-based correction: $O(1)$ per ray, as it involves a single cosine multiplication [S1, unofficial].
  - Image-based correction: $O(W \times H)$ for generating maps and remapping, where $W, H$ are image dimensions [S3, unofficial].
- **Memory Complexity**:
  - Ray-based: $O(1)$ additional memory [S1, unofficial].
  - Image-based: $O(W \times H)$ for storing remapping maps [S3, unofficial].
- **Performance**: Ray-based correction is extremely fast and suitable for real-time rendering on GPUs [S1, unofficial]. Image-based correction is a preprocessing step and can be computationally intensive depending on image resolution and interpolation method [S3, unofficial].
- **Strengths**: Eliminates visual distortion of flat surfaces; simple mathematical implementation for ray-based methods; robust image correction using established libraries [S1, unofficial][S3, unofficial].
- **Limitations**: Ray-based method assumes flat surfaces [S1, unofficial]. Image-based method requires accurate camera calibration and may introduce artifacts at image boundaries [S3, unofficial].
- **When to use**: Use ray-based correction for wide-FOV raycasting engines rendering flat environments [S1, unofficial]. Use image-based correction for pre-processing captured fisheye imagery for volume rendering or VR [S3, unofficial].

## Background
The concept of correcting fisheye distortion in raycasting was popularized in interactive learning resources for raycasting, demonstrating how naive Euclidean distances cause a "fisheye bow" on flat walls [S1, unofficial]. The mathematical formulation $d_{corrected} = d_{naive} \cdot \cos(\delta)$ provides a simple geometric fix [S1, unofficial]. Image-based undistortion using OpenCV's fisheye model is a standard technique in computer vision, applied in recent research on spacetime Gaussians and neural rendering to handle wide-FOV camera data [S3, unofficial]. Angular fisheye lenses have been used in interactive volume rendering for medical visualization, offering wider views with less distortion [S5]. Keystoning correction is used in specialized volumetric display systems with angled projection optics [S6].

## Sources
[S1] mithraskuipers/InteractiveLearning-Raycasting, https://github.com/mithraskuipers/InteractiveLearning-Raycasting, fetched 2026-10-24 (unofficial)
[S2] Raycasting Prototype with DDA - GitHub, https://github.com/GPMLAD/raycasting, fetched 2026-10-25 (unofficial)
[S3] oppo-us-research/SpacetimeGaussians, https://github.com/oppo-us-research/SpacetimeGaussians, fetched 2026-10-27 (unofficial)
[S4] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
[S5] PDF The Magic Volume Lens: An Interactive Focus+Context Technique for ..., https://www3.cs.stonybrook.edu/~mueller/papers/lens_highres.pdf, fetched 2026-10-27
[S6] 100-million-voxel volumetric display, https://doi.org/10.1117/12.480930, fetched 2026-11-01
