# Camera Projection with Radial and Tangential Distortion

Also called: Brown-Conrady model, OpenCV distortion model

## Overview
This method maps 3D points to 2D pixel coordinates by applying a pinhole projection followed by radial and tangential distortion corrections [S1, unofficial]. It explicitly models lens imperfections, distinguishing it from ideal pinhole camera models [S1, unofficial].

## How it works
**Inputs:**
- `points`: Array of 3D points in world coordinates, shape $(N, 3)$.
- `camera`: Camera object containing intrinsic and extrinsic parameters.

**Outputs:**
- `pixel_coords`: Array of 2D pixel coordinates, shape $(N, 2)$.

**Data Structures:**
The `Camera` class holds the following fields [S1, unofficial]:
- `orientation`: $3 \times 3$ rotation matrix (float32).
- `position`: 3D translation vector (float32, shape $(3,)$).
- `focal_length`: Scalar focal length in pixels (float32).
- `principal_point`: 2D optical center $(c_x, c_y)$ (float32, shape $(2,)$).
- `skew`: Skew coefficient between axes (float32).
- `pixel_aspect_ratio`: Ratio of pixel height to width (float32).
- `radial_distortion`: Array of 3 radial coefficients $(k_1, k_2, k_3)$ (float32, shape $(3,)$).
- `tangential_distortion`: Array of 2 tangential coefficients $(p_1, p_2)$ (float32, shape $(2,)$).
- `image_size`: Image dimensions $(width, height)$ (uint32, shape $(2,)$).

**Parameters:**
- $k_1, k_2, k_3$: Radial distortion coefficients. Default: $0.0$ [S1, unofficial].
- $p_1, p_2$: Tangential distortion coefficients. Default: $0.0$ [S1, unofficial].
- $s$: Skew coefficient. Default: $0.0$ [S1, unofficial].
- $f$: Focal length in pixels. Default: Varies [S1, unofficial].
- $r_{aspect}$: Pixel aspect ratio. Default: $1.0$ [S1, unofficial].
- $(c_x, c_y)$: Principal point. Default: Varies [S1, unofficial].

**Steps:**
1. **Transform to Camera Local Coordinates:** Translate points by the camera position and rotate by the orientation matrix [S1, unofficial].
   $$ \mathbf{p}_{local} = \mathbf{R} (\mathbf{p}_{world} - \mathbf{t}) $$
   where $\mathbf{R}$ is `orientation` and $\mathbf{t}$ is `position` [S1, unofficial].
2. **Normalize Coordinates:** Project to normalized image plane coordinates $(x, y)$ using the $z$-component of the local point [S1, unofficial].
   $$ x = \frac{p_{local, x}}{p_{local, z}}, \quad y = \frac{p_{local, y}}{p_{local, z}} $$
3. **Compute Squared Radius:**
   $$ r^2 = x^2 + y^2 $$
4. **Apply Radial Distortion:** Compute the radial distortion factor $d$:
   $$ d = 1 + r^2 (k_1 + r^2 (k_2 + k_3 r^2)) $$
5. **Apply Tangential Distortion:** Correct $x$ and $y$ for tangential displacement [S1, unofficial].
   $$ x_{dist} = x \cdot d + 2 p_1 x y + p_2 (r^2 + 2 x^2) $$
   $$ y_{dist} = y \cdot d + 2 p_2 x_{dist} y + p_1 (r^2 + 2 y^2) $$
   Note: The implementation updates $x$ before computing $y_{dist}$, so the modified $x_{dist}$ is used in the $y_{dist}$ equation [S1, unofficial].
6. **Map to Pixel Coordinates:** Apply intrinsic parameters to convert to pixel space [S1, unofficial].
   $$ u = f_x x_{dist} + s y_{dist} + c_x $$
   $$ v = f_y y_{dist} + c_y $$
   where $f_x = \text{focal\_length}$, $f_y = \text{focal\_length} \times \text{pixel\_aspect\_ratio}$, $s = \text{skew}$, and $(c_x, c_y) = \text{principal\_point}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def project_points(points, camera):
    """
    Projects 3D points to 2D pixel coordinates using radial and tangential distortion.
    
    Args:
        points: list of (x, y, z) tuples, world coordinates.
        camera: Camera object with attributes orientation, position, focal_length,
                principal_point, skew, pixel_aspect_ratio, radial_distortion, tangential_distortion.
                
    Returns:
        list of (u, v) tuples, pixel coordinates.
    """
    results = []
    for p in points:
        # 1. Transform to camera local coordinates
        tx = p[0] - camera.position[0]
        ty = p[1] - camera.position[1]
        tz = p[2] - camera.position[2]
        
        # local_points = R @ translated
        R = camera.orientation
        lx = R[0][0]*tx + R[0][1]*ty + R[0][2]*tz
        ly = R[1][0]*tx + R[1][1]*ty + R[1][2]*tz
        lz = R[2][0]*tx + R[2][1]*ty + R[2][2]*tz

        # 2. Normalize coordinates
        # Guard against division by zero [G]
        if abs(lz) < 1e-12:
            lz = 1e-12 if lz >= 0 else -1e-12
        x = lx / lz
        y = ly / lz

        # 3. Compute squared radius
        r2 = x*x + y*y

        # 4. Apply radial distortion
        k1, k2, k3 = camera.radial_distortion[0], camera.radial_distortion[1], camera.radial_distortion[2]
        distortion = 1.0 + r2 * (k1 + r2 * (k2 + k3 * r2))

        # 5. Apply tangential distortion
        p1, p2 = camera.tangential_distortion[0], camera.tangential_distortion[1]
        x_dist = x * distortion + 2 * p1 * x * y + p2 * (r2 + 2 * x*x)
        # Note: uses updated x_dist for y calculation per source [S1, unofficial]
        y_dist = y * distortion + 2 * p2 * x_dist * y + p1 * (r2 + 2 * y*y)

        # 6. Map to pixel coordinates
        fx = camera.focal_length
        fy = camera.focal_length * camera.pixel_aspect_ratio
        s = camera.skew
        cx, cy = camera.principal_point[0], camera.principal_point[1]
        u = fx * x_dist + s * y_dist + cx
        v = fy * y_dist + cy

        results.append((u, v))
    return results
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** If $z=0$ (point on camera plane), normalization fails. A small epsilon or clamping is required [G].
- **Negative Depth:** Points behind the camera ($z < 0$) result in inverted coordinates. Typically, these points are clipped or ignored in rendering pipelines [G].
- **Distortion Coefficients:** Large distortion coefficients can cause significant warping, potentially mapping valid pixels outside the image bounds [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Strengths:** Accurately models real-world lens distortions, essential for rendering from calibrated cameras [S1, unofficial].
- **Limitations:** Computationally more expensive than ideal pinhole projection due to polynomial evaluation [G].
- **When to Use:** Not given in the sources. [S1, unofficial]
- **When Not to Use:** Not given in the sources. [S1, unofficial]

## Background
The method is implemented in the OPENCV camera model used by COLMAP and referenced in the MipNerF 360 repository pipeline [S1, unofficial]. It is commonly used in Structure-from-Motion (SfM) pipelines to convert between 3D world coordinates and 2D pixel coordinates for neural rendering tasks [S1, unofficial].

## Sources
[S1] 1lmao/4DGaussians, https://github.com/1lmao/4DGaussians, fetched 2026-11-16 (unofficial)
