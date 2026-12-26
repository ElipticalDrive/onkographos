# Camera Projection with Radial and Tangential Distortion

Also called: Brown-Conrady model, OpenCV distortion model

## Overview
This method maps 3D points in camera-local coordinates to 2D pixel coordinates by applying a pinhole projection followed by radial and tangential distortion corrections [S1, unofficial]. It differs from the sibling [Camera Ray Projection](11864-camera-ray-projection.md) by explicitly modeling lens imperfections (Brown-Conrady distortion) rather than assuming an ideal pinhole model, allowing for accurate rendering of images captured with real-world lenses [S1, unofficial].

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
1. **Transform to Camera Local Coordinates:**
   Translate points by the camera position and rotate by the orientation matrix.
   $$ \mathbf{p}_{local} = \mathbf{R} (\mathbf{p}_{world} - \mathbf{t}) $$
   where $\mathbf{R}$ is `orientation` and $\mathbf{t}$ is `position`.

2. **Normalize Coordinates:**
   Project to normalized image plane coordinates $(x, y)$ using the $z$-component of the local point.
   $$ x = \frac{p_{local, x}}{p_{local, z}}, \quad y = \frac{p_{local, y}}{p_{local, z}} $$

3. **Compute Squared Radius:**
   $$ r^2 = x^2 + y^2 $$

4. **Apply Radial Distortion:**
   Compute the radial distortion factor $d$:
   $$ d = 1 + r^2 (k_1 + r^2 (k_2 + k_3 r^2)) $$

5. **Apply Tangential Distortion:**
   Correct $x$ and $y$ for tangential displacement:
   $$ x_{dist} = x \cdot d + 2 p_1 x y + p_2 (r^2 + 2 x^2) $$
   $$ y_{dist} = y \cdot d + 2 p_2 x y + p_1 (r^2 + 2 y^2) $$

6. **Map to Pixel Coordinates:**
   Apply intrinsic parameters to convert to pixel space:
   $$ u = f_x x_{dist} + s y_{dist} + c_x $$
   $$ v = f_y y_{dist} + c_y $$
   Note: In the provided implementation, $f_x = f_y = \text{focal\_length}$ and $f_y$ is scaled by `pixel_aspect_ratio` in the code logic, but the formula above reflects the standard OpenCV model where $f_x$ and $f_y$ may differ. The source code uses `focal_length` for both axes and applies aspect ratio to $y$ [S1, unofficial]. Specifically:
   $$ u = \text{focal\_length} \cdot x_{dist} + \text{skew} \cdot y_{dist} + c_x $$
   $$ v = \text{focal\_length} \cdot \text{pixel\_aspect\_ratio} \cdot y_{dist} + c_y $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def project_points(points, camera):
    """
    Projects 3D points to 2D pixel coordinates using radial and tangential distortion.
    
    Args:
        points: np.ndarray of shape (N, 3), world coordinates.
        camera: Camera object with attributes orientation, position, focal_length,
                principal_point, skew, pixel_aspect_ratio, radial_distortion, tangential_distortion.
                
    Returns:
        np.ndarray of shape (N, 2), pixel coordinates (u, v).
    """
    # 1. Transform to camera local coordinates
    # translated_points = points - camera.position
    # local_points = (camera.orientation @ translated_points.T).T
    # Note: Matrix multiplication order depends on row/column vector convention.
    # Assuming points are row vectors (N, 3), orientation is (3, 3).
    translated_points = points - camera.position
    local_points = translated_points @ camera.orientation.T
    
    # 2. Normalize coordinates
    # Avoid division by zero for points on or behind the camera plane
    z = local_points[:, 2:3] # Shape (N, 1)
    # Guard against division by zero [G]
    z_safe = np.where(z == 0, 1e-8, z)
    
    x = local_points[:, 0:1] / z_safe
    y = local_points[:, 1:2] / z_safe
    
    # 3. Compute squared radius
    r2 = x**2 + y**2
    
    # 4. Apply radial distortion
    # k1, k2, k3 from camera.radial_distortion
    k1 = camera.radial_distortion[0]
    k2 = camera.radial_distortion[1]
    k3 = camera.radial_distortion[2]
    
    distortion = 1.0 + r2 * (k1 + r2 * (k2 + k3 * r2))
    
    # 5. Apply tangential distortion
    # p1, p2 from camera.tangential_distortion
    p1 = camera.tangential_distortion[0]
    p2 = camera.tangential_distortion[1]
    
    x_dist = x * distortion + 2 * p1 * x * y + p2 * (r2 + 2 * x**2)
    y_dist = y * distortion + 2 * p2 * x * y + p1 * (r2 + 2 * y**2)
    
    # 6. Map to pixel coordinates
    fx = camera.focal_length
    fy = camera.focal_length * camera.pixel_aspect_ratio
    sx = camera.skew
    cx = camera.principal_point[0]
    cy = camera.principal_point[1]
    
    u = fx * x_dist + sx * y_dist + cx
    v = fy * y_dist + cy
    
    return np.concatenate([u, v], axis=1)
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** If $z=0$ (point on camera plane), normalization fails. A small epsilon or clamping is required [G].
- **Negative Depth:** Points behind the camera ($z < 0$) result in inverted coordinates. Typically, these points are clipped or ignored in rendering pipelines [G].
- **Distortion Coefficients:** Large distortion coefficients can cause significant warping, potentially mapping valid pixels outside the image bounds.

## Operating characteristics
- **Time Complexity:** $O(N)$ for $N$ points, involving constant-time arithmetic operations per point.
- **Memory Complexity:** $O(N)$ to store input and output coordinates.
- **Strengths:** Accurately models real-world lens distortions (Brown-Conrady), essential for photorealistic rendering from calibrated cameras [S1, unofficial].
- **Limitations:** Computationally more expensive than ideal pinhole projection due to polynomial evaluation. Performance degrades if distortion coefficients are extremely large, requiring careful handling of boundary conditions.
- **When to Use:** When rendering from cameras calibrated with the OpenCV model (e.g., COLMAP outputs) and lens distortion is significant [S1, unofficial].
- **When Not to Use:** For ideal pinhole cameras or when distortion is negligible and performance is critical.

## Background
The Brown-Conrady model is a standard method for correcting lens distortion in computer vision, widely implemented in libraries like OpenCV and COLMAP [S1, unofficial]. It is commonly used in Structure-from-Motion (SfM) pipelines, such as those in the MipNerF 360 repository, to convert between 3D world coordinates and 2D pixel coordinates for neural rendering tasks [S1, unofficial].

## Sources
[S1] 1lmao/4DGaussians, https://github.com/1lmao/4DGaussians, fetched 2026-11-16 (unofficial)
