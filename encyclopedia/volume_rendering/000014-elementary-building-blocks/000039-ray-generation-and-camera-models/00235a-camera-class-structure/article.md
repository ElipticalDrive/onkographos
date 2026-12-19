# Camera Class Structure
Also called: Camera Layout, Camera Setup, Camera Struct, Camera fields layout, camera constructor

## Overview
The Camera Class Structure defines the geometric state and parameter storage required to generate rays for volume rendering [G]. It serves as the central data container for camera position, orientation, field of view, and clipping planes, enabling the translation from screen coordinates to world-space rays [S4, S5], and differs from sibling methods like [Camera Matrix and Coordinate Transformation](6231-camera-matrix-and-coordinate-transformation.md) by focusing on raw parameter storage rather than transformation matrices [G].

## How it works
### Inputs and Outputs
**Inputs:**
- Camera position $\mathbf{p}$ (3D vector) [S1, unofficial][S4, S5].
- Orientation, defined by a quaternion [S1, unofficial] or by explicit view/up vectors [S2, S3, unofficial].
- Field of view (FOV) [S1, S2, unofficial].
- Clipping distances: near $d_{near}$ and far $d_{far}$ [S1, unofficial].
- Image plane dimensions: width $w$ and resolution (width/height in pixels) [S4, S5].
- Up direction vector (north vector) $\mathbf{u}_{north}$ [S4, S5].

**Outputs:**
- A fully initialized camera object/struct capable of generating rays [S4, S5].
- Derived basis vectors: right ($\mathbf{x}_{axis}$), up ($\mathbf{z}_{axis}$ or $\mathbf{y}_{axis}$ depending on convention), and forward ($\mathbf{v}_{iew}$) [S2, unofficial].
- Image plane origin $\mathbf{o}_{img}$ [S2, unofficial].

### Data Structures
The layout varies by implementation, but common fields include:

1.  **Compact Struct (GPU-friendly):**
    -   `position`: `vec3<f32>` (12 bytes) [S1, unofficial].
    -   `fov`: `f32` (4 bytes) [S1, unofficial].
    -   `orientation`: `quat` (16 bytes) [S1, unofficial].
    -   `clip_near`: `f32` (4 bytes) [S1, unofficial].
    -   `clip_far`: `f32` (4 bytes) [S1, unofficial].
    -   Total size: 40 bytes, aligned to 16 bytes [S1, unofficial].

2.  **Extended Struct (Editor/High-level):**
    -   `_forward`: `vec3` [S3, unofficial].
    -   `_up`: `vec3` [S3, unofficial].
    -   `_position`: `vec3` [S3, unofficial].
    -   `_zoom`: `vec3` [S3, unofficial].
    -   `_view`: `mat4` [S3, unofficial].
    -   `_lightDir`: `vec3` [S3, unofficial].
    -   `volumeCentre`: `vec3` [S3, unofficial].
    -   `volumeScale`: `vec3` [S3, unofficial].

3.  **Scene Object Fields:**
    -   `position()`: Scene-space position [S4, S5].
    -   `width()`: Width of the visible plane [S4, S5].
    -   `focus()`: Look-at point [S4, S5].
    -   `resolution()`: Image resolution [S4, S5].
    -   `north_vector`: Up direction [S4, S5].
    -   `lens`: Object controlling ray traversal (e.g., distortion) [S4, S5].

### Initialization Steps
The initialization process constructs the camera's local coordinate system and image plane geometry [S2, unofficial].

1.  **Normalize Basis Vectors:**
    Let $\mathbf{v}$ be the view direction (forward) and $\mathbf{u}$ be the up vector [S2, unofficial].
    $$ \mathbf{v} = \text{normalize}(\mathbf{v}) $$
    $$ \mathbf{u} = \text{normalize}(\mathbf{u}) $$

2.  **Compute Right Vector:**
    In a right-handed coordinate system, the right vector $\mathbf{x}_{axis}$ is computed via the cross product [S4]:
    $$ \mathbf{x}_{axis} = \text{normalize}(\text{cross}(\mathbf{v}, \mathbf{u})) $$

3.  **Compute True Up Vector:**
    Recalculate the up vector to ensure orthogonality with the view and right vectors [S2, unofficial]:
    $$ \mathbf{z}_{axis} = \text{normalize}(\text{cross}(\mathbf{v}, \mathbf{x}_{axis})) $$

4.  **Calculate Distance to Image Plane:**
    Given the vertical field of view $\theta$ (in radians), the distance $d$ from the camera origin to the image plane is [S2, unofficial]:
    $$ d = \frac{0.5}{\tan(\theta / 2)} $$
    *Note: Source [S2, unofficial] uses `fov * pi / 360.0` assuming input is degrees, equivalent to $\theta/2$ in radians.*

5.  **Calculate Image Plane Origin:**
    The origin of the image plane $\mathbf{o}_{img}$ is offset from the camera position $\mathbf{p}$ along the view direction [S2, unofficial]. Let $r$ be the aspect ratio ($width/height$) [S2, unofficial].
    $$ \text{left} = -r \times 0.5 $$
    $$ \text{top} = 0.5 $$
    $$ \mathbf{o}_{img} = \mathbf{p} + d \cdot \mathbf{v} + \text{left} \cdot \mathbf{x}_{axis} - \text{top} \cdot \mathbf{z}_{axis} $$

6.  **Scale Right Vector:**
    The right vector is scaled by the aspect ratio to handle non-square pixels or rectangular frustums correctly during ray direction calculation [S2, unofficial]:
    $$ \mathbf{x}_{axis} = \mathbf{x}_{axis} \times r $$

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def init_camera(position, view_dir, up_dir, fov_degrees, aspect_ratio):
    """
    Initializes camera basis vectors and image plane origin.
    Assumes right-handed coordinate system.
    Assumes standard math/vector operations: normalize, cross, tan [G].
    """
    # 1. Normalize input vectors
    v = normalize(view_dir)
    u = normalize(up_dir)
    
    # 2. Compute orthogonal basis
    x_axis = normalize(cross(v, u))
    z_axis = normalize(cross(v, x_axis))
    
    # 3. Calculate distance to image plane
    # Matches S2: dist = 0.5f / tan(fov * float(pi) / 360.f)
    dist = 0.5 / tan(fov_degrees * 3.141592653589793 / 360.0)
    
    # 4. Calculate image plane origin
    left = -aspect_ratio * 0.5
    top = 0.5
    img_plane_origin = position + (dist * v) + (left * x_axis) - (top * z_axis)
    
    # 5. Scale x_axis by aspect ratio for ray direction computation
    x_axis_scaled = x_axis * aspect_ratio
    
    return {
        "position": position,
        "view": v,
        "right": x_axis_scaled,
        "up": z_axis,
        "img_plane_origin": img_plane_origin,
        "dist": dist
    }
```

### Parameters and Typical Values
-   Aspect Ratio: Width / Height of the render target [S2, unofficial].
-   Clipping Planes: $d_{near}$ and $d_{far}$ define the valid ray segment [S1, unofficial].
-   Coordinate System: Right-handed [S4].

### Edge Cases and Pitfalls
-   **Degenerate Up Vector:** If `up_dir` is parallel to `view_dir`, `cross(v, u)` results in a zero vector. A guard clause or fallback up vector (e.g., $(0,1,0)$) is required [G].
-   **Precision:** Floating-point errors in normalization can accumulate. Recalculating the up vector via cross product (Step 3) ensures orthogonality [S2, unofficial].
-   **Aspect Ratio Handling:** Failing to scale the right vector by the aspect ratio (Step 5) results in distorted images on non-square screens [S2, unofficial].
-   **Update Propagation:** In high-level abstractions, changing one property (e.g., position) may trigger updates to all derived properties (basis vectors, image plane) [S4, S5].

## Subtopics

### [Camera Augmentation](13322-camera-augmentation.md)
Perturbs camera parameters (intrinsics/extrinsics) during training to improve robustness. Treats parameters as stochastic variables rather than constants.

## Operating characteristics
-   **Time Complexity:** $O(1)$ for initialization [G].
-   **Memory Complexity:** $O(1)$ per camera [G]. Typically 40–100 bytes depending on the struct layout [S1, S3, unofficial].
-   **Performance:** Initialization is fast. The struct is designed for efficient GPU uniform buffer binding (e.g., 16-byte alignment) [S1, unofficial].
-   **Strengths:** Simple, explicit geometric definition. Easy to debug and modify [G].
-   **Limitations:** Does not handle complex lens effects or distortion natively; these require additional objects (e.g., `lens` field) [S4, S5].

## Background
The camera class structure abstracts the physical camera into a mathematical model defined by position, orientation, and field of view [S4, S5]. Modern implementations often separate the raw parameters (struct) from the transformation matrices (view/projection) to allow for flexible updates and GPU optimization [S1, S2, unofficial]. The right-handed coordinate system is a common convention in many graphics APIs and volume rendering frameworks [S4].

## Sources
[S1] unfinishedprogram/ray-marcher, https://github.com/unfinishedprogram/ray-marcher, fetched 2026-10-26 (unofficial)
[S2] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
[S3] fraserlove/ossium, https://github.com/fraserlove/ossium, fetched 2026-10-27 (unofficial)
[S4] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S5] https://yt-project.org/docs/dev/visualizing/volume_rendering.html, fetched 2026-10-29
