# Pinhole Camera Ray Generation

Also called: Pinhole Camera, Point camera model

## Overview
The pinhole camera model generates a set of 3D rays for volume rendering by assuming all light passes through a single optical center (the pinhole) [S12, unofficial]. It solves the problem of mapping 2D screen pixel coordinates to 3D viewing directions in world space, providing a perspective projection where rays diverge from a fixed origin [S14, unofficial]. Unlike orthographic models where rays share a direction, the pinhole model uses varying directions to achieve perspective [S14, unofficial]. It is distinguished from its siblings by its simplicity: it assumes an infinitesimal aperture, meaning everything is in focus and there is no depth of field [S12, unofficial]. It builds on [Camera Matrix Ray Generation](2172-camera-matrix-ray-generation.md) by often bypassing explicit matrix multiplication in favor of direct geometric construction using field-of-view (FOV) parameters, though it is mathematically equivalent to the pinhole case of the camera matrix model.

## How it works
**Inputs:**
*   `position`: Camera origin in world space (3D vector) [S12, unofficial].
*   `forward`: Normalized direction the camera looks [S12, unofficial].
*   `world_up`: World up vector (typically $(0,1,0)$) used to resolve orientation [S12, unofficial].
*   `fov`: Vertical field of view angle (degrees or radians) [S12, unofficial].
*   `aspect_ratio`: Image width divided by height [S12, unofficial].
*   `width`, `height`: Image dimensions in pixels [S12, unofficial].
*   `pixel_i`, `pixel_j`: Integer pixel coordinates $(0 \dots width-1, 0 \dots height-1)$ [S12, unofficial].
*   `jitter`: Optional random values $(u, v) \in [0,1)$ for anti-aliasing [S12, unofficial].

**Outputs:**
*   `ray_origin`: Same as `position` [S12, unofficial].
*   `ray_direction`: Normalized 3D vector pointing from `position` through the pixel [S12, unofficial].

**Data Structures:**
*   **Camera Basis:** Three orthonormal vectors $\mathbf{forward}, \mathbf{right}, \mathbf{up}$ forming a local coordinate system.
*   **Viewport Dimensions:** Physical width and height of the image plane at unit focal distance.

**Steps:**

1.  **Construct Camera Basis:**
    Compute the right and up vectors in world space.
    $$ \mathbf{forward} = \text{normalize}(\text{target} - \text{position}) $$
    $$ \mathbf{right} = \text{normalize}(\text{cross}(\mathbf{forward}, \text{world\_up})) $$
    $$ \mathbf{up} = \text{cross}(\mathbf{right}, \mathbf{forward}) $$
    Note: The order of cross product for `right` depends on the coordinate system handedness. In right-handed systems where `forward` is $-Z$, `right` is often `cross(world_up, forward)` or `cross(forward, world_up)` depending on axis alignment. The sources use `cross(forward, world_up)` for `right` [S12, unofficial].

2.  **Compute Viewport Dimensions:**
    Calculate the physical size of the image plane at a unit distance from the camera.
    $$ \text{viewport\_height} = 2 \cdot \tan\left(\frac{\text{fov}}{2}\right) $$
    $$ \text{viewport\_width} = \text{viewport\_height} \cdot \text{aspect\_ratio} $$
    [S12, unofficial]

3.  **Map Pixel to NDC:**
    Convert pixel coordinates to Normalized Device Coordinates (NDC) in the range $[-1, 1]$. Anti-aliasing jitter is added.
    $$ u = \frac{\text{pixel\_i} + \text{jitter}_u}{\text{width}} $$
    $$ v = \frac{\text{pixel\_j} + \text{jitter}_v}{\text{height}} $$
    $$ \text{ndc}_x = 2u - 1 $$
    $$ \text{ndc}_y = 2v - 1 $$
    [S12, unofficial]

4.  **Compute Ray Direction:**
    Construct the direction vector by combining the forward vector with the scaled right and up components.
    $$ \mathbf{d} = \text{forward} + \text{ndc}_x \cdot \left(\frac{\text{viewport\_width}}{2}\right) \cdot \mathbf{right} + \text{ndc}_y \cdot \left(\frac{\text{viewport\_height}}{2}\right) \cdot \mathbf{up} $$
    $$ \text{ray\_direction} = \text{normalize}(\mathbf{d}) $$
    [S12, unofficial]

5.  **Return Ray:**
    $$ \text{Ray}(\text{origin}=\text{position}, \text{direction}=\text{ray\_direction}) $$
    [S12, unofficial]

**Alternative Implementation (Tangent Space / Equal Tangent Division):**
Some implementations (e.g., [S1, unofficial]) sample the FOV using equal division of tangent rather than NDC. This is useful for non-square pixels or specific sampling patterns.
1.  Compute step sizes: $dh = \tan(\text{hfov}) / \text{hsize}$, $dv = \tan(\text{vfov}) / \text{vsize}$.
2.  Loop $h$ from $-\text{hsize}/2$ to $\text{hsize}/2$ and $v$ from $-\text{vsize}/2$ to $\text{vsize}/2$.
3.  Construct local direction: $\mathbf{d}_{local} = (dv \cdot v, dh \cdot h, 1.0)$.
4.  Rotate $\mathbf{d}_{local}$ by the camera orientation matrix $R$: $\mathbf{d}_{world} = R \cdot \mathbf{d}_{local}$.
5.  Normalize $\mathbf{d}_{world}$.

**Alternative Implementation (Intrinsic Matrix):**
If intrinsic matrix $K$ is known:
1.  Compute inverse intrinsics $K^{-1}$ [S10, unofficial].
2.  For pixel $(i,j)$, create vector $\mathbf{v} = (i, j, 1)^T$ [S10, unofficial].
3.  Transform to camera coordinates: $\mathbf{d}_{cam} = K^{-1} \mathbf{v}$ [S10, unofficial].
4.  Normalize $\mathbf{d}_{cam}$ [S10, unofficial].
5.  Transform to world coordinates using camera rotation $R_{world\_to\_cam}$: $\mathbf{d}_{world} = R_{world\_to\_cam}^T \mathbf{d}_{cam}$ [S8, unofficial].

**Parameters:**
*   `fov`: Vertical FOV. Typical values: $60^\circ$ (telephoto), $90^\circ$ (wide), $120^\circ$ (very wide) [S12, unofficial]. A 50mm lens on a 35mm sensor results in $\approx 39.6^\circ$ [S12, unofficial].
*   `aspect_ratio`: Width / Height [S12, unofficial].
*   `jitter`: Random float in $[0,1)$ for multi-sampling [S12, unofficial].

**Edge Cases and Pitfalls:**
*   **Perspective Projection Artifacts:** Do not apply a perspective projection matrix to the ray direction after computing it from an origin-relative view plane; this causes fish-eye/flat-render-rotated artifacts. Perspective projection is only needed for scan-conversion, not ray direction computation [S14, unofficial].
*   **Coordinate System Handedness:** The cross product order for `right` and `up` must match the coordinate system (left-handed vs right-handed) and the definition of `forward` (looking down $+Z$ or $-Z$) [S12, unofficial].
*   **Zero Division:** Ensure `width` and `height` are non-zero when computing NDC [S12, unofficial].
*   **Mobile GPU Shaders:** On some mobile Intel Graphics 6xx chipsets, compute shaders generating these rays may fail silently or throw AccessViolationException, resulting in purple screens [S6, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_pinhole_ray(position, target, world_up, fov_deg, width, height, pixel_i, pixel_j, jitter_u=0.0, jitter_v=0.0):
    """
    Generates a ray for a pinhole camera.
    
    Args:
        position: np.ndarray (3,), camera origin.
        target: np.ndarray (3,), look-at point.
        world_up: np.ndarray (3,), world up vector.
        fov_deg: float, vertical field of view in degrees.
        width: int, image width.
        height: int, image height.
        pixel_i: int, pixel column index.
        pixel_j: int, pixel row index.
        jitter_u: float, horizontal jitter [0, 1).
        jitter_v: float, vertical jitter [0, 1).
        
    Returns:
        origin: np.ndarray (3,)
        direction: np.ndarray (3,)
    """
    # 1. Construct Camera Basis
    forward = target - position
    forward_norm = np.linalg.norm(forward)
    if forward_norm < 1e-8:
        raise ValueError("Camera position and target are identical")
    forward = forward / forward_norm
    
    # Right vector: cross(forward, world_up) as per [S12, unofficial]
    # Note: In standard right-handed systems with forward=-Z, right is often cross(world_up, forward).
    # We follow [S12, unofficial] exactly.
    right = np.cross(forward, world_up)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-8:
        # Fallback if forward is parallel to world_up
        right = np.array([1.0, 0.0, 0.0]) 
    else:
        right = right / right_norm
        
    up = np.cross(right, forward)
    
    # 2. Compute Viewport Dimensions
    fov_rad = np.radians(fov_deg)
    viewport_height = 2.0 * np.tan(fov_rad / 2.0)
    aspect_ratio = width / height
    viewport_width = viewport_height * aspect_ratio
    
    # 3. Map Pixel to NDC
    u = (pixel_i + jitter_u) / width
    v = (pixel_j + jitter_v) / height
    
    ndc_x = 2.0 * u - 1.0
    ndc_y = 2.0 * v - 1.0
    
    # 4. Compute Ray Direction
    # d = forward + ndc_x * (viewport_width / 2) * right + ndc_y * (viewport_height / 2) * up
    direction = forward + ndc_x * (viewport_width / 2.0) * right + ndc_y * (viewport_height / 2.0) * up
    
    # 5. Normalize
    direction = direction / np.linalg.norm(direction)
    
    return position, direction

def generate_pinhole_rays_batch(position, target, world_up, fov_deg, width, height, jitter=False):
    """
    Generates rays for all pixels in the image.
    """
    origins = []
    directions = []
    
    for j in range(height):
        for i in range(width):
            if jitter:
                u_jitter = np.random.rand()
                v_jitter = np.random.rand()
            else:
                u_jitter = 0.0
                v_jitter = 0.0
                
            orig, dir = generate_pinhole_ray(position, target, world_up, fov_deg, width, height, i, j, u_jitter, v_jitter)
            origins.append(orig)
            directions.append(dir)
            
    return np.array(origins), np.array(directions)
```

## Subtopics

### [Pinhole Camera with Depth of Field](5283-pinhole-camera-with-depth-of-field.md)
This method extends the pinhole camera model by generating rays from a random point on a lens disk rather than a single focal point, simulating defocus blur (depth of field). It differs from the standard pinhole model by introducing an aperture radius parameter that controls the spread of ray origins, allowing for realistic focus falloff based on scene depth.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per ray. The computation involves a constant number of vector operations (cross, normalize, multiply, add). Generating rays for an entire image is $O(W \cdot H)$.
*   **Memory Complexity:** $O(1)$ auxiliary memory per ray. Storing rays for an entire image requires $O(W \cdot H)$ memory for origins and directions.
*   **Performance:** Extremely fast. It is the baseline for ray generation in most real-time and offline renderers.
*   **Strengths:** Simple to implement, computationally cheap, provides correct perspective projection.
*   **Limitations:** No depth of field (everything is in focus), which can look unrealistic for scenes requiring bokeh effects.
*   **When to use:** Standard perspective rendering, volume rendering where depth of field is not required, or as a base for more complex camera models.
*   **When not to use:** When realistic lens blur (depth of field) is needed; use [Pinhole Camera with Depth of Field](5283-pinhole-camera-with-depth-of-field.md) instead.

## Background
The pinhole camera model is one of the simplest and most fundamental camera models in computer graphics and computer vision [S12, unofficial]. It assumes an infinitesimally small aperture (pinhole) through which all light rays pass [S12, unofficial]. This model provides a natural perspective projection without the need for a projection matrix, as rays originate from a single point (the camera/eye) and pass through an image plane [S14, unofficial]. It is widely used in raytracing and raymarching implementations due to its simplicity and correctness [S12, unofficial]. The relationship between focal length and field of view is defined by $fov = 2 \cdot \arctan(\text{sensor\_height} / (2 \cdot \text{focal\_length}))$ [S12, unofficial]. Common lens focal lengths on a 35mm sensor include 50mm ($\approx 39.6^\circ$ FOV) and 24mm ($\approx 73.7^\circ$ FOV) [S12, unofficial].

## Sources
[S1] RMonica/basic_next_best_view, https://github.com/RMonica/basic_next_best_view, fetched 2026-10-24 (unofficial)
[S2] Raycasting Prototype with DDA - GitHub, https://github.com/GPMLAD/raycasting, fetched 2026-10-25 (unofficial)
[S3] CSE-333-Computer-Graphics-2020/VolumeRayCasting, https://github.com/CSE-333-Computer-Graphics-2020/VolumeRayCasting, fetched 2026-10-26 (unofficial)
[S4] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)
[S5] kwea123/nerf_pl, https://github.com/kwea123/nerf_pl, fetched 2026-10-26 (unofficial)
[S6] Gomosuza/ray-marching, https://github.com/Gomosuza/ray-marching, fetched 2026-10-26 (unofficial)
[S7] Laityperfect7/GaussianScan-Recon, https://github.com/Laityperfect7/GaussianScan-Recon, fetched 2026-10-27 (unofficial)
[S8] AlexSheldrick/density_bounded_ray_weights, https://github.com/AlexSheldrick/density_bounded_ray_weights, fetched 2026-10-27 (unofficial)
[S9] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)
[S10] ziplab/VolSplat, https://github.com/ziplab/VolSplat, fetched 2026-10-27 (unofficial)
[S11] Mercerai/PFGS, https://github.com/Mercerai/PFGS, fetched 2026-10-28 (unofficial)
[S12] Camera Model in Path Tracing - Pinhole, Lens, and DOF Guide | Dev ..., https://code-note-vr.vercel.app/pathtracer-learning-camera-model, fetched 2026-10-29 (unofficial)
[S13] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S14] Skewed: a rotating camera in a simple CPU-based voxel raycaster/raytracer, https://stackoverflow.com/questions/9857347/skewed-a-rotating-camera-in-a-simple-cpu-based-voxel-raycaster-raytracer, fetched 2026-10-30 (unofficial)
