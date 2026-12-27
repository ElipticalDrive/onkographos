# Ray Generation & Convention Conversion

Also called: Camera Ray Construction, NDC Ray Mapping

## Overview
This method converts 2D pixel coordinates into 3D world-space or Normalized Device Coordinate (NDC) rays, handling camera coordinate system conventions and projecting rays into a canonical NDC space for marching [S1, unofficial]. It differs from [Standard Camera Model Ray Generation](23950-standard-camera-model-ray-generation.md) by explicitly supporting multiple coordinate system conventions and providing a dedicated NDC transformation pipeline matching the `nerf-pytorch` implementation [S1, unofficial].

## How it works
**Inputs:**
- `pixel_coords`: Array of shape $(N, 2)$ or $(H, W, 2)$ containing integer pixel indices $(x, y)$ [S1, unofficial].
- `K`: $3 \times 3$ camera intrinsic matrix [S1, unofficial].
- `R`: $3 \times 3$ rotation matrix (camera-to-world) [S1, unofficial].
- `t`: $3$-element translation vector (camera center in world space) [S1, unofficial].
- `image_w`, `image_h`: Integer width and height of the image [S1, unofficial].
- `near_plane`: Float distance to the near clipping plane in world space [S1, unofficial].
- `pixel_center`: Boolean; if true, centers rays in pixels [S1, unofficial].
- `convention`: String specifying the camera coordinate system [S1, unofficial].
- `as_ndc`: Boolean; if true, outputs NDC rays [S1, unofficial].

**Outputs:**
- `rays_o`: Array of shape $(N, 3)$, ray origins in world or NDC space [S1, unofficial].
- `rays_d`: Array of shape $(N, 3)$, normalized ray directions in world or NDC space [S1, unofficial].

**Data Structures:**
- Tensors are dense float32 arrays with no special bit-packing [G].

**Steps:**

1.  **Pixel to Image Coordinates:**
    If `pixel_center` is true, add $0.5$ to each pixel coordinate [S1, unofficial]. Reshape `pixel_coords` into flat 1D arrays `x_img` and `y_img` of length $N = H \times W$ [S1, unofficial].

2.  **Extract Intrinsics:**
    Extract focal lengths and principal point from $K$:
    $$ f_x = K_{0,0}, \quad f_y = K_{1,1}, \quad c_x = K_{0,2}, \quad c_y = K_{1,2} $$ [S1, unofficial].

3.  **Compute Camera-Space Directions:**
    Calculate unnormalized directions in the camera's local coordinate system:
    $$ x_{cam} = \frac{x_{img} - c_x}{f_x} $$
    $$ y_{cam} = \frac{y_{img} - c_y}{f_y} $$ [S1, unofficial].

4.  **Apply Convention:**
    Stack the components into 3D vectors `dirs_cam` based on the `convention` string [S1, unofficial]:
    - `'opengl'`, `'blender'`, `'nerf'`: $[x_{cam}, -y_{cam}, -1]$
    - `'opencv'`, `'colmap'`: $[x_{cam}, y_{cam}, 1]$
    - `'pytorch3d'`, `'p3d'`: $[x_{cam}, -y_{cam}, 1]$

5.  **Transform to World Space:**
    Rotate directions to world space and normalize:
    $$ \mathbf{d}_{raw} = \text{dirs\_cam} \cdot R^T $$
    $$ \mathbf{d}_{world} = \frac{\mathbf{d}_{raw}}{\|\mathbf{d}_{raw}\| + 10^{-9}} $$
    Set the ray origin:
    $$ \mathbf{o}_{world} = \mathbf{t} $$ [S1, unofficial].

6.  **NDC Transformation (if `as_ndc` is true):**
    Compute scaling factors based on the focal length and image dimensions:
    $$ s_x = \frac{2.0 \cdot f_x}{\text{image\_w}}, \quad s_y = \frac{2.0 \cdot f_x}{\text{image\_h}} $$ [S1, unofficial].
    
    Shift origins to intersect the near plane in world-z. Let $o_z$ be the z-component of $\mathbf{o}_{world}$ and $d_z$ be the z-component of $\mathbf{d}_{world}$:
    $$ t_{ndc} = \frac{-(\text{near\_plane} + o_z)}{d_z + 10^{-9}} $$
    $$ \mathbf{o}_w = \mathbf{o}_{world} + t_{ndc} \cdot \mathbf{d}_{world} $$ [S1, unofficial].
    
    Compute NDC origin $(o_0, o_1, o_2)$ and direction $(d_0, d_1, d_2)$ components [S1, unofficial]:
    $$ o_0 = -s_x \left( \frac{o_{w,x}}{o_{w,z} + 10^{-9}} \right) $$
    $$ o_1 = -s_y \left( \frac{o_{w,y}}{o_{w,z} + 10^{-9}} \right) $$
    $$ o_2 = 1.0 + \frac{2.0 \cdot \text{near\_plane}}{o_{w,z} + 10^{-9}} $$
    $$ d_0 = -s_x \left( \frac{d_{w,x}}{d_{w,z}} - \frac{o_{w,x}}{o_{w,z}} \right) $$
    $$ d_1 = -s_y \left( \frac{d_{w,y}}{d_{w,z}} - \frac{o_{w,y}}{o_{w,z}} \right) $$
    $$ d_2 = \frac{-2.0 \cdot \text{near\_plane}}{o_{w,z} + 10^{-9}} $$
    
    Construct NDC rays:
    $$ \mathbf{o}_{ndc} = [o_0, o_1, o_2] $$
    $$ \mathbf{d}_{ndc} = [d_0, d_1, d_2] $$ [S1, unofficial].
    
    Normalize the NDC direction for marching:
    $$ \mathbf{d}_{marching} = \frac{\mathbf{d}_{ndc}}{\|\mathbf{d}_{ndc}\| + 10^{-9}} $$ [S1, unofficial].
    
    If `as_ndc` is false, set $\mathbf{o}_{ndc} = \mathbf{o}_{world}$ and $\mathbf{d}_{marching} = \mathbf{d}_{world}$ [S1, unofficial].

**Parameters:**
- `convention`: String. Values: `'opengl'`, `'blender'`, `'nerf'`, `'opencv'`, `'colmap'`, `'pytorch3d'`, `'p3d'` [S1, unofficial].
- `as_ndc`: Boolean. Default `False` [S1, unofficial].

**Pitfalls:**
- Division by zero in ray direction normalization and NDC computation is prevented by adding $10^{-9}$ to denominators [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_rays_and_convert_convention(
    pixel_coords, 
    K, 
    R, 
    t, 
    image_w, 
    image_h, 
    near_plane, 
    pixel_center=True, 
    convention='opengl', 
    as_ndc=False
):
    """
    Generate rays from pixel coordinates, applying camera convention and optional NDC conversion.
    
    Args:
        pixel_coords: (N, 2) array of pixel indices [x, y].
        K: (3, 3) camera intrinsic matrix.
        R: (3, 3) rotation matrix (camera to world).
        t: (3,) translation vector (camera center in world).
        image_w: int, image width.
        image_h: int, image height.
        near_plane: float, distance to near plane in world space.
        pixel_center: bool, if True, center rays in pixels.
        convention: str, camera coordinate system convention.
        as_ndc: bool, if True, convert to NDC space.
        
    Returns:
        rays_o: (N, 3) ray origins.
        rays_d: (N, 3) normalized ray directions.
    """
    # 1. Pixel to Image Coordinates
    if pixel_center:
        pixel_coords = pixel_coords + 0.5
    
    # Reshape to flat arrays
    x_img = pixel_coords[:, 0].astype(np.float32)
    y_img = pixel_coords[:, 1].astype(np.float32)
    
    # 2. Extract Intrinsics
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    
    # 3. Compute Camera-Space Directions
    x_cam = (x_img - cx) / fx
    y_cam = (y_img - cy) / fy
    
    # 4. Apply Convention
    # Stack into (N, 3)
    if convention in ['opengl', 'blender', 'nerf']:
        dirs_cam = np.stack([x_cam, -y_cam, -np.ones_like(x_cam)], axis=-1)
    elif convention in ['opencv', 'colmap']:
        dirs_cam = np.stack([x_cam, y_cam, np.ones_like(x_cam)], axis=-1)
    elif convention in ['pytorch3d', 'p3d']:
        dirs_cam = np.stack([x_cam, -y_cam, np.ones_like(x_cam)], axis=-1)
    else:
        raise ValueError(f"Unknown convention: {convention}")
        
    # 5. Transform to World Space
    # Rotate directions: dirs_cam @ R.T
    d_raw = np.dot(dirs_cam, R.T)
    
    # Normalize
    norms = np.linalg.norm(d_raw, axis=1, keepdims=True)
    d_world = d_raw / (norms + 1e-9)
    
    # Origin
    o_world = np.tile(t, (pixel_coords.shape[0], 1))
    
    if not as_ndc:
        return o_world, d_world
    
    # 6. NDC Transformation
    sx = 2.0 * fx / image_w
    sy = 2.0 * fx / image_h  # Note: sources use focal (fx) for both sx and sy [S1, unofficial]
    
    # Extract z components
    oz = o_world[:, 2]
    dz = d_world[:, 2]
    
    # Shift origins to intersect near plane
    t_ndc = -(near_plane + oz) / (dz + 1e-9)
    
    # o_w = o_world + t_ndc * d_world
    t_ndc_expanded = t_ndc[:, np.newaxis]
    o_w = o_world + t_ndc_expanded * d_world
    
    # Compute NDC components
    oz_safe = oz + 1e-9
    dz_safe = dz + 1e-9
    
    # Origins
    o0 = -sx * (o_w[:, 0] / oz_safe)
    o1 = -sy * (o_w[:, 1] / oz_safe)
    o2 = 1.0 + 2.0 * near_plane / oz_safe
    
    # Directions
    d0 = -sx * (d_world[:, 0] / dz_safe - o_w[:, 0] / oz_safe)
    d1 = -sy * (d_world[:, 1] / dz_safe - o_w[:, 1] / oz_safe)
    d2 = -2.0 * near_plane / oz_safe
    
    # Construct NDC rays
    o_ndc = np.stack([o0, o1, o2], axis=-1)
    d_ndc = np.stack([d0, d1, d2], axis=-1)
    
    # Normalize NDC direction
    d_ndc_norms = np.linalg.norm(d_ndc, axis=1, keepdims=True)
    d_marching = d_ndc / (d_ndc_norms + 1e-9)
    
    return o_ndc, d_marching
```

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] evan-wes/nerf-sandbox, https://github.com/evan-wes/nerf-sandbox, fetched 2026-11-06 (unofficial)
