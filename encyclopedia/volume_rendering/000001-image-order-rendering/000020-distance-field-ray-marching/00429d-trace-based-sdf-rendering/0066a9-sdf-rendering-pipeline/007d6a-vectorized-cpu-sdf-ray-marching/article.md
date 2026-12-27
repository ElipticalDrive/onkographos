# Vectorized CPU SDF Ray Marching

Also called: Vectorized CPU Perspective SDF Renderer

## Overview
A vectorized CPU renderer for Signed Distance Fields (SDF) that returns RGB images, hit masks, and ray distances [S1, unofficial]. It uses a vertical perspective field of view and marches rays using a Lipschitz-bound step size [S1, unofficial].

## How it works
**Inputs:**
- `sdf`: A callable function accepting a NumPy array of points with shape `(N, 3)` and returning finite real distances with shape `(N,)` [S1, unofficial].
- `camera`: A finite three-vector defining the camera origin [S1, unofficial].
- `target`: A finite three-vector defining the camera look-at point [S1, unofficial].
- `up`: A finite three-vector defining the camera up direction, normalized to unit length [S1, unofficial].
- `width`, `height`: Positive integers defining image resolution [S1, unofficial].
- `fov_degrees`: Finite positive real, less than 180, defining vertical field of view [S1, unofficial].
- `max_steps`: Positive integer defining maximum ray march iterations [S1, unofficial].
- `epsilon`: Finite positive real defining the hit threshold [S1, unofficial].
- `max_distance`: Finite positive real defining the far plane [S1, unofficial].
- `lipschitz`: Finite positive real defining the Lipschitz constant for step sizing [S1, unofficial].

**Outputs:**
- `image`: RGB image of shape `(height, width, 3)` with values in `[0, 255]` (uint8). Hit pixels are colored `(180, 205, 230)`; non-hit pixels are `(0, 0, 0)` [S1, unofficial].
- `hit_mask`: Boolean array of shape `(height, width)`, true where rays hit the SDF [S1, unofficial].
- `depths`: Float array of shape `(height, width)`, containing ray distance to hit or infinity if no hit [S1, unofficial].

**Data Structures:**
- Points array: `(N, 3)` float32 or float64, representing 3D coordinates [S1, unofficial].
- Directions array: `(height, width, 3)` float32 or float64, representing normalized ray directions [S1, unofficial].

**Steps:**
1. **Validate Inputs:** Ensure `width`, `height`, `max_steps` are positive integers [S1, unofficial]. Ensure `fov_degrees`, `epsilon`, `max_distance`, `lipschitz` are finite positive reals and `fov_degrees < 180` [S1, unofficial]. Ensure `sdf` is callable [S1, unofficial]. Raise `ValueError` if inputs are invalid [S1, unofficial].
2. **Compute Camera Basis:** `forward = normalize(target - camera)` [S1, unofficial]. `right = normalize(cross(forward, up))` [S1, unofficial]. `vertical = cross(right, forward)` [S1, unofficial]. All vectors are unit length [S1, unofficial].
3. **Compute Pixel Directions:** `scale = tan(fov_degrees * pi / 360)` [S1, unofficial]. `x_coords = (2 * (arange(width) + 0.5) / width - 1) * scale * width / height` [S1, unofficial]. `y_coords = (1 - 2 * (arange(height) + 0.5) / height) * scale` [S1, unofficial]. Create meshgrid `xx` (shape `(height, width)`) from `x_coords` and `yy` (shape `(height, width)`) from `y_coords` [S1, unofficial]. `directions = forward + xx[..., None] * right + yy[..., None] * vertical` [S1, unofficial]. Normalize `directions` along the direction vector axis to unit length [S1, unofficial].
4. **Initialize Ray State:** `positions = camera` broadcasted to `(height, width, 3)` [G]. `distances = zeros((height, width))` [G]. `hit_mask = False` [G]. `travel = zeros((height, width))` [G].
5. **Ray Marching Loop:** For `step` from 0 to `max_steps - 1`: Evaluate `d = sdf(positions)` [S1, unofficial]. If `d` is non-finite or has incorrect shape, raise `ValueError` [S1, unofficial]. `step_size = min(max(d, 0.0) * lipschitz, max_distance - distances)` [G]. Handle overflow in `step_size` calculation by ignoring it via `np.errstate(over="ignore")`, as it implies the step exceeds the far plane [S1, unofficial]. `positions = positions + step_size[..., None] * directions` [G]. `distances = distances + step_size` [G]. Update `hit_mask` where `d < epsilon` and not already hit [S1, unofficial]. If all rays are hit or `distances > max_distance`, break loop [S1, unofficial]. Check if `positions` contain non-finite values [S1, unofficial]. If so, raise `ValueError` [S1, unofficial].
6. **Construct Output:** `travel = distances` [S1, unofficial]. Reshape `travel` to `(height, width)` as `depths` [S1, unofficial]. Set non-hit rays to infinity [S1, unofficial]. Create `image` of zeros [S1, unofficial]. Set hit pixels to color `(180, 205, 230)` [S1, unofficial]. Return `image`, `hit_mask`, `depths` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def render_sdf(sdf, camera, target, up, width, height, fov_degrees, max_steps, epsilon, max_distance, lipschitz):
    # 1. Validate Inputs
    if not (isinstance(width, int) and width > 0 and isinstance(height, int) and height > 0 and isinstance(max_steps, int) and max_steps > 0):
        raise ValueError("width, height, max_steps must be positive integers")
    if not (np.isfinite(fov_degrees) and fov_degrees > 0 and fov_degrees < 180 and
            np.isfinite(epsilon) and epsilon > 0 and
            np.isfinite(max_distance) and max_distance > 0 and
            np.isfinite(lipschitz) and lipschitz > 0):
        raise ValueError("fov_degrees, epsilon, max_distance, lipschitz must be finite positive reals, fov < 180")
    if not callable(sdf):
        raise ValueError("sdf must be callable")
    if not (np.isfinite(camera).all() and camera.shape == (3,)):
        raise ValueError("camera must be a finite three-vector")
    if not (np.isfinite(target).all() and target.shape == (3,)):
        raise ValueError("target must be a finite three-vector")
    if not (np.isfinite(up).all() and up.shape == (3,) and np.isclose(np.linalg.norm(up), 1.0)):
        raise ValueError("up must be a normalized finite three-vector")

    # 2. Compute Camera Basis
    forward = target - camera
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    vertical = np.cross(right, forward)

    # 3. Compute Pixel Directions
    scale = np.tan(np.radians(fov_degrees) / 2.0)
    x_coords = (2.0 * (np.arange(width) + 0.5) / width - 1.0) * scale * width / height
    y_coords = (1.0 - 2.0 * (np.arange(height) + 0.5) / height) * scale
    xx, yy = np.meshgrid(x_coords, y_coords)
    directions = forward + xx[..., None] * right + yy[..., None] * vertical
    directions = directions / np.linalg.norm(directions, axis=-1, keepdims=True)

    # 4. Initialize Ray State
    positions = np.broadcast_to(camera, (height, width, 3)).copy()
    distances = np.zeros((height, width))
    hit_mask = np.zeros((height, width), dtype=bool)
    travel = np.zeros((height, width))

    # 5. Ray Marching Loop
    for step in range(max_steps):
        # Evaluate SDF
        d = sdf(positions)
        if not np.isfinite(d).all() or d.shape != (height, width):
            raise ValueError("SDF returned non-finite values or incorrect shape")

        # Check for hit
        current_hits = (d < epsilon) & (~hit_mask)
        hit_mask = hit_mask | current_hits

        # Check if all rays hit or exceeded max distance
        if hit_mask.all() or distances.max() > max_distance:
            break

        # Calculate step size (clamp d to 0 to prevent backward movement when inside SDF)
        with np.errstate(over='ignore'):
            step_size = np.minimum(np.maximum(d, 0.0) * lipschitz, max_distance - distances)
        
        # Update positions and distances
        positions = positions + step_size[..., None] * directions
        distances = distances + step_size

        # Check for non-finite positions
        if not np.isfinite(positions).all():
            raise ValueError("Sample points became non-finite during marching")

    # 6. Construct Output
    travel = distances
    depths = travel.copy()
    depths[~hit_mask] = np.inf
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[hit_mask] = [180, 205, 230]
    return image, hit_mask, depths
```

**Pitfalls:**
- If the SDF returns non-finite values or incorrect shape, a `ValueError` is raised [S1, unofficial].
- If sample points become non-finite during marching, a `ValueError` is raised [S1, unofficial].
- Overflow in step calculation is ignored via `np.errstate(over="ignore")`, as it implies the step exceeds the far plane [S1, unofficial].

## Operating characteristics
Time and memory complexity, measured performance, and scaling are Not given in the sources.

## Background
Documented in the `polygoku/implicit-sdf-modeling` repository [S1, unofficial].

## Sources
[S1] polygoku/implicit-sdf-modeling, https://github.com/polygoku/implicit-sdf-modeling, fetched 2026-11-03 (unofficial)
