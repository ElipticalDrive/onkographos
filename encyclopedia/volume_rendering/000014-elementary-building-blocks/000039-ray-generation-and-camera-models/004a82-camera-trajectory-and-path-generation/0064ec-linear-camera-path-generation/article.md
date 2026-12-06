# Linear Camera Path Generation
Also called: Camera Translation Methods

## Overview
Linear Camera Path Generation creates a sequence of camera poses along a straight line segment between a start and end position, maintaining a fixed look-at point [S1, unofficial]. It is distinguished from sibling methods like [B-Spline Camera Path Interpolation](11453-b-spline-camera-path-interpolation.md) by its lack of curvature and from [Arcball Camera](1639-arcball-camera.md) by its restriction to translational motion only [G].

## How it works
**Inputs and Outputs**
*   **Inputs**: `start_pos` (3D vector), `end_pos` (3D vector), `look_at` (3D vector), `num_views` (integer, default 30), `width` (integer, default 1280), `height` (integer, default 720), `fx` (float, default 960.0), `fy` (float, default 960.0) [S1, unofficial].
*   **Outputs**: A list of `PinholeCamera` objects containing updated extrinsic and intrinsic parameters [S1, unofficial].

**Data Structures**
*   `PinholeCamera`: Stores position $\mathbf{p}$, look-at point $\mathbf{l}$, and intrinsics $f_x, f_y, w, h$ [S1, unofficial].
*   The path is represented as a list of these objects [S1, unofficial].

**Parameters**
*   `start_pos`: Starting 3D coordinate.
*   `end_pos`: Ending 3D coordinate.
*   `look_at`: Fixed focal point in 3D space.
*   `num_views`: Number of intermediate poses to generate. Default: 30 [S1, unofficial].
*   `width`: Image width in pixels. Default: 1280 [S1, unofficial].
*   `height`: Image height in pixels. Default: 720 [S1, unofficial].
*   `fx`: Focal length in pixels (x). Default: 960.0 [S1, unofficial].
*   `fy`: Focal length in pixels (y). Default: 960.0 [S1, unofficial].

**Algorithm**
1.  Compute the interpolation parameter $t = \frac{i}{\text{num\_views} - 1}$ if $\text{num\_views} > 1$, else $t=0$ [S1, unofficial].
2.  Compute the camera position $\mathbf{p}_i = \text{start\_pos} + (\text{end\_pos} - \text{start\_pos}) \cdot t$ [S1, unofficial].
3.  Construct a camera with position $\mathbf{p}_i$, fixed look-at point $\text{look\_at}$, and specified intrinsics [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_linear_path(start_pos, end_pos, look_at, num_views=30, 
                         width=1280, height=720, fx=960.0, fy=960.0):
    """Generate a list of PinholeCamera objects along a linear path."""
    cameras = []
    for i in range(num_views):
        t = i / (num_views - 1) if num_views > 1 else 0.0
        pos = start_pos + (end_pos - start_pos) * t
        cam = PinholeCamera(position=pos, look_at=look_at, 
                            width=width, height=height, fx=fx, fy=fy)
        cameras.append(cam)
    return cameras

class PinholeCamera:
    def __init__(self, position, look_at, width, height, fx, fy):
        self.position = np.array(position, dtype=float)
        self.look_at = np.array(look_at, dtype=float)
        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy
        self._compute_orientation()

    def _compute_orientation(self):
        # [G] Standard look-at matrix construction
        forward = self.look_at - self.position
        forward = forward / np.linalg.norm(forward)
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        self.R = np.column_stack((right, up, -forward))

    def get_extrinsic_matrix(self):
        """Returns 4x4 extrinsic matrix [R|t; 0|1]"""
        M = np.eye(4)
        M[:3, :3] = self.R
        M[:3, 3] = self.position
        return M
```

**Edge Cases and Pitfalls**
*   **Zero Distance**: If `start_pos` equals `end_pos`, the direction vector is zero, keeping the position constant at `start_pos` [G].
*   **Single View**: If `num_views` is 1, $t$ is forced to 0 to avoid division by zero, resulting in a single camera at `start_pos` [S1, unofficial].
*   **Precision**: Floating-point interpolation errors are negligible for typical volume rendering resolutions but may accumulate in extremely long paths [G].

### Iterative Movement
`iter_move()` iteratively changes the location of the camera keeping the focus fixed, providing iteration over a series of changes [S2, S3].

### Single Position Set
`set_position()` updates the camera location in-place while keeping the focus fixed [S3].

## Operating characteristics
Not given in the sources.

## Background
The method originates from the `yt` project's volume rendering visualization tools, specifically the `Camera` class which provides translation-related methods like `set_position` and `iter_move` [S2, S3]. It is also implemented in the `GaussianScan-Recon` repository for generating camera poses from 3D points [S1, unofficial]. The approach is a standard technique in computer graphics for generating linear camera trajectories [G].

## Sources
[S1] Laityperfect7/GaussianScan-Recon, https://github.com/Laityperfect7/GaussianScan-Recon, fetched 2026-10-27 (unofficial)
[S2] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S3] https://yt-project.org/docs/dev/visualizing/volume_rendering.html#volume-rendering-components, https://yt-project.org/docs/dev/visualizing/volume_rendering.html, fetched 2026-10-29
