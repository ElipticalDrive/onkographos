# Lazy Camera Matrix Update

Also called: Dirty Flag Matrix Recomputation, View/Projection Matrix Caching

## Overview
This method computes view and projection matrices only when the underlying camera state changes, using boolean "dirty" flags to avoid redundant matrix multiplications [S1, unofficial]. It decouples camera input processing from matrix generation, ensuring that expensive linear algebra operations are skipped during static scenes or rapid input polling where the camera pose remains unchanged [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Camera position $\mathbf{p}$, orientation (elevation $\theta$, azimuth $\phi$), viewport dimensions (width, height), field of view (`fov`), aspect ratio, and near/far clipping planes ($z_{\text{near}}, z_{\text{far}}$) [S1, unofficial].
- **Outputs:** View matrix $V$, Projection matrix $P$, and View-Projection matrix $VP = P \cdot V$ [S1, unofficial].

**Data Structures:**
- `view_dirty`: Boolean flag tracking view matrix staleness [S1, unofficial].
- `projection_dirty`: Boolean flag tracking projection matrix staleness [S1, unofficial].
- `lastViewProjMatrix`: A 16-element array storing the previous view-projection matrix for change detection [S2, unofficial].
- `needsWorkerUpdate`: Boolean flag indicating if a worker thread requires a resync [S2, unofficial].

**Numbered Steps:**
1. Track `view_dirty` and `projection_dirty` boolean flags, initialized to `true` [S1, unofficial].
2. On camera position or orientation change, set `view_dirty = true` [S1, unofficial].
3. On viewport resize, set `projection_dirty = true` [S1, unofficial].
4. When the view or projection matrix is requested, check the flags [S1, unofficial].
5. If `projection_dirty` is true, compute $P = \text{perspective}(\text{fov}, \text{aspect\_ratio}, z_{\text{near}}, z_{\text{far}})$ and clear the flag [S1, unofficial].
6. If `view_dirty` is true, compute $V = R(\text{elevation}, \text{azimuth}) \cdot T(-\mathbf{p})$ and clear the flag [S1, unofficial].
7. Compute $VP = P \cdot V$ [S1, unofficial].

**Formulas:**
The view matrix is constructed as:
$$ V = R(\text{elevation}, \text{azimuth}) \cdot T(-\mathbf{p}) $$
where $R$ is the rotation matrix derived from spherical coordinates and $T$ is the translation by the negative camera position [S1, unofficial].

**Parameters:**
- `max_elevation`: $85.0$. Hard clamp limit for camera pitch to prevent gimbal lock or inversion [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Azimuth Normalization:** The `fmodf` function can return negative azimuth values. If `azimuth_deg < 0.0f`, add $360.0f$ to keep the value in the range $[0, 360)$ [S1, unofficial].
- **Precision:** Floating-point comparisons for dirty flags use exact boolean logic, but change detection in worker contexts requires a tolerance threshold of $0.01$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def perspective_matrix(fov, aspect, z_near, z_far):
    f = 1.0 / math.tan(fov * 0.5)
    return [f/aspect, 0, 0, 0,
            0, f, 0, 0,
            0, 0, (z_far+z_near)/(z_near-z_far), -1,
            0, 0, (2*z_far*z_near)/(z_near-z_far), 0]

def rotation_matrix(elev, az):
    ce, se = math.cos(elev), math.sin(elev)
    ca, sa = math.cos(az), math.sin(az)
    return [ca, 0, -sa, 0,
            se*sa, ce, ce*sa, 0,
            ce*sa, -se, ce*ca, 0,
            0, 0, 0, 1]

def translation_matrix(t):
    return [1, 0, 0, t[0],
            0, 1, 0, t[1],
            0, 0, 1, t[2],
            0, 0, 0, 1]

def multiply_matrices(A, B):
    C = [0.0]*16
    for i in range(4):
        for j in range(4):
            idx = i*4 + j
            C[idx] = A[idx]*B[0] + A[idx+4]*B[1] + A[idx+8]*B[2] + A[idx+12]*B[3]
    return C

class LazyCamera:
    def __init__(self, fov, aspect_ratio, z_near, z_far):
        self.fov = fov
        self.aspect_ratio = aspect_ratio
        self.z_near = z_near
        self.z_far = z_far
        self.position = [0.0, 0.0, 0.0]
        self.elevation = 0.0
        self.azimuth = 0.0
        self.view_dirty = True
        self.projection_dirty = True
        self.last_view_proj = None
        self.needs_worker_update = False
        self.is_worker_sorting = False
        self.view = None
        self.projection = None
        self.view_proj = None

    def set_position(self, pos):
        self.position = pos
        self.view_dirty = True

    def set_orientation(self, elevation, azimuth):
        clamped_elevation = max(-85.0, min(85.0, elevation))
        self.elevation = clamped_elevation
        normalized_azimuth = azimuth % 360.0
        if normalized_azimuth < 0.0:
            normalized_azimuth += 360.0
        self.azimuth = normalized_azimuth
        self.view_dirty = True

    def set_viewport(self, width, height):
        self.aspect_ratio = width / height
        self.projection_dirty = True

    def get_matrices(self):
        if self.projection_dirty:
            self.projection = perspective_matrix(self.fov, self.aspect_ratio, self.z_near, self.z_far)
            self.projection_dirty = False
        if self.view_dirty:
            R = rotation_matrix(self.elevation, self.azimuth)
            T = translation_matrix([-self.position[0], -self.position[1], -self.position[2]])
            self.view = multiply_matrices(R, T)
            self.view_dirty = False
        self.view_proj = multiply_matrices(self.projection, self.view)

        if self.last_view_proj is not None:
            dot = (self.last_view_proj[2] * self.view_proj[2] +
                   self.last_view_proj[6] * self.view_proj[6] +
                   self.last_view_proj[10] * self.view_proj[10])
            if abs(dot - 1.0) > 0.01:
                self.needs_worker_update = True
                self.last_view_proj = list(self.view_proj)
        return self.view, self.projection, self.view_proj

    def process_worker_update(self):
        if self.needs_worker_update and not self.is_worker_sorting:
            self.needs_worker_update = False
            self.is_worker_sorting = True
            # Post message to worker with viewMatrix, maxGaussians, sortingAlgorithm
```

## Subtopics

### View-Projection Matrix Change Detection
This variant extends the lazy update mechanism to detect changes in the view-projection matrix by computing the dot product of specific indices (2, 6, 10) of the last and current matrices [S2, unofficial]. If $|\text{dot} - 1| > 0.01$, it sets `needsWorkerUpdate = true` and copies the current matrix to `lastViewProjMatrix` [S2, unofficial]. If `needsWorkerUpdate` is true and `isWorkerSorting` is false, it clears the update flag, sets `isWorkerSorting = true`, and posts a message to a worker thread containing the view matrix, `maxGaussians`, and `sortingAlgorithm` [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ for matrix retrieval when flags are clear; $O(1)$ for matrix computation when flags are set. The cost is amortized over frames where the camera is static [S1, unofficial].
- **Memory Complexity:** $O(1)$ additional storage for flags and the last matrix state [S2, unofficial].
- **Strengths:** Eliminates redundant matrix multiplications during static scenes or rapid input polling. Reduces CPU load in the main thread [S1, unofficial].
- **Limitations:** Does not handle dynamic scene changes unless the camera also moves. Relies on exact boolean flags for main-thread updates and a tolerance threshold for worker synchronization [S1, S2, unofficial].
- **When to use:** Ideal for real-time rendering engines where camera movement is intermittent or where the main thread is bottlenecked by matrix math [S1, unofficial].

## Background
The lazy update pattern is a standard optimization in interactive 3D rendering to decouple input polling from expensive linear algebra operations [S1, unofficial]. It is implemented in WebGL-based 3D Gaussian Splatting pipelines to manage high-frequency camera updates without stalling the main thread [S2, unofficial].

## Sources
[S1] jshrake/lexov, https://github.com/jshrake/lexov, fetched 2026-10-27 (unofficial)
[S2] kishimisu/Gaussian-Splatting-WebGL, https://github.com/kishimisu/Gaussian-Splatting-WebGL, fetched 2026-11-04 (unofficial)
