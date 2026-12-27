# Ellipsoid Ray Tracing with Spherical Harmonics

Also called: Ellipsoid Ray Tracing, Ray-traced 3D Gaussian Splatting

## Overview
This method renders 3D Gaussian splats as exact ellipsoids by tracing rays through a grid acceleration structure, computing the closest intersection and evaluating color via Spherical Harmonics (SH) [S1, unofficial]. It computes backward pass gradients for optimization [S1, unofficial].

## How it works
**Inputs:**
- Camera position (`campos`), view direction parameters (`tan_fovx`, `tan_fovy`), image dimensions (`width`, `height`) [S1, unofficial].
- Scene data: Ellipsoid centers (`ellipsoidCenters`), scales (`scales`), rotations (`rotations`), SH coefficients (`shs`), and opacity (`opacity`) [S1, unofficial].
- Grid structure: A 3D grid defined by `gridMin`, `cellsPerAxis`, and `cellSize`, containing `GridCell` structs [S1, unofficial].
- Parameters: `scale_modifier` (multiplier for radii), `max_coeffs` (number of SH coefficients, typically 16 for degree 3) [S1, unofficial].

**Outputs:**
- Rendered color buffer (`out_color`) [S1, unofficial].
- Radii/Hit information (`radii`) [S1, unofficial].
- Clamping status (`clamped`) for backward pass [S1, unofficial].

**Data Structures:**
- `GridCell<64>`: A struct containing an array `point_idx[64]` of ellipsoid indices and an integer `pointCount` [S1, unofficial]. Stored as a linear array in device memory [S1, unofficial].
- `float3`: 3-component float vector [S1, unofficial].
- `float4`: 4-component float vector (used for quaternion rotation) [S1, unofficial].

**Constants:**
- `SH_C0 = 0.28209479177387814f` [S1, unofficial]
- `SH_C1 = 0.4886025119029199f` [S1, unofficial]
- `SH_C2[] = {1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f, -1.0925484305920792f, 0.5462742152960396f}` [S1, unofficial]
- `SH_C3[] = {-0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f, 0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f, -0.5900435899266435f}` [S1, unofficial]

**Steps:**

1.  **Initialize Pixel Thread:** Calculate pixel coordinates $(x, y)$ from block/thread indices [S1, unofficial]. If $(x, y)$ is out of bounds, return [S1, unofficial].
2.  **Compute Ray Direction:** Calculate the normalized view direction from the camera center through the pixel center:
    $$ u = \left( \frac{2.0(x + 0.5)}{\text{width}} - 1.0 \right) \tan(\text{fov}_x) $$
    $$ v = \left( 1.0 - \frac{2.0(y + 0.5)}{\text{height}} \right) \tan(\text{fov}_y) $$
    $$ \text{rayDir} = \text{normalize}(u, v, 1.0) $$ [S1, unofficial]
3.  **Compute Grid Entry/Exit Distances:** Calculate $t_{\text{min}}$ and $t_{\text{max}}$ for the grid boundaries along the ray [S1, unofficial].
    $$ t_{\text{min}} = \frac{\text{gridMin} - \text{cam\_pos}}{\text{rayDir}} $$
    $$ t_{\text{max}} = \frac{(\text{gridMin} + \text{cellsPerAxis} \times \text{cellSize}) - \text{cam\_pos}}{\text{rayDir}} $$
    $$ t_{\text{enter}} = \min(t_{\text{min}}, t_{\text{max}}) $$
    $$ t_{\text{exit}} = \max(t_{\text{min}}, t_{\text{max}}) $$
    $$ t_{\text{start}} = \max(0.0, \max(t_{\text{enter}}.x, \max(t_{\text{enter}}.y, t_{\text{enter}}.z))) $$
    $$ t_{\text{end}} = \min(t_{\text{exit}}.x, \min(t_{\text{exit}}.y, t_{\text{exit}}.z)) $$ [S1, unofficial]
    If $t_{\text{start}} \ge t_{\text{end}}$, the ray does not intersect the grid volume. Return immediately [S1, unofficial].
4.  **Initialize Traversal State:** Set `hit_distance` to `FLT_MAX` and `hit_index` to `-1` [S1, unofficial]. Compute step direction ($1$ or $-1$) based on `rayDir` sign [S1, unofficial]. Compute initial grid index from camera position and $t_{\text{start}}$ [S1, unofficial]. Compute next boundary positions and delta $T$ values for traversal [S1, unofficial].
5.  **Grid Traversal Loop:** While inside grid bounds and $t_{\text{start}} < t_{\text{end}}$:
    a) Get current cell [S1, unofficial].
    b) For each point in cell, check ellipsoid intersection [S1, unofficial].
    c) If intersected and closer than current hit, update hit [S1, unofficial].
    d) Advance to next grid cell along the axis with smallest $t_{\text{next}}$ [S1, unofficial]. Update $t_{\text{start}}$, `gridIndex`, and $t_{\text{next}}$ for the new cell [S1, unofficial].
6.  **Ellipsoid Intersection Test:** For each ellipsoid in the cell, compute $t_{\text{near}}$ using `rayIntersectsEllipsoid(cam_pos, rayDir, center, radii, t_near)` [S1, unofficial]. If true and $t_{\text{near}} < t_{\text{minHit}}$, update $t_{\text{minHit}}$ and `hitEllipsoidIdx` [S1, unofficial].
7.  **Color Computation:** If `hitEllipsoidIdx` $\ge 0$:
    a) Calculate inverse rotation: `inverseRotation = make_float4(-rotation.x, -rotation.y, -rotation.z, rotation.w)` [S1, unofficial].
    b) Rotate ray direction: `rotated_dir = applyRotation(rayDir, inverseRotation)` [S1, unofficial].
    c) Compute modified camera position: `modified_campos = ellipsoidCenters[hitEllipsoidIdx] - rotated_dir` [S1, unofficial].
    d) Call `computeColorFromSH(hitEllipsoidIdx, sh_deg, max_coeffs, ellipsoidCenters, modified_campos, shs, clamped)` [S1, unofficial].
8.  **Color Clamping:** Add offset $(0.5, 0.5, 0.5)$ to result [S1, unofficial]. Track clamping status:
    $$ \text{clamped}[3 \times \text{idx} + 0] = (\text{result}.x < 0) $$
    $$ \text{clamped}[3 \times \text{idx} + 1] = (\text{result}.y < 0) $$
    $$ \text{clamped}[3 \times \text{idx} + 2] = (\text{result}.z < 0) $$ [S1, unofficial]
    Return $\max(\text{result}, (0.0, 0.0, 0.0))$ [S1, unofficial].
9.  **Backward Pass Gradient for SH:** Compute $dL_{dRGB}$ from $dL_{d\text{color}}$ [S1, unofficial]. Apply clamping mask:
    $$ dL_{dRGB}.x \ *= \ \text{clamped}[3 \times \text{idx} + 0] ? 0 : 1 $$
    (Similarly for y and z) [S1, unofficial]. Compute gradients w.r.t. SH coefficients ($dL_{dsh}$) using precomputed derivatives ($dRGBdsh0 \dots dRGBdsh15$) [S1, unofficial].
10. **Backward Pass Gradient for Direction:** Compute $dRGBdx, dRGBdy, dRGBdz$ by summing contributions from all SH terms [S1, unofficial]. Compute $dL_{ddir} = (\text{dot}(dRGBdx, dL_{dRGB}), \text{dot}(dRGBdy, dL_{dRGB}), \text{dot}(dRGBdz, dL_{dRGB}))$ [S1, unofficial].
11. **Backward Pass Gradient for Covariance:** Recompute rotation matrix from quaternion ($q=\text{rot}$) [S1, unofficial]. Compute partial derivatives of covariance matrix elements w.r.t. scale and rotation [S1, unofficial]. Multiply by $dL_{dcov3Ds}$ to get $dL_{dscales}$ and $dL_{drots}$ [S1, unofficial].

**SH Evaluation Formulas:**
Let $x, y, z$ be components of the normalized direction vector [S1, unofficial].
- **Degree 0:** $\text{result} = \text{SH\_C0} \times sh[0]$ [S1, unofficial]
- **Degree 1:** $\text{result} = \text{result} - \text{SH\_C1} \times y \times sh[1] + \text{SH\_C1} \times z \times sh[2] - \text{SH\_C1} \times x \times sh[3]$ [S1, unofficial]
- **Degree 2:** $\text{result} = \text{result} + \text{SH\_C2}[0] \times xy \times sh[4] + \text{SH\_C2}[1] \times yz \times sh[5] + \text{SH\_C2}[2] \times (2.0 \times zz - xx - yy) \times sh[6] + \text{SH\_C2}[3] \times xz \times sh[7] + \text{SH\_C2}[4] \times (xx - yy) \times sh[8]$ [S1, unofficial]
  Where $xx=x^2, yy=y^2, zz=z^2, xy=x \times y, yz=y \times z, xz=x \times z$ [S1, unofficial].
- **Degree 3:** $\text{result} = \text{result} + \text{SH\_C3}[0] \times y \times (3.0 \times xx - yy) \times sh[9] + \text{SH\_C3}[1] \times xy \times z \times sh[10] + \text{SH\_C3}[2] \times y \times (4.0 \times zz - xx - yy) \times sh[11] + \text{SH\_C3}[3] \times z \times (2.0 \times zz - 3.0 \times xx - 3.0 \times yy) \times sh[12] + \text{SH\_C3}[4] \times x \times (4.0 \times zz - xx - yy) \times sh[13] + \text{SH\_C3}[5] \times z \times (xx - yy) \times sh[14] + \text{SH\_C3}[6] \times x \times (xx - 3.0 \times yy) \times sh[15]$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants from source [S1, unofficial]
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
SH_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435]

def normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/mag, v[1]/mag, v[2]/mag)

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def apply_rotation(v, q):
    qx, qy, qz, qw = q
    tx = 2 * (qy * v[2] - qz * v[1])
    ty = 2 * (qz * v[0] - qx * v[2])
    tz = 2 * (qx * v[1] - qy * v[0])
    return (
        v[0] + qw * tx + qy * tz - qz * ty,
        v[1] + qw * ty + qz * tx - qx * tz,
        v[2] + qw * tz + qx * ty - qy * tx
    )

def ray_intersects_ellipsoid(cam_pos, ray_dir, center, radii):
    px, py, pz = cam_pos[0]-center[0], cam_pos[1]-center[1], cam_pos[2]-center[2]
    dx, dy, dz = ray_dir
    rx, ry, rz = radii
    inv_rx2, inv_ry2, inv_rz2 = 1.0/(rx*rx), 1.0/(ry*ry), 1.0/(rz*rz)
    a = dx*dx*inv_rx2 + dy*dy*inv_ry2 + dz*dz*inv_rz2
    b = 2 * (px*dx*inv_rx2 + py*dy*inv_ry2 + pz*dz*inv_rz2)
    c = px*px*inv_rx2 + py*py*inv_ry2 + pz*pz*inv_rz2 - 1.0
    disc = b*b - 4*a*c
    if disc < 0: return None
    sqrt_disc = math.sqrt(disc)
    t1 = (-b - sqrt_disc) / (2*a)
    t2 = (-b + sqrt_disc) / (2*a)
    if t1 > 0: return t1
    elif t2 > 0: return t2
    else: return None

def render_pixel(x, y, width, height, tan_fovx, tan_fovy, cam_pos, grid_min, grid_max, cells_per_axis, cell_size, grid_cells, ellipsoids, scale_modifier, max_coeffs, shs):
    if x < 0 or x >= width or y < 0 or y >= height:
        return None, None

    u = (2.0 * (x + 0.5) / width - 1.0) * tan_fovx
    v = (1.0 - 2.0 * (y + 0.5) / height) * tan_fovy
    ray_dir = normalize((u, v, 1.0))

    t_min = ((grid_min[0]-cam_pos[0])/ray_dir[0], (grid_min[1]-cam_pos[1])/ray_dir[1], (grid_min[2]-cam_pos[2])/ray_dir[2])
    t_max = ((grid_max[0]-cam_pos[0])/ray_dir[0], (grid_max[1]-cam_pos[1])/ray_dir[1], (grid_max[2]-cam_pos[2])/ray_dir[2])
    t_enter = (min(t_min[0], t_max[0]), min(t_min[1], t_max[1]), min(t_min[2], t_max[2]))
    t_exit = (max(t_min[0], t_max[0]), max(t_min[1], t_max[1]), max(t_min[2], t_max[2]))
    t_start = max(0.0, max(t_enter[0], max(t_enter[1], t_enter[2])))
    t_end = min(t_exit[0], min(t_exit[1], t_exit[2]))
    if t_start >= t_end:
        return None, None

    hit_dist = float('inf')
    hit_idx = -1

    step_dir = (1 if ray_dir[0] >= 0 else -1, 1 if ray_dir[1] >= 0 else -1, 1 if ray_dir[2] >= 0 else -1)
    inv_ray_dir = (1.0/ray_dir[0], 1.0/ray_dir[1], 1.0/ray_dir[2])
    delta_t = (abs(inv_ray_dir[0] * cell_size[0]), abs(inv_ray_dir[1] * cell_size[1]), abs(inv_ray_dir[2] * cell_size[2]))

    grid_idx = (
        int((cam_pos[0] - grid_min[0]) / cell_size[0]),
        int((cam_pos[1] - grid_min[1]) / cell_size[1]),
        int((cam_pos[2] - grid_min[2]) / cell_size[2])
    )
    grid_idx = (
        grid_idx[0] + step_dir[0] * int(t_start * inv_ray_dir[0] / cell_size[0]),
        grid_idx[1] + step_dir[1] * int(t_start * inv_ray_dir[1] / cell_size[1]),
        grid_idx[2] + step_dir[2] * int(t_start * inv_ray_dir[2] / cell_size[2])
    )

    t_next = (
        ((grid_idx[0] + (0 if step_dir[0] > 0 else -1)) * cell_size[0] + grid_min[0] - cam_pos[0]) * inv_ray_dir[0],
        ((grid_idx[1] + (0 if step_dir[1] > 0 else -1)) * cell_size[1] + grid_min[1] - cam_pos[1]) * inv_ray_dir[1],
        ((grid_idx[2] + (0 if step_dir[2] > 0 else -1)) * cell_size[2] + grid_min[2] - cam_pos[2]) * inv_ray_dir[2]
    )

    while 0 <= grid_idx[0] < cells_per_axis[0] and 0 <= grid_idx[1] < cells_per_axis[1] and 0 <= grid_idx[2] < cells_per_axis[2] and t_start < t_end:
        cell = grid_cells[grid_idx[0] * cells_per_axis[1] * cells_per_axis[2] + grid_idx[1] * cells_per_axis[2] + grid_idx[2]]
        for i in range(cell.pointCount):
            idx = cell.point_idx[i]
            ell = ellipsoids[idx]
            radii = (ell.scales[0] * scale_modifier, ell.scales[1] * scale_modifier, ell.scales[2] * scale_modifier)
            t_near = ray_intersects_ellipsoid(cam_pos, ray_dir, ell.center, radii)
            if t_near is not None and t_near < hit_dist:
                hit_dist = t_near
                hit_idx = idx

        axis = 0
        if t_next[1] < t_next[axis]: axis = 1
        if t_next[2] < t_next[axis]: axis = 2
        t_start = t_next[axis]
        grid_idx = (grid_idx[0] + (1 if axis == 0 else 0), grid_idx[1] + (1 if axis == 1 else 0), grid_idx[2] + (1 if axis == 2 else 0))
        t_next = (
            t_next[0] + (delta_t[0] if axis == 0 else 0),
            t_next[1] + (delta_t[1] if axis == 1 else 0),
            t_next[2] + (delta_t[2] if axis == 2 else 0)
        )

    if hit_idx >= 0:
        ell = ellipsoids[hit_idx]
        rot = ell.rotation
        inv_rot = (-rot[0], -rot[1], -rot[2], rot[3])
        rotated_dir = apply_rotation(ray_dir, inv_rot)
        modified_campos = rotated_dir

        coeffs = shs[hit_idx * max_coeffs : (hit_idx+1) * max_coeffs]
        x, y, z = modified_campos
        result = SH_C0 * coeffs[0]
        if max_coeffs > 3:
            result += -SH_C1 * y * coeffs[1] + SH_C1 * z * coeffs[2] - SH_C1 * x * coeffs[3]
        if max_coeffs > 8:
            xx, yy, zz = x*x, y*y, z*z
            xy, yz, xz = x*y, y*z, x*z
            result += SH_C2[0] * xy * coeffs[4] + SH_C2[1] * yz * coeffs[5] + SH_C2[2] * (2.0*zz - xx - yy) * coeffs[6] + SH_C2[3] * xz * coeffs[7] + SH_C2[4] * (xx - yy) * coeffs[8]
        if max_coeffs > 15:
            xx, yy, zz = x*x, y*y, z*z
            xy, yz, xz = x*y, y*z, x*z
            result += SH_C3[0] * y * (3.0*xx - yy) * coeffs[9] + SH_C3[1] * xy * z * coeffs[10] + SH_C3[2] * y * (4.0*zz - xx - yy) * coeffs[11] + SH_C3[3] * z * (2.0*zz - 3.0*xx - 3.0*yy) * coeffs[12] + SH_C3[4] * x * (4.0*zz - xx - yy) * coeffs[13] + SH_C3[5] * z * (xx - yy) * coeffs[14] + SH_C3[6] * x * (xx - 3.0*yy) * coeffs[15]
            
        clamped = (result[0] < 0, result[1] < 0, result[2] < 0)
        result = (max(result[0], 0.0), max(result[1], 0.0), max(result[2], 0.0))
        return result, clamped
    return None, None
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Perspective-correct, handles occlusion naturally, no depth sorting required [S1, unofficial].
- **Limitations:** Slower than rasterization, sensitive to grid resolution, requires efficient grid traversal implementation [S1, unofficial].

## Background
Originated from the GRAPHDECO research group at Inria (2023) as part of the 3D Gaussian Splatting project, this method provides a ray-traced alternative to the rasterized rendering pipeline [S1, unofficial]. It is used in research contexts requiring high-fidelity, perspective-correct rendering of 3D Gaussians [S1, unofficial].

## Sources
[S1] yeneride/gsplat_raytracer, https://github.com/yeneride/gsplat_raytracer, fetched 2026-11-03 (unofficial)
