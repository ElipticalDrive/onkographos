# Trapezoid-based Radiance Integration in Box Coordinates

Also called: Analytic Integration, Analytic Integration of Unoccluded Single Scattering in Box-Shaped Medium, Integration of Unoccluded Radiance, Trapezoid Segment Integration, Unoccluded Single Scattering Integration

## Overview
This method computes the exact integral of unoccluded single-scattering radiance for a homogeneous medium confined within a rectilinear box, using directional or collimated light [S1]. It differs from standard ray marching by decomposing the intersection of the light-view plane with the box into trapezoid segments, allowing the transmittance integral to be solved analytically in a single pass per segment [S1]. Unlike [Analytic Transmittance Integration](5116-analytic-transmittance-integration.md) which handles general analytic forms, this method specifically exploits the linear geometry of box faces and the collimated nature of the light to reduce the integration domain to a skewed 2D plane [S1].

## How it works
**Inputs:**
*   Camera origin $\mathbf{p}_o$ and direction $\omega_o$ [S1].
*   Light origin $\mathbf{p}_{light}$ and direction $\omega_i$ (collimated/directional) [S1].
*   Box geometry defined by transformation matrix $B_{3\times4}$ (orientation, scale, translation) and bounds $[-1, 1]^3$ in box coordinates [S1].
*   Extinction coefficient $\sigma_t$ (constant within the box) [S1].

**Outputs:**
*   Integrated unoccluded transmittance contribution $T_{total}$ [S1].

**Data Structures:**
*   Box Coordinates: A 3D space where the box is axis-aligned with bounds $[-1, 1]$ [S1].
*   Skewed Coordinate System: Defined by axes corresponding to the camera ray direction and light ray direction, with the origin at the camera position [S1].

**Parameters:**
*   Light Source Type: Directional light or collimated light source masked by a gobo [S1].
*   Medium Geometry: Rectilinear box-shaped medium [S1].
*   Box transformation matrix $B_{3\times4}$: Expresses the orientation, scale, and translation of the box medium to transform world coordinates to box coordinates [S1].

**Algorithm Steps:**

1.  **Coordinate Transformation:**
    Transform the camera origin, light origin, and light direction into box coordinates using $B_{3\times4}$ [S1].
    *   Camera origin in box coords: $\tilde{\mathbf{p}}_o = B_{3\times4} [\mathbf{p}_o, 1]^T$ [S1].
    *   Light direction in box coords (non-normalized): $\tilde{\omega}_i = B_{3\times4} [\omega_i, 0]^T$ [S1].
    *   Camera direction in box coords: $\tilde{\omega}_o = B_{3\times4} [\omega_o, 0]^T$ [S1].

2.  **Intersection and Bounds:**
    *   If the camera origin $\tilde{\mathbf{p}}_o$ is outside the box, move it to the first intersection point with the box, or assign 0 contribution if the ray does not intersect [S1].
    *   Compute the light ray exit point $\tilde{\mathbf{p}}_L$ and distance $d_L$:
        $$ d_L = \text{IntersectBox}(\tilde{\mathbf{p}}_o, \tilde{\omega}_i) $$
        $$ \tilde{\mathbf{p}}_L = \tilde{\mathbf{p}}_o + d_L \tilde{\omega}_i \quad \text{[S1, Eq. 4]} $$
    *   Compute the camera ray exit point $\tilde{\mathbf{p}}_C$ and distance $t_C$:
        $$ t_C = \text{IntersectBox}(\tilde{\mathbf{p}}_o, -\tilde{\omega}_o) $$
        $$ \tilde{\mathbf{p}}_C = \tilde{\mathbf{p}}_o - t_C \tilde{\omega}_o \quad \text{[S1, Eq. 5]} $$
    *   If the camera ray does not intersect the box, return 0 [S1].

3.  **Face Vector Computation:**
    Compute face vectors perpendicular to the box axes ($x, y, z$) and the light-view plane. These vectors define the traversal directions along the box edges [S1].
    *   Determine the direction of progress towards the camera ray exit point $\tilde{\mathbf{p}}_C$ [S1].
    *   If the light plane is parallel to the camera ray direction, skip traversal and compute the integral directly [S1].
    *   If the vector connecting two points is parallel to the light plane ($|v| < \epsilon$), select the direction along the camera ray instead of the face vector [S1].
    *   The final face vector is determined by multiplying the value representing the direction of progress by the candidate vector [S1].

4.  **Trapezoid Segment Integration Loop:**
    Iterate up to 3 times (maximum number of edges in a box section) [S1]. In each iteration $k$:
    
    a. **Find Next Corner:**
       *   Calculate progress along the current edge.
       *   Clamp progress to prevent overstepping the camera ray exit point:
           $$ t_{cut} = \min(1, g_{progress}(\tilde{\mathbf{p}}_C - \tilde{\mathbf{p}}, \tilde{\mathbf{w}})) $$
           where $\tilde{\mathbf{p}}$ is the current position and $\tilde{\mathbf{w}}$ is the current traversal direction.
       *   Compute the end point on the edge:
           $$ \tilde{\mathbf{p}}_{edge} = \tilde{\mathbf{p}} + t_{cut} \tilde{\mathbf{w}} $$
    
    b. **Compute Segment Geometry:**
       *   Compute the projected distance along the camera ray for the edge end point:
           $$ t_{C,E} = g_{progress}(\tilde{\mathbf{p}}_{edge} - \tilde{\mathbf{p}}_o, -\tilde{\omega}_o) $$
       *   Compute the final point on the camera ray:
           $$ \tilde{\mathbf{p}}_{cam} \leftarrow \tilde{\mathbf{p}}_o - t_{C,E} \tilde{\omega}_o $$
       *   Compute the distance from the camera ray to the edge:
           $$ d_{E,E} \leftarrow (\tilde{\mathbf{p}}_{edge} - \tilde{\mathbf{p}}_{cam}) \cdot \tilde{\omega}_{i,s2} $$
           where $\tilde{\omega}_{i,s2}$ is the corrected incident light vector [S1].
       *   Let $t_{C,S}$ and $d_{E,S}$ be the camera ray distance and edge distance at the start of the segment [S1].
    
    c. **Analytic Integration:**
       *   Compute the trapezoid domain slope:
           $$ c = 1 + \frac{d_{E,E} - d_{E,S}}{t_{C,E} - t_{C,S}} $$
       *   Compute the integral over transmittance for this trapezoid segment:
           $$ \mathcal{I}_{\text{trapezoid}} = e^{-(t_{C,S}+d_{E,S})\sigma_t} (1 - e^{-\sigma_t (t_{C,E}-t_{C,S})^c}) $$
           This can be expressed as $E_I (1 - E_u)$ where $E_I$ is the initial transmittance and $E_u$ is the untransmitted portion [S1].
    
    d. **Accumulate:**
       *   Add $\mathcal{I}_{\text{trapezoid}}$ to the total transmittance integral $T_{total}$ [S1].

5.  **Final Result:**
    The total integral is the sum of all segment integrals:
    $$ T_{total} = \sum_{k=1}^{3} \mathcal{T}_k $$
    The method splits the computation into an unoccluded single-scattering term (computed here) and a ratio term accounting for visibility (estimated by other techniques) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trapezoid_integration(p_o, w_o, p_light, w_i, B_3x4, sigma_t):
    # 1. Transform to box coordinates
    def transform_point(B, p):
        return [B[0,0]*p[0] + B[0,1]*p[1] + B[0,2]*p[2] + B[0,3],
                B[1,0]*p[0] + B[1,1]*p[1] + B[1,2]*p[2] + B[1,3],
                B[2,0]*p[0] + B[2,1]*p[1] + B[2,2]*p[2] + B[2,3]]
    def transform_vector(B, v):
        return [B[0,0]*v[0] + B[0,1]*v[1] + B[0,2]*v[2],
                B[1,0]*v[0] + B[1,1]*v[1] + B[1,2]*v[2],
                B[2,0]*v[0] + B[2,1]*v[1] + B[2,2]*v[2]]
    def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    def sub(a, b): return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]
    def normalize(v): l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2); return [v[0]/l, v[1]/l, v[2]/l]

    p_o_box = transform_point(B_3x4, p_o)
    w_i_box = normalize(transform_vector(B_3x4, w_i))
    w_o_box = normalize(transform_vector(B_3x4, w_o))

    # 2. Intersect with box [-1, 1]^3
    def intersect_box_exit(origin, direction):
        tmin = -1.0; tmax = 1.0
        for i in range(3):
            if abs(direction[i]) > 1e-8:
                t1 = (-1.0 - origin[i]) / direction[i]
                t2 = (1.0 - origin[i]) / direction[i]
                tmin = max(tmin, min(t1, t2))
                tmax = min(tmax, max(t1, t2))
            else:
                if origin[i] < -1.0 or origin[i] > 1.0: return -1.0
        if tmax < 0 or tmin > tmax: return -1.0
        return tmax

    t_C = intersect_box_exit(p_o_box, -w_o_box)
    if t_C < 0: return 0.0

    # If camera origin is outside, move to first intersection
    def intersect_box_entry(origin, direction):
        tmin = -1.0; tmax = 1.0
        for i in range(3):
            if abs(direction[i]) > 1e-8:
                t1 = (-1.0 - origin[i]) / direction[i]
                t2 = (1.0 - origin[i]) / direction[i]
                tmin = max(tmin, min(t1, t2))
                tmax = min(tmax, max(t1, t2))
            else:
                if origin[i] < -1.0 or origin[i] > 1.0: return -1.0
        if tmax < 0 or tmin > tmax: return -1.0
        return tmin

    if not (-1.0 <= p_o_box[0] <= 1.0 and -1.0 <= p_o_box[1] <= 1.0 and -1.0 <= p_o_box[2] <= 1.0):
        t_in = intersect_box_entry(p_o_box, -w_o_box)
        if t_in >= 0:
            p_o_box = sub(p_o_box, [t_in * w_o_box[0], t_in * w_o_box[1], t_in * w_o_box[2]])

    d_L = intersect_box_exit(p_o_box, w_i_box)
    p_L = [p_o_box[0] + d_L * w_i_box[0], p_o_box[1] + d_L * w_i_box[1], p_o_box[2] + d_L * w_i_box[2]]
    p_C = [p_o_box[0] - t_C * w_o_box[0], p_o_box[1] - t_C * w_o_box[1], p_o_box[2] - t_C * w_o_box[2]]

    # 3. Face vectors & parallel check
    if abs(dot(w_i_box, w_o_box)) > 0.9999:
        # Light plane parallel to camera ray: compute integral directly [S1]
        return math.exp(-sigma_t * t_C)

    n_plane = [w_o_box[1]*w_i_box[2] - w_o_box[2]*w_i_box[1],
               w_o_box[2]*w_i_box[0] - w_o_box[0]*w_i_box[2],
               w_o_box[0]*w_i_box[1] - w_o_box[1]*w_i_box[0]]
    face_vectors = []
    for f in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
        if abs(dot(f, n_plane)) < 1e-6:
            if dot(p_C, f) > 0:
                face_vectors.append(normalize(list(f)))

    # 4. Iterate up to 3 times
    total_transmittance = 0.0
    current_pos = p_L
    t_C_S = dot(sub(p_L, p_o_box), [-w_o_box[0], -w_o_box[1], -w_o_box[2]])
    d_E_S = d_L
    w_i_s2 = w_i_box # Corrected incident light vector [G]

    for k in range(3):
        w = None
        best_progress = -1.0
        for fv in face_vectors:
            prog = dot(sub(p_C, current_pos), fv)
            if prog > best_progress:
                best_progress = prog
                w = fv
        if w is None: break

        if best_progress < 1e-6:
            w = normalize([-w_o_box[0], -w_o_box[1], -w_o_box[2]])
            best_progress = dot(sub(p_C, current_pos), w)

        t_cut = min(1.0, best_progress)
        p_edge = [current_pos[0] + t_cut * w[0],
                  current_pos[1] + t_cut * w[1],
                  current_pos[2] + t_cut * w[2]]

        t_C_E = dot(sub(p_edge, p_o_box), [-w_o_box[0], -w_o_box[1], -w_o_box[2]])
        p_cam = [p_o_box[0] - t_C_E * w_o_box[0], p_o_box[1] - t_C_E * w_o_box[1], p_o_box[2] - t_C_E * w_o_box[2]]

        d_E_E = dot(sub(p_edge, p_cam), w_i_s2)

        delta_t = t_C_E - t_C_S
        if abs(delta_t) < 1e-8: delta_t = 1e-8

        c = 1.0 + (d_E_E - d_E_S) / delta_t
        E_I = math.exp(-(t_C_S + d_E_S) * sigma_t)
        E_u = math.exp(-sigma_t * (delta_t ** c))
        I_trapezoid = E_I * (1.0 - E_u)

        total_transmittance += I_trapezoid
        t_C_S = t_C_E
        d_E_S = d_E_E
        current_pos = p_edge

    return total_transmittance
```

## Subtopics

### [Analytic Quadrature for Volume Radiance Integration](11019-analytic-quadrature-for-volume-radiance-integration.md)
Discretizes radiance and extinction individually to derive an analytic form, improving accuracy over Newton-Cotes rules for dense volumes with high extinction.

## Operating characteristics
*   **Time Complexity:** Constant time relative to the number of samples, as it requires only a single sample in unoccluded areas to compute the whole integral solution [S1]. The loop runs a maximum of 3 times regardless of resolution [S1].
*   **Memory Complexity:** Low, requiring storage for a few scalar values and vectors per ray [S1].
*   **Strengths:** Provides exact integration for unoccluded single scattering in box-shaped media, reducing variance compared to ray marching [S1]. It is efficient for real-time applications [S1].
*   **Limitations:** Restricted to rectilinear box-shaped media and collimated/directional light sources [S1]. Does not handle occlusion directly; requires a ratio estimator or other technique for visibility [S1].
*   **When to use:** Real-time rendering of homogeneous volumetric light scattering in box-constrained environments (e.g., indoor scenes, room-scale experiences) [S1].
*   **When not to use:** Non-box geometries, non-collimated lights, or when occlusion is the primary concern without a complementary visibility estimator [S1].

## Background
This method was introduced by Zdravko Velinov and Kenny Mitchell from Disney Research Los Angeles [S1]. It is part of a set of algorithms for efficiently computing single scattering by box-constrained media, applicable to real-time volumetric lighting [S1]. The work extends to multiple scattering and convex media, and includes importance sampling schemes for Monte Carlo integration [S1].

## Sources
[S1] Collimated Whole Volume Light Scattering in Homogeneous Finite Media, https://doi.org/10.1109/tvcg.2021.3135764, fetched 2026-10-27
