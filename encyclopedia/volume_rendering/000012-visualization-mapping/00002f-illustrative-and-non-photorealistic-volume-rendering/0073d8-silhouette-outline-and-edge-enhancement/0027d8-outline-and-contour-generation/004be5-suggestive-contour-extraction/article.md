# Suggestive Contour Extraction

Also called: Suggestive Contours

## Overview
Suggestive Contour Extraction identifies surface locations where radial curvature is zero and its directional derivative towards the camera is positive, complementing standard contours to produce more effective renderings of shape [S1]. It reveals convex ridges that are occluded from the current viewpoint [S1].

## How it works
**Inputs:**
*   Scalar volume field $\phi$ [G].
*   Isosurface threshold $\tau$ [G].
*   View direction vector $\mathbf{v}$ (normalized) [G].
*   Stability threshold for motion (optional, for temporal coherence) [S2].
*   Noise threshold $\epsilon$ for derivative filtering [S1].

**Outputs:**
*   A set of 3D line segments representing the suggestive contours [G].

**Data Structures:**
*   The volume is typically represented as a regular grid of voxels [G].
*   Normals $\mathbf{n}$ and gradients $\nabla \phi$ are computed numerically on demand using finite differences to avoid a 4× memory increase from precomputation [S1].

**Definitions:**
Let $\mathbf{n}(\mathbf{x}) = -\nabla \phi(\mathbf{x}) / \| \nabla \phi(\mathbf{x}) \|$ be the unit surface normal at position $\mathbf{x}$ [G].
Let $\mathbf{v}$ be the normalized view vector pointing from the surface to the camera [G].
The radial curvature function is defined as:
$$ s(\mathbf{x}) = \nabla \hat{\mathbf{n}}(\mathbf{x}) \cdot \mathbf{v} \cdot \mathbf{v} $$
The sign of $s$ corresponds to the sign of the radial curvature [S1].

**Algorithm Steps:**
1.  **Seed Generation:** Identify candidate points on the isosurface $\phi(\mathbf{x}) = \tau$ using random probing or by tracking contours from the previous frame [S1].
2.  **Radial Curvature Evaluation:** For each candidate point, compute $s(\mathbf{x})$ [S1].
3.  **Zero-Crossing Detection:** Identify points where $s(\mathbf{x}) \approx 0$ [S1].
4.  **Derivative Filtering (Frontfaces):** For points on the frontface (where $\mathbf{n} \cdot \mathbf{v} > 0$), check the directional derivative of $s$ towards the viewer [S1]. Accept the contour if $D_s > \epsilon$ [S1].
5.  **Derivative Filtering (Backfaces):** For points on the backface (where $\mathbf{n} \cdot \mathbf{v} < 0$), negate the test to maintain symmetry with frontface lines: $D_s < -\epsilon$ [S1].
6.  **Interior Contour Filtering (Optional):** To omit contours that are never visible from the outside (e.g., inside indentations), test if $s(\mathbf{x}) < 0$ [S1].
7.  **Stability Filtering (Temporal):** To reduce flickering, measure the motion of the contour across frames and discard contours that move too rapidly [S2].
8.  **Rendering:** Render the accepted segments, fading stable remaining contours using opacity to improve frame coherence [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_suggestive_contours(volume, isovalue, view_vector, epsilon=1e-6, stability_threshold=0.1, h=0.1):
    segments = []
    previous_frame_contours = []  # [G]

    # 1. Seed Generation: Identify candidate points on the isosurface phi(x) = tau [G]
    surface_points = []
    nx, ny, nz = len(volume), len(volume[0]), len(volume[0][0])
    for x in range(1, nx - 1):
        for y in range(1, ny - 1):
            for z in range(1, nz - 1):
                if (volume[x][y][z] - isovalue) * (volume[x + 1][y][z] - isovalue) < 0:
                    surface_points.append((x, y, z))

    for p in surface_points:
        grad_phi = compute_gradient(volume, p)
        normal = tuple(-g / norm(grad_phi) for g in grad_phi)
        dot_nv = dot(normal, view_vector)

        # 2 & 3. Compute radial curvature function s and detect zero-crossing [S1]
        s_p = compute_s(volume, p, view_vector, h)
        p_towards = tuple(p[i] + view_vector[i] * h for i in range(3))
        s_towards = compute_s(volume, p_towards, view_vector, h)
        Ds = (s_towards - s_p) / h

        # 4 & 5. Derivative Filtering
        is_suggestive = False
        if dot_nv > 0:  # Frontface
            if Ds > epsilon:
                is_suggestive = True
        elif dot_nv < 0:  # Backface
            if Ds < -epsilon:
                is_suggestive = True

        # 6. Interior Contour Filtering (Optional) [S1]
        if is_suggestive and s_p < 0:
            is_suggestive = False

        if is_suggestive:
            # 7. Stability Filtering (Temporal) [S2]
            if not is_stable(p, previous_frame_contours, stability_threshold):
                continue
            # 8. Rendering: Extend segment along contour line [G]
            segment = extend_segment(volume, p, view_vector, isovalue, h)
            segments.append(segment)
            previous_frame_contours.append(segment)

    return segments

def norm(v):
    return (sum(x * x for x in v)) ** 0.5

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def compute_gradient(volume, p):
    # Central finite differences [G]
    gx = (volume[p[0] + 1][p[1]][p[2]] - volume[p[0] - 1][p[1]][p[2]]) / 2.0
    gy = (volume[p[0]][p[1] + 1][p[2]] - volume[p[0]][p[1] - 1][p[2]]) / 2.0
    gz = (volume[p[0]][p[1]][p[2] + 1] - volume[p[0]][p[1]][p[2] - 1]) / 2.0
    return (gx, gy, gz)

def compute_s(volume, p, view_vector, h):
    # s = grad(n) . v . v. Approximated by change in normal along view direction [S1]
    grad_phi_p = compute_gradient(volume, p)
    n_p = tuple(-g / norm(grad_phi_p) for g in grad_phi_p)
    p_next = tuple(p[i] + view_vector[i] * h for i in range(3))
    grad_phi_next = compute_gradient(volume, p_next)
    n_next = tuple(-g / norm(grad_phi_next) for g in grad_phi_next)
    delta_n = tuple((n_next[i] - n_p[i]) / h for i in range(3))
    return dot(delta_n, view_vector)

def is_stable(p, previous_contours, threshold):
    # Check if point is within threshold distance of any previous segment start [G]
    for seg in previous_contours:
        if norm(tuple(p[i] - seg[0][i] for i in range(3))) < threshold:
            return True
    return False

def extend_segment(volume, start_p, view_vector, isovalue, h):
    # March along the contour line tangent, projecting back to isosurface [G]
    curr = list(start_p)
    path = [tuple(curr)]
    for _ in range(500):  # Max segment length [G]
        grad_phi = compute_gradient(volume, curr)
        normal = tuple(-g / norm(grad_phi) for g in grad_phi)
        # Cross product of normal and view vector gives contour tangent
        tx = normal[1] * view_vector[2] - normal[2] * view_vector[1]
        ty = normal[2] * view_vector[0] - normal[0] * view_vector[2]
        tz = normal[0] * view_vector[1] - normal[1] * view_vector[0]
        tangent = (tx, ty, tz)
        t_len = norm(tangent)
        if t_len < 1e-6:
            break
        tangent = tuple(t / t_len for t in tangent)
        
        # Step forward
        next_p = tuple(curr[i] + tangent[i] * h for i in range(3))
        
        # Project back to isosurface using gradient descent [G]
        grad_phi_next = compute_gradient(volume, next_p)
        phi_val = volume[next_p[0]][next_p[1]][next_p[2]]
        correction = (phi_val - isovalue) / norm(grad_phi_next)
        next_p = tuple(next_p[i] - grad_phi_next[i] * correction for i in range(3))
        
        # Check if still near zero set of s
        s_next = compute_s(volume, next_p, view_vector, h)
        if abs(s_next) > epsilon * 10:  # Tolerance for tracking [G]
            break
            
        curr = list(next_p)
        path.append(tuple(curr))
        
    return path
```

**Parameters:**
*   $\epsilon$: Small positive threshold for derivative filtering. Typical value not given in sources, but must be small enough to avoid noise but large enough to ignore numerical artifacts [S1].
*   Stability threshold: Not given in sources. Used to discard contours moving too fast [S2].

**Edge Cases and Pitfalls:**
*   **Noise:** Spurious zero crossings in $s$ can occur due to noise in the volume data. The derivative threshold $\epsilon$ is critical to filter these [S1].
*   **Backfaces:** DeCarlo et al. [2003] assumed opaque surfaces and did not address backfacing suggestive contours. The negated derivative test ($D_s < -\epsilon$) is required to keep analogous lines to those found on frontfaces [S1].
*   **Interior Contours:** Contours at the bottom of indentations have negative radial curvature ($s < 0$) and are never visible from the outside. These should be detected and omitted to avoid clutter [S1].
*   **Performance:** Computing normals and gradients on demand using finite differences is less efficient than precomputing, but precomputing increases memory usage by 4× [S1].

## Subtopics

### Interior Contour Detection
A method to detect and omit 'interior' contours (those never visible from outside the surface, e.g., bottom of an indentation) by testing for negative radial curvature [S1]. It is chosen when the goal is to reduce visual clutter from hidden features [S1]. The test $s < 0$ is applied once a segment has been extracted [S1]. A pitfall is that normals and gradients are computed numerically on demand, which is less efficient than precomputing (which would cost 4× memory) [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the number of surface points and the cost of numerical gradient computation. Randomized probing with temporal coherence allows finding a large percentage of new contours efficiently [S1].
*   **Memory Complexity:** Low if normals are computed on demand. Precomputing normals increases memory usage by 4× [S1].
*   **Strengths:** Reveals shape information (convex ridges) that silhouettes miss. Complements object contours effectively [S1].
*   **Limitations:** Sensitive to noise (requires thresholding). Computationally expensive if high-precision gradients are needed [G]. Does not handle backfacing contours in the original formulation [S1].
*   **When to use:** When illustrating the 3D shape of a volume, especially when convex features are occluded [S1].
*   **When not to use:** When performance is critical and memory is constrained, or when only silhouette information is needed [G].

## Background
Suggestive contours were introduced by DeCarlo et al. in 2003 [S1, S2]. They extend the classification of surface features by providing a formalized definition of interesting contours based on radial curvature characteristics [S2]. The method was developed to produce more effective line drawings of shape by complementing traditional silhouettes [S1].

## Sources
[S1] Line drawings from volume data, https://doi.org/10.1145/1073204.1073222, fetched 2026-10-28
[S2] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
