# Secant Method for Surface Depth Refinement

Also called: Linear Interpolation Root Finding for SDF, Secant Method for Surface Intersection, Secant Refinement

## Overview
The Secant Method for Surface Depth Refinement is an iterative root-finding algorithm used to locate the intersection depth $d$ where a scalar field (such as a signed distance function or neural occupancy logit) crosses a threshold along a ray [S1, S2, unofficial]. It uses linear interpolation between two bracketing points to estimate the next probe position [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [S1, S2, unofficial].
    *   Initial bracketing depths $d_{low}$ and $d_{high}$ [S1, S2, unofficial].
    *   Scalar field function $F(\mathbf{p})$ (e.g., SDF value or occupancy logit) [S1, S2, unofficial].
    *   Threshold value $\tau$ (often $0.0$ for SDFs, or a specific logit threshold for neural fields) [S1, S2, unofficial].
    *   Number of iterations $n_{secant\_steps}$ (typically 8) [S1, S2, unofficial].
*   **Outputs:**
    *   Refined intersection depth $d_{final}$ [S1, S2, unofficial].

**Data Structures:**
*   Scalars: $d_{low}, d_{high}, f_{low}, f_{high}, d_{pred}$ [S1, S2, unofficial].
*   Vectors: $\mathbf{p}_{mid}$ (3D position) [S1, S2, unofficial].

**Algorithm Steps:**
1.  **Initialization:**
    Evaluate the scalar field at the initial bounds to obtain $f_{low} = F(\mathbf{o} + d_{low}\mathbf{d}) - \tau$ and $f_{high} = F(\mathbf{o} + d_{high}\mathbf{d}) - \tau$ [S1, S2, unofficial].
    *Note: In neural occupancy contexts, positive logits often indicate 'outside' and negative 'inside', which is the inverse of standard SDF conventions [S1, unofficial]. Ensure $f_{low} < 0$ and $f_{high} > 0$ (or vice versa) to maintain bracketing.* [G]

2.  **Iteration Loop:**
    For $i$ from $0$ to $n_{secant\_steps} - 1$:
    a. **Predict Next Depth:**
       Calculate the predicted depth $d_{pred}$ using linear interpolation (secant formula) between the current bounds [S1, S2, unofficial]:
       $$
       d_{pred} = -f_{low} \cdot \frac{d_{high} - d_{low}}{f_{high} - f_{low}} + d_{low}
       $$
       This formula is derived from the line equation passing through $(d_{low}, f_{low})$ and $(d_{high}, f_{high})$, solving for $f=0$ [S1, S2, unofficial].
    b. **Evaluate Field:**
       Compute the 3D position at the predicted depth:
       $$
       \mathbf{p}_{mid} = \mathbf{o} + d_{pred} \cdot \mathbf{d}
       $$
       Evaluate the scalar field at this position:
       $$
       f_{mid} = F(\mathbf{p}_{mid}) - \tau
       $$
    c. **Update Bounds:**
       Determine which bound to update based on the sign of $f_{mid}$ [S1, S2, unofficial]:
       *   If $f_{mid} < 0$ (inside the surface, assuming standard SDF sign convention):
           Update the lower bound:
           $$
           d_{low} \leftarrow d_{pred}, \quad f_{low} \leftarrow f_{mid}
           $$
       *   If $f_{mid} \ge 0$ (outside the surface):
           Update the upper bound:
           $$
           d_{high} \leftarrow d_{pred}, \quad f_{high} \leftarrow f_{mid}
           $$
       *Edge Case: If $f_{mid} = 0$, the root is found exactly; the loop may terminate early or continue with negligible change.* [G]

3.  **Return Result:**
    Return $d_{pred}$ as the estimated intersection distance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def secant_refine(ray_o, ray_d, d_low, d_high, f_low, f_high, field_func, tau, n_steps):
    """
    Refine surface intersection depth using the Secant Method.
    Args:
        ray_o: list of (x, y, z) Ray origins.
        ray_d: list of (dx, dy, dz) Ray directions.
        d_low: list of floats Lower bound depths.
        d_high: list of floats Upper bound depths.
        f_low: list of floats Field values at d_low.
        f_high: list of floats Field values at d_high.
        field_func: callable returning field value at (x, y, z).
        tau: float Threshold value.
        n_steps: int Number of secant iterations.
    Returns:
        d_final: list of floats Refined intersection depths.
    """
    d_pred = list(d_low)
    for _ in range(n_steps):
        # 1. Predict next depth using secant formula
        denom = [f_high[i] - f_low[i] for i in range(len(d_low))]
        safe_denom = [d if abs(d) > 1e-8 else 1e-8 for d in denom]
        d_pred = [d_low[i] - f_low[i] * (d_high[i] - d_low[i]) / safe_denom[i] for i in range(len(d_low))]
        
        # 2. Evaluate field at predicted depth
        p_mid = [(ray_o[i][0] + d_pred[i] * ray_d[i][0],
                  ray_o[i][1] + d_pred[i] * ray_d[i][1],
                  ray_o[i][2] + d_pred[i] * ray_d[i][2]) for i in range(len(d_low))]
        f_mid = [field_func(p) - tau for p in p_mid]
        
        # 3. Update bounds
        inside_mask = [f < 0.0 for f in f_mid]
        for i in range(len(d_low)):
            if inside_mask[i]:
                d_low[i] = d_pred[i]
                f_low[i] = f_mid[i]
            else:
                d_high[i] = d_pred[i]
                f_high[i] = f_mid[i]
    return d_pred
```

**Parameters:**
*   $n_{secant\_steps}$: Integer specifying the number of refinement iterations. Typical value is 8 [S1, S2, unofficial].
*   $\tau$ (logit\_tau): The threshold value subtracted from the implicit surface query result. Default is $0.0$ for SDFs [S1, unofficial].

**Pitfalls:**
*   **Sign Convention:** Neural occupancy decoders may return logits where positive values indicate 'outside' and negative values indicate 'inside', which is the inverse of the standard SDF convention [S1, unofficial]. The bracketing logic ($f_{low} < 0, f_{high} > 0$) must be adjusted accordingly [G].
*   **Division by Zero:** If $f_{high} \approx f_{low}$, the denominator in the secant formula approaches zero [G]. A small epsilon guard or fallback to bisection is required [G].

## Subtopics

### [Ray Marching with Secant Refinement](1042-ray-marching-with-secant-refinement.md)
A procedural method for detecting surface intersections along camera rays by evaluating a neural occupancy decoder at discrete proposal depths, identifying sign changes in the occupancy logits, and refining the intersection depth using the secant method. It differs from its parent [Secant Method for Surface Depth Refinement](996-secant-method-for-surface-depth-refinement.md) by providing the complete sampling, masking, and bracketing logic required to locate the root, rather than just the refinement step itself. It is distinct from [Parabolic Root-Finding with Gradients](8906-parabolic-root-finding-with-gradients.md) by relying on discrete sign-change detection rather than gradient-based curvature estimation, and from [Joint Root-Finding](19730-joint-root-finding.md) by processing rays independently without coupling constraints.

### [Parabolic Root-Finding with Gradients](8906-parabolic-root-finding-with-gradients.md)
Parabolic root-finding with gradients is an iterative refinement technique that estimates the zero-crossing of a scalar field $F(x)$ along a line segment by fitting a parabola to the function values and directional derivatives (gradients) at the endpoints. It solves for the root of this parabola to determine the intersection depth. It sets itself apart from its sibling, the [Secant Method for Surface Depth Refinement](996-secant-method-for-surface-depth-refinement.md), by utilizing gradient information to model curvature, thereby avoiding the need for an additional function evaluation to estimate the second derivative, while offering higher accuracy for non-linear fields.

### [Joint Root-Finding](19730-joint-root-finding.md)
Joint Root-Finding is a hybrid algorithm for simultaneous ray-surface intersection search and canonical correspondence search in articulated implicit surface representations. It solves for the precise intersection point $\hat{\mathbf{x}}$ and depth $d$ in a single Newton iteration, avoiding the high memory and runtime costs of alternating sphere tracing and root finding.

### False Position Algorithm
A root-finding algorithm combining linear interpolation and the midpoint algorithm [S3, unofficial]. It finds the exact intersection point even if the field function is not continuous [S3, unofficial]. It is no worse than the midpoint algorithm in terms of iterations and usually better, making it the preferred choice for finding exact intersection points [S3, unofficial]. Implementation is found in `IsoMesher::intersect_xaxis()`, `IsoMesher::intersect_yaxis()`, and `IsoMesher::intersect_zaxis()`, selected via the preprocessor symbol `FALSE_POSITION` [S3, unofficial].

### Secant Method for Grazing Point
Methods to find the grazing point (where the ray is tangent to the SDF surface) along a ray segment `[t_min, t_max]` using secant or bisection iteration on the directional derivative [S4, unofficial]. The secant variant initializes `L = ray(t_min)`, `R = ray(t_max)`, and loops up to `utils.NUM_GRZ` iterations: computing directional derivatives `dL = dir_deriv(L, d)`, `dR = dir_deriv(R, d)`, then computing midpoint `M = R - dR * (R - L) / (dR - dL)` [S4, unofficial]. It updates `L[dM < 0] = M`, `R[dM > 0] = M` based on the derivative at `M` [S4, unofficial]. Gradient computation is suspended during this search using `dr.suspend_grad()` to prevent differentiability issues [S4, unofficial]. The method is selected via `utils.GRZ_MODE` ('secant' or 'bisection') [S4, unofficial].

### Newton-Raphson SDF Refinement
Refines the rough intersection position obtained from ray marching by stepping along the ray direction by the SDF value at the current position, effectively performing one Newton-Raphson step or gradient descent step for surface finding [S5, unofficial]. It computes the SDF value at the rough intersection position using trilinear interpolation and updates the position: $P_{new} = P_{rough} + d \cdot SDF(P_{rough})$ [S5, unofficial]. For pixels with no intersection (mask=0), the original rough position is preserved [S5, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S3] http://www.oocities.org/tzukkers/isosurf/isosurfaces.html, fetched 2026-10-30 (unofficial)
[S4] zichenwang01/relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
[S5] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)
