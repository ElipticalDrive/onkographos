# Secant Method for Surface Depth Refinement

Also called: Linear Interpolation Root Finding for SDF, Secant Method for Surface Intersection, Secant Refinement

## Overview
The Secant Method for Surface Depth Refinement is an iterative root-finding algorithm used to locate the precise intersection of a ray with an implicit surface defined by a signed distance function (SDF) or similar scalar field (e.g., occupancy logits) [S1, S2, unofficial]. It refines a coarse depth estimate by using linear interpolation between two bracketing points (low and high) to predict the next probe point [S1, S2, unofficial].

## How it works
**Inputs:**
*   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized) [G].
*   Initial bracketing depths $d_{low}$ and $d_{high}$ such that $f(d_{low})$ and $f(d_{high})$ have opposite signs relative to the threshold [G].
*   Function values $f_{low} = f(\mathbf{o} + d_{low}\mathbf{d})$ and $f_{high} = f(\mathbf{o} + d_{high}\mathbf{d})$ [G].
*   Number of iterations $n_{secant\_steps}$ (typically 8) [S1, S2, unofficial].
*   Threshold $\tau$ (e.g., $logit\_tau = 0.0$) [S1, S2, unofficial].

**Outputs:**
*   Refined intersection depth $d_{pred}$ [S1, unofficial].

**Data Structures:**
*   Scalars: $d_{low}, d_{high}, f_{low}, f_{high}, d_{pred}$ [G].
*   Vectors (if batched): Arrays of size $N$ (number of rays) for $d_{low}, d_{high}, f_{low}, f_{high}, d_{pred}$, and boolean masks for update conditions [G].

**Steps:**
1.  **Initialize Prediction:** Compute the initial secant estimate $d_{pred}$ using linear interpolation between the bracketing points [S1, S2, unofficial]:
    $$ d_{pred} = - f_{low} \frac{d_{high} - d_{low}}{f_{high} - f_{low}} + d_{low} $$
    This formula finds the root of the line passing through $(d_{low}, f_{low})$ and $(d_{high}, f_{high})$ [S2, unofficial].

2.  **Iterative Refinement:** Loop $i$ from $0$ to $n_{secant\_steps} - 1$:
    a.  **Query Surface:** Calculate the 3D position $p_{mid}$ at the predicted depth:
        $$ p_{mid} = \mathbf{o} + d_{pred} \cdot \mathbf{d} $$
        Evaluate the implicit surface function $f(p_{mid})$ [S1, unofficial]. If using occupancy logits, subtract the threshold $\tau$:
        $$ f_{mid} = \text{decoder}(p_{mid}, c, \text{only\_occupancy}=\text{True}) - \tau $$
        Positive values typically indicate 'outside' and negative values 'inside' for logits, which is the inverse of standard SDF conventions [S1, unofficial].

    b.  **Update Bounds:** Compare $f_{mid}$ with $0$ to determine which side of the surface $p_{mid}$ lies on [S1, S2, unofficial]:
        *   If $f_{mid} < 0$ (inside): Update the lower bound [S1, unofficial].
        *   If $f_{mid} \ge 0$ (outside): Update the upper bound [S1, unofficial].
        *   In batched implementations, these updates are applied element-wise using boolean masks [G].

    c.  **Recalculate Prediction:** Compute the new $d_{pred}$ using the updated $d_{low}, d_{high}, f_{low}, f_{high}$ using the secant formula from Step 1 [S1, S2, unofficial].

3.  **Return Result:** Return the final $d_{pred}$ as the estimated intersection distance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def secant_refine(ray_o, ray_d, d_low, d_high, f_low, f_high, n_secant_steps=8, logit_tau=0.0, epsilon=1e-8):
    """
    Refine surface intersection depth using the Secant Method.
    Handles both scalar and vector (batched) inputs element-wise.
    """
    # Step 1: Initialize prediction
    denom = f_high - f_low
    # Guard against division by zero; fallback to midpoint if bounds are degenerate [G]
    safe_denom = torch.where(torch.abs(denom) < epsilon, torch.ones_like(denom), denom)
    d_pred = torch.where(torch.abs(denom) < epsilon, (d_low + d_high) / 2.0, -f_low * (d_high - d_low) / safe_denom + d_low)

    for _ in range(n_secant_steps):
        # Step 2a: Query surface
        p_mid = ray_o + d_pred.unsqueeze(-1) * ray_d
        # Black-box query to the neural decoder or SDF evaluator [G]
        f_mid_raw = evaluate_field(p_mid)
        f_mid = f_mid_raw - logit_tau

        # Step 2b: Update bounds
        inside_mask = f_mid < 0
        d_low = torch.where(inside_mask, d_pred, d_low)
        f_low = torch.where(inside_mask, f_mid, f_low)
        
        outside_mask = ~inside_mask
        d_high = torch.where(outside_mask, d_pred, d_high)
        f_high = torch.where(outside_mask, f_mid, f_high)

        # Step 2c: Recalculate prediction
        denom = f_high - f_low
        safe_denom = torch.where(torch.abs(denom) < epsilon, torch.ones_like(denom), denom)
        d_pred = torch.where(torch.abs(denom) < epsilon, (d_low + d_high) / 2.0, -f_low * (d_high - d_low) / safe_denom + d_low)

    return d_pred

def evaluate_field(p):
    # Placeholder for the actual implicit surface or neural decoder query [G]
    return torch.zeros_like(p[..., 0])
```

**Parameters:**
*   $n_{secant\_steps}$: Integer specifying the number of refinement iterations. Typical value: 8 [S1, S2, unofficial].
*   $logit\_tau$: The threshold value subtracted from the implicit surface query result. Default is 0.0 [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If $f_{high} == f_{low}$, the denominator in the secant formula becomes zero. A guard (e.g., fallback to bisection/midpoint) is required [G].
*   **Sign Convention:** Implicit surface queries (especially neural occupancy logits) may return positive values for 'outside' and negative for 'inside', which is the inverse of standard SDF conventions [S1, unofficial]. The update logic must align with the specific field's sign convention [G].
*   **Bracketing Loss:** The secant method does not guarantee bracketing preservation if the function is highly non-linear or discontinuous [G].

## Subtopics

### [Ray Marching with Secant Refinement](1042-ray-marching-with-secant-refinement.md)
A procedure to detect surface points along rays by evaluating a neural decoder at proposal points, identifying sign changes in occupancy logits, and refining the depth using a root-finding method. It distinguishes itself from its siblings by combining coarse uniform sampling with a specific sign-change detection logic to locate the first entry into the volume, followed by secant refinement. It builds on [Secant Method for Surface Depth Refinement](996-secant-method-for-surface-depth-refinement.md).

### [Parabolic Root-Finding with Gradients](8906-parabolic-root-finding-with-gradients.md)
Parabolic root-finding with gradients is an iterative refinement technique that estimates the zero-crossing of a scalar field $F(x)$ along a line segment by fitting a parabola to the function values and directional derivatives (gradients) at the endpoints. It solves for the root of this parabola to determine the intersection depth. It sets itself apart from the [Secant Method for Surface Depth Refinement](996-secant-method-for-surface-depth-refinement.md) by utilizing gradient information to model curvature, thereby avoiding the need for an additional function evaluation to estimate the second derivative, while offering higher accuracy for non-linear fields.

### [Joint Root-Finding](19730-joint-root-finding.md)
Joint Root-Finding is a hybrid algorithm for simultaneous ray-surface intersection search and canonical correspondence search in articulated implicit surface representations. It solves for the precise intersection point $\hat{\mathbf{x}}$ and depth $d$ in a single Newton iteration, avoiding the high memory and runtime costs of alternating sphere tracing and root finding.

### False Position Algorithm
A root-finding algorithm combining linear interpolation and the midpoint algorithm [S3, unofficial]. It finds the exact intersection point even if the field function is not continuous [S3, unofficial]. Implementation is in `IsoMesher::intersect_xaxis()`, `IsoMesher::intersect_yaxis()`, and `IsoMesher::intersect_zaxis()`, determined by the preprocessor symbol `FALSE_POSITION` [S3, unofficial]. It is no worse than the midpoint algorithm in terms of iterations and usually better, making it the preferred choice for finding exact intersection points [S3, unofficial].

### Secant Method for Grazing Point
Methods to find the grazing point (where the ray is tangent to the SDF surface) along a ray segment `[t_min, t_max]` using secant or bisection iteration on the directional derivative [S4, unofficial].
*   **Secant Method:** Initialize `L = ray(t_min)`, `R = ray(t_max)` [S4, unofficial]. Loop up to `utils.NUM_GRZ` iterations: compute directional derivatives `dL = dir_deriv(L, d)`, `dR = dir_deriv(R, d)` [S4, unofficial]. Compute midpoint `M = R - dR * (R - L) / (dR - dL)` [S4, unofficial]. Compute `dM = dir_deriv(M, d)` [S4, unofficial]. Update `L[dM < 0] = M`, `R[dM > 0] = M` [S4, unofficial]. Return `dr.detach(L)` [S4, unofficial].
*   **Bisection Method:** Initialize `L = ray(t_min)`, `R = ray(t_max)` [S4, unofficial]. Loop up to `utils.NUM_GRZ` iterations: compute `M = (L + R) / 2` [S4, unofficial]. Compute `dM = dir_deriv(M, d)` [S4, unofficial]. Update `L[dM < 0] = M[dM < 0]`, `R[dM > 0] = M[dM > 0]` [S4, unofficial]. Return `dr.detach(L)` [S4, unofficial].
*   **Parameter:** `utils.GRZ_MODE`: String specifying grazing point method, 'secant' or 'bisection' [S4, unofficial].
*   **Pitfall:** Gradient computation is suspended during grazing point search using `dr.suspend_grad()` to prevent differentiability issues in the iterative root-finding process [S4, unofficial].

### Newton-Raphson SDF Refinement
Refines the rough intersection position obtained from ray marching by stepping along the ray direction by the SDF value at the current position, effectively performing one Newton-Raphson step or gradient descent step for surface finding [S5, unofficial].
*   **Steps:** Compute the SDF value at the rough intersection position using trilinear interpolation [S5, unofficial]. Update the intersection position: $P_{new} = P_{rough} + d \cdot SDF(P_{rough})$, where $d$ is the ray direction [S5, unofficial]. For pixels with no intersection (mask=0), preserve the original rough position or handle appropriately [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(n_{secant\_steps})$ function evaluations per ray [G]. Each step involves one ray-point query and arithmetic operations [G].
*   **Memory Complexity:** $O(1)$ per ray (or $O(N)$ for batched operations), storing only the current bounds and function values [G].
*   **Strengths:** Simple implementation; no gradient computation required (unlike Newton-Raphson) [G].
*   **Limitations:** Does not guarantee convergence if the initial bracket is poor or the function is non-linear; potential for divergence if $f_{high} \approx f_{low}$; requires two function values per iteration (unlike bisection which reuses one) [G].
*   **When to Use:** When the implicit surface is smooth and the initial bracket is tight and correctly signed [G].
*   **When Not to Use:** For discontinuous fields where False Position is preferred [S3, unofficial]; when gradients are available and higher-order convergence is needed (use Newton-Raphson or Parabolic Root-Finding) [S4, S5, unofficial]; when robustness to poor initial guesses is critical (bisection is safer) [G].

## Background
The Secant Method is a classic root-finding algorithm in numerical analysis, derived from the Newton-Raphson method by approximating the derivative with a finite difference [G]. In the context of volume rendering and implicit surfaces, it has been adopted for refining ray-surface intersections, particularly in differentiable rendering pipelines using neural implicit representations (e.g., occupancy networks) [S1, S2, unofficial]. The method is implemented in various open-source projects for differentiable volumetric rendering and SDF-based rendering [S1, S2, S4, S5, unofficial].

## Sources
[S1] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S3] http://www.oocities.org/tzukkers/isosurf/isosurfaces.html, http://www.oocities.org/tzukkers/isosurf/isosurfaces.html, fetched 2026-10-30 (unofficial)
[S4] zichenwang01/relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
[S5] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)
