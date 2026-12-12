# Curvature-Controlled Style Contours
Also called: Kindlmann Contours, Normal Curvature Contours

## Overview
Curvature-Controlled Style Contours is a non-photorealistic volume rendering technique that generates silhouettes with perceptually constant thickness by regulating the contour detection threshold based on the normal curvature along the view direction [S1]. It solves the problem of uncontrolled thickness variation inherent in standard dot-product silhouette methods, where contours appear excessively thick on flat surfaces and too thin on fine, high-curvature structures [S1]. It sets itself apart from its siblings by explicitly incorporating local geometric curvature into the fragment shader logic to maintain visual consistency, distinguishing it from [Image Space Outline Generation](788-image-space-outline-generation.md) which operates in screen space, and [Suggestive Contour Extraction](13101-suggestive-contour-extraction.md) which relies on specific geometric definitions of suggestive contours [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Volumetric scalar field, view vector $v$, user-defined thickness parameter $T$, and a style transfer function (e.g., lit sphere map) [S1].
*   **Output:** A rendered image with stylized contours overlaid on the volume rendering [S1].

**Data Structures:**
*   **Volume Texture:** 3D texture storing scalar values and on-the-fly gradients [S1].
*   **Ray State:** Stores the previous normal $n_{prev}$ and current normal $n$ along the viewing ray [S1].

**Approximation of Normal Curvature ($\kappa_v$):**
Exact computation of normal curvature $\kappa_v$ requires the geometry tensor derived from the Hessian matrix, which is computationally prohibitive for fragment programs and requires expensive pre-computation of two additional 3D textures [S1]. Instead, $\kappa_v$ is approximated using the change in normal direction along the viewing ray [S1].

Let $n$ be the normal at the current sample point and $n_{prev}$ be the normal at the previous sample point along the viewing ray [S1]. Let $\Delta s$ be the step size between samples [S1]. The normal curvature $\kappa_v$ is estimated as:
$$ \kappa_v \approx \frac{\angle(n, n_{prev})}{\Delta s} $$
where $\angle(n, n_{prev})$ is the angle between the two normals [S1]. This approximation is considered sufficient due to the finite resolution of the volume and introduces negligible additional cost since normals are already evaluated at every sample point [S1].

**Contour Detection Condition:**
A sample is identified as lying on a contour if the following condition is met [S1]:
$$ |n \cdot v| \le \sqrt{T \kappa_v (2 - T \kappa_v)} $$
where:
*   $n$ is the surface normal at the current sample [S1].
*   $v$ is the view vector [S1].
*   $T$ is the user-defined thickness value [S1].
*   $\kappa_v$ is the approximated normal curvature along the view direction [S1].

**Style Integration (Lit Sphere Map Adjustment):**
To integrate contours with a style transfer function (such as a lit sphere map), the coordinates for the lookup are adjusted based on the curvature measure [S1]. If a sample falls below the contour threshold (i.e., satisfies the condition above), the projection of the normal onto the lit sphere map is pushed outwards along the radius [S1].

Let $r = |n_{x,y}|$ be the length of the eye-space normal $n$ projected onto the lit sphere map (ignoring the z-component for the sphere projection) [S1]. The adjusted length $r'$ is calculated as:
$$ r' = \min(1, \delta r) $$
where $\delta$ is defined as:
$$ \delta = 1 - \min\left(1, \frac{\sqrt{T \kappa_v (2 - T \kappa_v)} - |n \cdot v|}{\sqrt{T \kappa_v (2 - T \kappa_v)}}\right) $$
This adjustment allows for varying contour appearance based on both style and normal direction, ensuring consistency with the selected illustrative style [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def curvature_controlled_contour_rendering(volume, view_direction, thickness_T, step_size, num_samples, style_function):
    # volume: 3D array of scalars
    # view_direction: normalized vector v
    # thickness_T: float T
    # step_size: float ds
    # num_samples: int N
    # style_function: callable(normal, scalar) -> color
    image = []
    for _ in range(num_samples):
        ray_origin = (0.0, 0.0, 0.0)
        accumulated_color = (0.0, 0.0, 0.0, 0.0)
        opacity_accum = 0.0
        prev_normal = None
        t = 0.0
        for _ in range(num_samples):
            pos = (ray_origin[0] + t * view_direction[0],
                   ray_origin[1] + t * view_direction[1],
                   ray_origin[2] + t * view_direction[2])
            scalar = volume[pos]
            normal = normalize(compute_gradient(volume, pos))
            if prev_normal is not None:
                dot_val = max(-1.0, min(1.0, dot(normal, prev_normal)))
                angle = acos(dot_val)
                kappa_v = angle / step_size
            else:
                kappa_v = 0.0
            prev_normal = normal
            threshold_sq = thickness_T * kappa_v * (2.0 - thickness_T * kappa_v)
            is_contour = False
            if threshold_sq >= 0.0:
                threshold = sqrt(threshold_sq)
                if abs(dot(normal, view_direction)) <= threshold:
                    is_contour = True
            if is_contour:
                r = length(normal[0], normal[1])
                if threshold > 1e-6:
                    ratio = (threshold - abs(dot(normal, view_direction))) / threshold
                    delta = 1.0 - min(1.0, ratio)
                else:
                    delta = 1.0
                adjusted_r = min(1.0, delta * r)
                if r > 1e-6:
                    scale = adjusted_r / r
                    adj_normal = (normal[0] * scale, normal[1] * scale, normal[2])
                else:
                    adj_normal = normal
                color = style_function(adj_normal, scalar)
            else:
                color = style_function(normal, scalar)
            alpha = 0.5
            accumulated_color = (accumulated_color[0] + color[0] * alpha * (1 - opacity_accum),
                                 accumulated_color[1] + color[1] * alpha * (1 - opacity_accum),
                                 accumulated_color[2] + color[2] * alpha * (1 - opacity_accum),
                                 accumulated_color[3] + alpha * (1 - opacity_accum))
            opacity_accum += alpha * (1 - opacity_accum)
            t += step_size
        image.append(accumulated_color)
    return image
```

**Parameters:**
*   $T$: User-defined thickness value for the contours [S1]. Typical values are not specified in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Flat Surfaces:** Standard dot-product contours ($v \cdot n \approx 0$) produce uncontrolled thickness, appearing too thick on flat surfaces [S1].
*   **Fine Structures:** Standard contours appear too thin on fine structures where contour emphasis is most helpful [S1].
*   **Curvature Computation:** Exact curvature via the geometry tensor (Hessian) is too expensive for fragment programs and requires two additional 3D textures for pre-computation [S1]. The approximation used here avoids this cost but is less accurate as it does not step along the iso-surface [S1].
*   **Numerical Stability:** If $T \kappa_v > 2$, the term under the square root becomes negative [S1]. The implementation must handle this case by treating it as no contour or clamping the threshold [S1].

## Subtopics

### [Curvature-Based Feature Contouring](8465-curvature-based-feature-contouring.md)
A technique that renders feature contours with roughly constant image-space thickness, clarifying the shape of structures like bones. It sets itself apart by applying curvature correction to maintain fixed width and distinguishing between ridge and valley features. It builds on Curvature-Controlled Style Contours by utilizing dynamic convolution-based field reconstruction within the transfer function.

## Operating characteristics
*   **Time Complexity:** The method adds a constant amount of computation per sample for the normal angle calculation and the contour condition check. It avoids the expensive Hessian computation required for exact curvature [S1].
*   **Memory Complexity:** Requires storing the previous normal for each ray, adding minimal memory overhead compared to standard volume rendering [S1].
*   **Performance:** The approximation of $\kappa_v$ allows for interactive performance, whereas the exact geometry tensor method would not [S1].
*   **Strengths:** Provides perceptually constant contour thickness regardless of local surface flatness or fineness [S1]. Adjusts lit sphere map coordinates based on curvature to match the selected illustrative style [S1].
*   **Limitations:** The curvature approximation is coarse because it steps along the viewing ray rather than the iso-surface [S1]. Accuracy depends on the step size and volume resolution [S1].

## Background
The method was proposed by Bruckner and Gröller in 2007 as an improvement upon the curvature-controlled contour method introduced by Kindlmann et al. in 2003 [S1]. Kindlmann et al. originally proposed regulating contours based on normal curvature to fix thickness issues but noted the high cost of computing the geometry tensor [S1]. Bruckner and Gröller introduced the approximation using the angle between successive normals along the viewing ray to make the technique viable for direct volume rendering without pre-computation [S1].

## Sources
[S1] Style Transfer Functions for Illustrative Volume Rendering, https://doi.org/10.1111/j.1467-8659.2007.01095.x, fetched 2026-10-26
