# Ray-splat Intersection with Numerical Stabilization

Also called: Linear Fallback for Ray-Gaussian Intersection, Stable Ray-Gaussian Intersection

## Overview
This method computes the intersection depths between camera rays and quadric splats while providing a numerically stable fallback when the quadratic coefficient of the intersection equation approaches zero [S1]. It solves the problem of floating-point overflow (NaN/Inf) that occurs during backpropagation or rendering when the quadric surface is nearly flat or the ray is nearly perpendicular to the $s_1 \times s_2$ plane [S1]. It differs from [Ray-Splat Intersection](6816-ray-splat-intersection.md) by explicitly handling the degenerate case where the standard quadratic formula becomes unstable [S1].

## How it works
**Inputs:**
- Camera center in Gaussian local coordinates: $\hat{\mathbf{o}} = [\hat{o}^1, \hat{o}^2, \hat{o}^3]^T$ [S1].
- Ray direction in Gaussian local coordinates: $\hat{\mathbf{r}} = [\hat{r}^1, \hat{r}^2, \hat{r}^3]^T$ [S1].
- Quadric parameters: $s_1, s_2, s_3$ (scale/shape parameters defining the quadric surface) [S1].

**Outputs:**
- Intersection depth $t$ [S1].

**Data Structures:**
- Standard floating-point vectors for $\hat{\mathbf{o}}$ and $\hat{\mathbf{r}}$ [S1].
- Scalar floats for $s_1, s_2, s_3$ and coefficients $A, B, C$ [S1].

**Steps:**

1.  **Formulate the Ray Equation:**
    The ray in the Gaussian coordinate system is defined as:
    $$ \hat{\mathbf{x}}(t) = \begin{bmatrix} \hat{o}^1 + t\hat{r}^1 \\ \hat{o}^2 + t\hat{r}^2 \\ \hat{o}^3 + t\hat{r}^3 \end{bmatrix} $$
    where $t$ denotes the depth [S1].

2.  **Compute Quadratic Coefficients:**
    Substitute the ray equation into the quadric surface equation to form $At^2 + Bt + C = 0$ [S1]. The coefficients are derived as follows [S1]:
    $$ A = \frac{\text{sign}(s_1)}{s_1^2} (\hat{r}^1)^2 + \frac{\text{sign}(s_2)}{s_2^2} (\hat{r}^2)^2 $$
    $$ B = \frac{\text{sign}(s_1)}{s_1^2} 2\hat{o}^1\hat{r}^1 + \frac{\text{sign}(s_2)}{s_2^2} 2\hat{o}^2\hat{r}^2 - \frac{1}{s_3}\hat{r}^3 $$
    $$ C = \frac{\text{sign}(s_1)}{s_1^2} (\hat{o}^1)^2 + \frac{\text{sign}(s_2)}{s_2^2} (\hat{o}^2)^2 - \frac{1}{s_3}\hat{o}^3 $$

3.  **Check for Numerical Stability:**
    Evaluate the magnitude of the quadratic coefficient $A$ [S1]. If $|A| < \epsilon$ (where $\epsilon = 10^{-6}$), the surface is nearly flat relative to the ray, or the ray is nearly perpendicular to the $s_1 \times s_2$ plane [S1]. In this case, ignore the quadratic term and solve the linear equation $Bt + C = 0$ [S1].
    -   **Linear Solution:**
        $$ t = -\frac{C}{B} $$
        Geometrically, this represents the intersection with the tangent plane at the point where the perpendicular from the camera center meets the quadric surface [S1].

4.  **Solve Quadratic Equation (if $|A| \ge \epsilon$):**
    If the condition in Step 3 is not met, compute the discriminant $\Delta = B^2 - 4AC$ [G].
    -   If $\Delta < 0$, there is no real intersection [G].
    -   If $\Delta \ge 0$, compute the roots using the stable quadratic formula [S1]:
        $$ t_{n,f} = \frac{-B \pm \text{sign}(A) \cdot \sqrt{B^2 - 4AC}}{2A} $$
        Select the appropriate root (e.g., the smallest positive $t$ for front intersection) based on the rendering context [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_splat_intersection_stable(o_hat, r_hat, s1, s2, s3, epsilon=1e-6):
    """
    Compute ray-splat intersection with numerical stabilization.
    
    Args:
        o_hat: Camera center [o^1, o^2, o^3] (0-based indexing maps to 1-based math)
        r_hat: Ray direction [r^1, r^2, r^3]
        s1, s2, s3: Quadric shape parameters
        epsilon: Threshold for linear fallback
        
    Returns:
        t: Intersection depth. Returns None if no intersection.
    """
    # Guard against division by zero in scale parameters [G]
    if s1 == 0.0 or s2 == 0.0 or s3 == 0.0:
        return None
        
    # Step 2: Compute coefficients A, B, C [S1]
    sign_s1 = 1.0 if s1 >= 0.0 else -1.0
    sign_s2 = 1.0 if s2 >= 0.0 else -1.0
    
    inv_s1_sq = sign_s1 / (s1 ** 2)
    inv_s2_sq = sign_s2 / (s2 ** 2)
    inv_s3 = 1.0 / s3
    
    A = inv_s1_sq * (r_hat[0] ** 2) + inv_s2_sq * (r_hat[1] ** 2)
    B = inv_s1_sq * 2.0 * o_hat[0] * r_hat[0] + inv_s2_sq * 2.0 * o_hat[1] * r_hat[1] - inv_s3 * r_hat[2]
    C = inv_s1_sq * (o_hat[0] ** 2) + inv_s2_sq * (o_hat[1] ** 2) - inv_s3 * o_hat[2]
    
    # Step 3: Check stability [S1]
    if abs(A) < epsilon:
        if abs(B) < epsilon:
            # Degenerate case: B is also near zero.
            # If C is also near zero, ray lies on surface; otherwise no intersection. [G]
            return None
        # Linear fallback: t = -C / B [S1]
        return -C / B
    
    # Step 4: Quadratic solution [S1]
    discriminant = B * B - 4 * A * C
    
    if discriminant < 0:
        return None
        
    sqrt_disc = math.sqrt(discriminant)
    sign_A = 1.0 if A >= 0.0 else -1.0
    
    # Stable quadratic formula [S1]
    t1 = (-B + sign_A * sqrt_disc) / (2 * A)
    t2 = (-B - sign_A * sqrt_disc) / (2 * A)
    
    # Return the smallest positive root (front intersection) [G]
    candidates = [t for t in (t1, t2) if t > 0.0]
    return min(candidates) if candidates else None
```

**Parameters:**
-   $\epsilon = 10^{-6}$: Threshold for switching to linear fallback [S1].

**Edge Cases and Pitfalls:**
-   **Numerical Overflow:** When $|A|$ is very small, the denominator $2A$ in the quadratic formula causes floating-point overflow, resulting in NaN or Inf values, particularly during backpropagation [S1].
-   **Degenerate Geometry:** Small $|A|$ corresponds to the quadric surface being nearly flat or the ray being almost perpendicular to the $s_1 \times s_2$ plane [S1].
-   **Division by Zero:** If both $A$ and $B$ are near zero in the linear fallback branch, the solution is undefined [G].
-   **Approximation Error:** It intersects the tangent plane rather than the quadric surface [S1].

## Operating characteristics
-   **Time Complexity:** $O(1)$ per splat [G].
-   **Memory Complexity:** $O(1)$ [G].
-   **Strengths:** Prevents NaN/Inf errors during training (backpropagation) and rendering when rays are nearly parallel to the principal axes of the quadric [S1]. Ensures stable gradients [G].
-   **Limitations:** The linear fallback is an approximation [S1]. It intersects the tangent plane rather than the quadric surface [S1]. This introduces a small geometric error when $|A|$ is small but non-zero [S1].
-   **When to use:** Always use this variant over the standard quadratic solver when implementing Quadratic Gaussian Splatting to ensure training stability [S1].
-   **When not to use:** If the quadric parameters are guaranteed to never result in small $|A|$ (e.g., very thick splats viewed from far away), the standard solver may suffice, but the stabilization cost is minimal [G].

## Background
The method was introduced in "Quadratic Gaussian Splatting: High Quality Surface Reconstruction with Second-Order Geometric Primitives" (2025) [S1]. It addresses the numerical instability inherent in solving the quadratic intersection equation for quadric primitives, which is a core component of Quadratic Gaussian Splatting [S1]. The linear fallback is derived from the geometric interpretation of the intersection with the tangent plane at the point closest to the camera center in the horizontal plane [S1].

## Sources
[S1] Quadratic Gaussian Splatting: High Quality Surface Reconstruction with Second-Order Geometric Primitives, https://doi.org/10.1109/ICCV51701.2025.02624, fetched 2026-10-30
