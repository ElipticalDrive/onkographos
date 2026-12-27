# Ellipsoid-Ray Intersection and Gradient Computation

Also called: Ellipsoid-Ray Intersection, Gradient Computation via Ellipsoid Intersection

## Overview
This method computes the intersection between a ray and a 3D Gaussian by solving a quadratic equation that defines the ray's intersection with an ellipsoid scaled by a constant of 9 [S1]. It solves the problem of differentiable ray-primitive intersection for Gaussian splatting in radio-frequency (RF) synthesis, providing both the intersection probability and the gradients required for backpropagation through the Gaussian mean parameter $\mu$ [S1]. It builds on [Ray-Gaussian Intersection via Confidence Ellipsoid](24176-ray-gaussian-intersection-via-confidence-ellipsoid.md) [S1].

## How it works
**Inputs:**
- Ray origin $\mathbf{l}_{\text{rx}}$ (3D vector) [S1].
- Ray direction $\hat{\mathbf{v}}$ (unit 3D vector) [S1].
- Gaussian mean $\mu$ (3D vector) [S1].
- Gaussian covariance $\Sigma$ (3x3 symmetric positive-definite matrix) [S1].
- Receiver radius $r_{\text{rx}}$ (scalar) [S1].

**Outputs:**
- Intersection point $\mathbf{x}_{\text{intr}}$ (3D vector) [S1].
- Intersection probability $p_{\text{intr}}$ (scalar) [S1].
- Gradient of loss $\mathcal{L}$ with respect to $\mu$, $\frac{\partial \mathcal{L}}{\partial \mu}$ (3D vector) [S1].

**Data Structures:**
- Vectors are 3-element arrays [S1].
- Matrices are 3x3 arrays [S1].
- $\Sigma^{-1}$ is precomputed or computed on the fly [G].

**Steps:**

1.  **Compute Quadratic Coefficients:**
    Calculate coefficients $A$, $B$, and $C$ for the quadratic equation $Ad^2 + 2Bd + (C - 9) = 0$ [S1]:
    $$
    A = \hat{\mathbf{v}}^\top \Sigma^{-1} \hat{\mathbf{v}}
    $$
    $$
    B = \hat{\mathbf{v}}^\top \Sigma^{-1} (\mathbf{l}_{\text{rx}} - \mu)
    $$
    $$
    C = (\mathbf{l}_{\text{rx}} - \mu)^\top \Sigma^{-1} (\mathbf{l}_{\text{rx}} - \mu)
    $$

2.  **Solve for Intersection Distances:**
    Compute the discriminant $\Delta = B^2 - A(C - 9)$ [S1].
    Compute the two candidate distances $d_1$ and $d_2$:
    $$
    d_{1,2} = \frac{-B \pm \sqrt{\Delta}}{A}
    $$

3.  **Determine Intersection Point:**
    Compute the candidate intersection points:
    $$
    \mathbf{x}_1 = \mathbf{l}_{\text{rx}} + d_1 \hat{\mathbf{v}}, \quad \mathbf{x}_2 = \mathbf{l}_{\text{rx}} + d_2 \hat{\mathbf{v}}
    $$
    Check for valid intersection: if there exists a $d \in \{d_1, d_2\}$ such that $d \geq r_{\text{rx}}$, use the corresponding $\mathbf{x}$ as $\mathbf{x}_{\text{intr}}$ [S1].
    If no valid $d$ exists, compute the fallback intersection point as the midpoint:
    $$
    \mathbf{x}_{\text{intr}} = \frac{\mathbf{x}_1 + \mathbf{x}_2}{2} = \mathbf{l}_{\text{rx}} + \frac{d_1 + d_2}{2} \hat{\mathbf{v}}
    $$
    [S1].

4.  **Compute Intersection Probability:**
    Evaluate the multivariate Gaussian PDF at $\mathbf{x}_{\text{intr}}$:
    $$
    p_{\text{intr}} = \frac{1}{(2\pi)^{3/2} |\Sigma|^{1/2}} \exp \left( -\frac{1}{2} (\mathbf{x}_{\text{intr}} - \mu)^\top \Sigma^{-1} (\mathbf{x}_{\text{intr}} - \mu) \right)
    $$
    [S1].

5.  **Compute Gradients:**
    To backpropagate through $\mu$, compute the following partial derivatives [S1]:

    a.  **Direct Gradients of $p_{\text{intr}}$:**
        $$
        \frac{\partial p_{\text{intr}}}{\partial \mathbf{x}_{\text{intr}}} = -p_{\text{intr}} \cdot \Sigma^{-1}(\mathbf{x}_{\text{intr}} - \mu)
        $$
        $$
        \frac{\partial p_{\text{intr}}}{\partial \mu} \Big|_{\text{direct}} = p_{\text{intr}} \cdot \Sigma^{-1}(\mathbf{x}_{\text{intr}} - \mu)
        $$

    b.  **Gradients of Coefficients $B$ and $C$ w.r.t $\mu$:**
        $$
        \frac{\partial B}{\partial \mu} = -\Sigma^{-1} \hat{\mathbf{v}}
        $$
        $$
        \frac{\partial C}{\partial \mu} = -2\Sigma^{-1}(\mathbf{l}_{\text{rx}} - \mu)
        $$

    c.  **Gradients of Distances $d_{1,2}$ w.r.t $\mu$:**
        Let $\Delta = B^2 - A(C - 9)$.
        $$
        \frac{\partial d_{1,2}}{\partial \mu} = \frac{-\frac{\partial B}{\partial \mu} \pm \frac{1}{2\sqrt{\Delta}} \left( 2B \frac{\partial B}{\partial \mu} - A \frac{\partial C}{\partial \mu} \right)}{A}
        $$
        [S1].

    d.  **Gradient of Intersection Point w.r.t $\mu$:**
        $$
        \frac{\partial \mathbf{x}_{\text{intr}}}{\partial \mu} = \frac{1}{2} \left( \frac{\partial d_1}{\partial \mu} + \frac{\partial d_2}{\partial \mu} \right) \hat{\mathbf{v}}
        $$
        [S1].

    e.  **Total Gradient of $p_{\text{intr}}$ w.r.t $\mu$:**
        Using the chain rule:
        $$
        \frac{\partial p_{\text{intr}}}{\partial \mu} = \frac{\partial p_{\text{intr}}}{\partial \mathbf{x}_{\text{intr}}} \cdot \frac{\partial \mathbf{x}_{\text{intr}}}{\partial \mu} + \frac{\partial p_{\text{intr}}}{\partial \mu} \Big|_{\text{direct}}
        $$
        [S1].

    f.  **Gradient of Loss:**
        $$
        \frac{\partial \mathcal{L}}{\partial \mu} = \frac{\partial \mathcal{L}}{\partial p_{\text{intr}}} \cdot \frac{\partial p_{\text{intr}}}{\partial \mu}
        $$
        [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def ellipsoid_ray_intersection_and_gradient(l_rx, v_hat, mu, Sigma_inv, det_Sigma, r_rx, dL_dp_intr):
    """
    Computes intersection and gradient for ellipsoid-ray intersection.
    
    Args:
        l_rx: Ray origin (3,)
        v_hat: Ray direction (3,)
        mu: Gaussian mean (3,)
        Sigma_inv: Inverse covariance matrix (3,3)
        det_Sigma: Determinant of covariance matrix (scalar)
        r_rx: Receiver radius (scalar)
        dL_dp_intr: Gradient of loss w.r.t intersection probability (scalar)
        
    Returns:
        x_intr: Intersection point (3,)
        p_intr: Intersection probability (scalar)
        dL_dmu: Gradient of loss w.r.t mean (3,)
    """
    # Step 1: Compute coefficients
    diff = l_rx - mu
    A = v_hat @ Sigma_inv @ v_hat
    B = v_hat @ Sigma_inv @ diff
    C = diff @ Sigma_inv @ diff
    
    # Step 2: Solve quadratic
    discriminant = B**2 - A * (C - 9)
    sqrt_disc = np.sqrt(max(0.0, discriminant))
    
    d1 = (-B + sqrt_disc) / A
    d2 = (-B - sqrt_disc) / A
        
    # Step 3: Determine intersection point
    x1 = l_rx + d1 * v_hat
    x2 = l_rx + d2 * v_hat
    
    # Check valid intersection
    valid_d1 = d1 >= r_rx
    valid_d2 = d2 >= r_rx
    
    if valid_d1:
        x_intr = x1
    elif valid_d2:
        x_intr = x2
    else:
        # Fallback: midpoint
        x_intr = (x1 + x2) / 2
        
    # Step 4: Compute probability
    exponent = -0.5 * (x_intr - mu) @ Sigma_inv @ (x_intr - mu)
    p_intr = (1.0 / ((2 * np.pi)**1.5 * np.sqrt(det_Sigma))) * np.exp(exponent)
    
    # Step 5: Compute gradients
    # Direct gradients
    grad_p_x = -p_intr * (Sigma_inv @ (x_intr - mu))
    grad_p_mu_direct = p_intr * (Sigma_inv @ (x_intr - mu))
    
    # Gradients of B and C w.r.t mu
    grad_B_dmu = -Sigma_inv @ v_hat
    grad_C_dmu = -2 * Sigma_inv @ diff
    
    # Gradients of d1 and d2 w.r.t mu
    term = (2 * B * grad_B_dmu - A * grad_C_dmu) / (2 * sqrt_disc)
    grad_d1_dmu = (-grad_B_dmu + term) / A
    grad_d2_dmu = (-grad_B_dmu - term) / A
        
    # Gradient of x_intr w.r.t mu
    # The source notation is a vector, but backprop requires the Jacobian (outer product)
    d_alpha_dmu = 0.5 * (grad_d1_dmu + grad_d2_dmu)
    J_x_mu = np.outer(v_hat, d_alpha_dmu)
    
    # Chain rule: grad_p_x is (1x3), J_x_mu is (3x3) -> result (1x3)
    grad_p_via_x = (grad_p_x.reshape(1, -1) @ J_x_mu).flatten()
    
    # Total gradient
    grad_p_mu = grad_p_via_x + grad_p_mu_direct
    
    # Final loss gradient
    dL_dmu = dL_dp_intr * grad_p_mu
    
    return x_intr, p_intr, dL_dmu
```

**Parameters:**
- $r_{\text{rx}}$: Receiver radius [S1].
- Learning rate $\eta_\mu$: Not given in the sources. [S1]

**Edge Cases and Pitfalls:**
- **No Intersection:** If no valid $d \geq r_{\text{rx}}$ exists, the fallback midpoint is used [S1].
- **Precision:** Floating-point precision issues may arise in computing $\Sigma^{-1}$ and determinants [G]. Ensure $\Sigma$ is positive-definite before inversion. [G]

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] GSRF: Complex-Valued 3D Gaussian Splatting for Efficient Radio-Frequency Data Synthesis, https://doi.org/10.52202/085713-2119, fetched 2026-11-03
