# Level-Set Method without Reinitialization

Also called: Li et al. Method, Variational Active Contour Method

## Overview
This method extracts local isosurfaces from unstructured point-based volume data by evolving a level-set function $\varphi$ to match the sign of the scalar field difference $f - f_{\text{iso}}$, eliminating the need for explicit reinitialization steps [S1, book]. It differs from its parent, the Variational Level-Set Method with Reinitialization, by incorporating a penalty term directly into the energy functional to maintain the signed distance property, thereby reducing computational overhead [S1, book].

## How it works
**Inputs and Outputs:**
*   **Input:** Unstructured point cloud data with scalar values $f$, target isovalue $f_{\text{iso}}$, initial level-set function $\varphi^0$, time step $\Delta t$, regularization parameter $\lambda$, penalty parameter $\mu$, and smoothing widths $\epsilon, \epsilon'$ [G].
*   **Output:** Evolved level-set function $\varphi$ defining the isosurface [G].

**Data Structures:**
*   $\varphi$: Scalar field defined on the domain $D$ [G].
*   $f$: Scalar field defined on the domain $D$ (interpolated from unstructured points) [G].
*   $\delta_\epsilon(\cdot)$: Regularized Dirac delta function with width $\epsilon$ [G].
*   $\text{sgn}_\epsilon(\cdot)$: Regularized sign function with width $\epsilon$ [G].
*   $\nabla$: Gradient operator [G].
*   $\nabla \cdot$: Divergence operator [G].

**Parameters:**
*   $\Delta t$: Time step. Typical value: $0.0025$ [S1, book].
*   $\epsilon$: Width for Dirac delta and sign function regularization. Typical value: $1.0$ [S1, book].
*   $\epsilon'$: Width for the regularization term in the curvature part. Typical value: $0.2$ [S1, book].
*   $\lambda$: Weight for the curvature regularization term. Typical value: $10^{-8}$ [S1, book].
*   $\mu$: Weight for the penalty term. Typical value: $10^{-6}$ [S1, book].

**Steps:**
1.  Initialize $\varphi^0$ on the domain $D$ [G].
2.  For each iteration $k = 0, 1, 2, \dots$:
    a. Compute the gradient $\nabla \varphi^k$ and its magnitude $|\nabla \varphi^k|$ [G].
    b. Compute the regularized Dirac delta $\delta_\epsilon(\varphi^k)$, $\delta_{\epsilon'}(\varphi^k)$, and the regularized sign function $\text{sgn}_\epsilon(\varphi^k)$ [G].
    c. Evaluate the scalar field difference term: $T_1 = \delta_\epsilon(\varphi^k) (\text{sgn}(f - f_{\text{iso}}) - \text{sgn}_\epsilon(\varphi^k))$ [G].
    d. Evaluate the curvature term: $T_2 = \lambda \delta_{\epsilon'}(\varphi^k) \nabla \cdot \left( \frac{\nabla \varphi^k}{|\nabla \varphi^k|} \right)$ [G].
    e. Evaluate the penalty term: $T_3 = \mu \nabla \cdot \left( (|\nabla \varphi^k| - 1) \frac{\nabla \varphi^k}{|\nabla \varphi^k|} \right)$ [G].
    f. Update the level-set function: $\varphi^{k+1} = \varphi^k + \Delta t (T_1 + T_2 + T_3)$ [S1, book].
3.  Stop when convergence criteria are met [G].

**Formulas:**
The core update equation is [S1, book]:
$$
\varphi^{k+1} = \varphi^k + \Delta t \left[ \delta_\epsilon(\varphi^k) (\text{sgn}(f - f_{\text{iso}}) - \text{sgn}_\epsilon(\varphi^k)) + \lambda \delta_{\epsilon'}(\varphi^k) \nabla \cdot \left( \frac{\nabla \varphi^k}{|\nabla \varphi^k|} \right) + \mu \nabla \cdot \left( (|\nabla \varphi^k| - 1) \frac{\nabla \varphi^k}{|\nabla \varphi^k|} \right) \right]
$$

The penalty term $E_3$ is defined as [S1, book]:
$$
E_3 = \frac{1}{2} \int_D (|\nabla \varphi(\mathbf{x})| - 1)^2 d\mathbf{x}
$$

Its associated Euler-Lagrange equation is [S1, book]:
$$
0 = -\nabla \cdot \left[ (|\nabla \varphi(\mathbf{x})| - 1) \frac{\nabla \varphi(\mathbf{x})}{|\nabla \varphi(\mathbf{x})|} \right]
$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def level_set_no_reinit(f, f_iso, phi, dt, epsilon, epsilon_prime, lambda_val, mu, max_iter):
    """
    Evolve level-set function phi to extract isosurface f_iso from scalar field f.
    No explicit reinitialization is performed.
    phi and f are 3D arrays on a uniform grid.
    """
    for k in range(max_iter):
        # 1. Gradient and magnitude (central differences, zero-gradient at boundaries)
        grad_x = np.zeros_like(phi); grad_y = np.zeros_like(phi); grad_z = np.zeros_like(phi)
        grad_x[1:-1] = (phi[2:] - phi[:-2]) / 2.0
        grad_y[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / 2.0
        grad_z[:, :, 1:-1] = (phi[:, :, 2:] - phi[:, :, :-2]) / 2.0
        
        mag_grad = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
        safe_mag = np.maximum(mag_grad, 1e-10)
        norm_x = grad_x / safe_mag; norm_y = grad_y / safe_mag; norm_z = grad_z / safe_mag

        # 2. Regularized Dirac delta and sign functions
        def dirac_delta(x, eps):
            return np.where(np.abs(x) <= eps, 1.0 / (2.0 * eps), 0.0)
        def sign_func(x, eps):
            return np.where(np.abs(x) <= eps, x / eps, np.sign(x))

        delta_eps = dirac_delta(phi, epsilon)
        delta_eps_p = dirac_delta(phi, epsilon_prime)
        sgn_eps = sign_func(phi, epsilon)

        # 3. Term 1: Data fitting
        sgn_exact = np.sign(f - f_iso)
        term1 = delta_eps * (sgn_exact - sgn_eps)

        # 4. Term 2: Curvature regularization
        div_norm = np.zeros_like(phi)
        div_norm[1:-1] += (norm_x[2:] - norm_x[:-2]) / 2.0
        div_norm[:, 1:-1] += (norm_y[:, 2:] - norm_y[:, :-2]) / 2.0
        div_norm[:, :, 1:-1] += (norm_z[:, :, 2:] - norm_z[:, :, :-2]) / 2.0
        term2 = lambda_val * delta_eps_p * div_norm

        # 5. Term 3: Penalty term
        pen_x = (mag_grad - 1.0) * norm_x
        pen_y = (mag_grad - 1.0) * norm_y
        pen_z = (mag_grad - 1.0) * norm_z
        div_pen = np.zeros_like(phi)
        div_pen[1:-1] += (pen_x[2:] - pen_x[:-2]) / 2.0
        div_pen[:, 1:-1] += (pen_y[:, 2:] - pen_y[:, :-2]) / 2.0
        div_pen[:, :, 1:-1] += (pen_z[:, :, 2:] - pen_z[:, :, :-2]) / 2.0
        term3 = mu * div_pen

        # 6. Update
        phi = phi + dt * (term1 + term2 + term3)
        
    return phi
```

**Edge Cases and Pitfalls:**
*   **Time Step Stability:** The time step $\Delta t$ must be significantly smaller than in the standard reinitialization method (e.g., $0.0025$ vs $1.25$) to ensure stability [S1, book].
*   **Parameter Sensitivity:** The penalty parameter $\mu$ and regularization parameter $\lambda$ must be carefully tuned [G].
*   **Precision:** Numerical precision in computing gradients and divergences is critical, especially near the zero level set [G].

## Subtopics

### Variational Level-Set Method with Reinitialization
The parent method that uses explicit reinitialization steps to maintain the signed distance property. Choose this when computational cost of reinitialization is acceptable and simpler implementation is preferred. [Variational Level-Set Method with Reinitialization](24218-variational-level-set-method-with-reinitialization.md)

## Operating characteristics
*   **Time Complexity:** Each iteration involves gradient, divergence, and regularization computations, similar to the standard level-set method [G]. The elimination of explicit reinitialization reduces the number of operations per iteration [G]. The total number of iterations may be higher due to the smaller time step [S1, book].
*   **Memory Complexity:** Requires storage for $\varphi$, $f$, and their gradients [G].
*   **Measured Performance:** On a dataset with 2.5M samples, one iteration took about 15s. The final average distance between isopoints and the exact isosurface was $\approx 0.14$ (average sample distance $\sim 1$, object size $\sim 90$) [S1, book].
*   **Strengths:** Eliminates costly reinitialization routine; stable to topology changes [S1, book].
*   **Limitations:** Requires smaller time steps, potentially increasing total iteration count; parameter tuning ($\mu, \lambda$) is critical [S1, book].
*   **When to Use:** When reinitialization is a bottleneck and stability is maintained with smaller time steps [G].
*   **When Not to Use:** When real-time performance is critical and the overhead of smaller time steps is prohibitive [G].

## Background
The method was proposed by Li et al. as a new variational formulation for active contours [S1, book]. It aims to make the algorithm more efficient by eliminating the costly reinitialization routine [S1, book]. It has been tested on problems involving smooth isosurfaces and is stable to topology changes [S1, book].

## Sources
[S1] Variational Level-Set Detection of Local Isosurfaces from Unstructured Point-based Volume Data, https://doi.org/10.4230/dfu.vol2.sciviz.2011.222, fetched 2026-10-29 (book)
