# Inverse Rendering with Monte Carlo Path Tracing

Also called: Gradient-based Inverse Rendering via MC Path Tracing, MC Inverse Rendering

## Overview
Inverse rendering with Monte Carlo (MC) path tracing estimates unknown scene parameters $\mathcal{M}$ by minimizing the difference between rendered images and ground-truth measurements using gradient descent [S1, unofficial]. It differs from forward rendering by computing gradients of the path integral with respect to scene parameters, allowing iterative optimization of material properties or geometry [S1, unofficial]. This method builds on [Monte Carlo Estimation of Differentiable Path Integrals](10814-monte-carlo-estimation-of-differentiable-path-integrals.md) by applying the derived gradient estimators to an optimization loop [S1, unofficial].

## How it works
**Inputs:**
- $\mathbf{I}^{\text{gt}}$: A set of $N_d$ ground-truth measurements (images or sensor readings) [S1, unofficial].
- $\alpha$: Step size (learning rate) for gradient descent [S1, unofficial].
- $\mathcal{M}^0$: Initial estimate of the scene parameters [S1, unofficial].
- $N$: Number of light paths sampled per measurement [S1, unofficial].
- $\mathcal{T}$: Total number of optimization iterations [S1, unofficial].

**Outputs:**
- $\hat{\mathcal{M}}$: The estimated scene parameters after $\mathcal{T}$ iterations [S1, unofficial].

**Data Structures:**
- $\mathcal{M}$: A vector or grid representing the unknown parameters. In scattering tomography, $\mathcal{M} = [\beta_1^c, \dots, \beta_{N_u}^c]$ represents the total extinction coefficients of cloud droplets in a discrete grid, where $N_u$ is the number of voxels [S1, unofficial].
- $\bar{\mathbf{x}}^i$: A sampled light path in path space $\mathcal{P}$ [S1, unofficial].
- $\mu_d(\bar{\mathbf{x}} | \mathcal{M})$: The probability density function (PDF) for sampling path $\bar{\mathbf{x}}$ for measurement $d$ given parameters $\mathcal{M}$ [S1, unofficial].
- $f_d(\bar{\mathbf{x}} | \mathcal{M})$: The path contribution function (scattering contribution function, SCF) for path $\bar{\mathbf{x}}$ and measurement $d$ [S1, unofficial].
- $S_{v,d}(\bar{\mathbf{x}} | \mathcal{M})$: The partial derivative of the SCF with respect to parameter $m_v$ (the $v$-th component of $\mathcal{M}$) [S1, unofficial].

**Formulas:**
1.  **Forward Model Estimation:** The rendered image for measurement $d$ is estimated as [S1, unofficial]:
    $$ \hat{\mathcal{F}}_d(\mathcal{M}) \triangleq \frac{1}{N} \sum_{i=1}^N \frac{f_d(\bar{\mathbf{x}}^i | \mathcal{M})}{\mu_d(\bar{\mathbf{x}}^i | \mathcal{M})} $$
2.  **Gradient Estimation:** The gradient of the forward model with respect to parameter $m_v$ is estimated as [S1, unofficial]:
    $$ \frac{\partial \hat{\mathcal{F}}_d(\mathcal{M})}{\partial m_v} \triangleq \frac{1}{N} \sum_{i=1}^N \frac{f_d(\bar{\mathbf{x}}^i | \mathcal{M}) \cdot S_{v,d}(\bar{\mathbf{x}}^i | \mathcal{M})}{\mu_d(\bar{\mathbf{x}}^i | \mathcal{M})} $$
3.  **Loss Gradient:** The gradient of the loss function $\hat{\mathcal{L}}(\mathcal{M} | \mathbf{I}^{\text{gt}})$ with respect to $m_v$ is [S1, unofficial]:
    $$ \frac{\partial \hat{\mathcal{L}}(\mathcal{M} | \mathbf{I}^{\text{gt}})}{\partial m_v} = \sum_{d=1}^{N_d} [\hat{\mathcal{F}}_d(\mathcal{M}) - \mathbf{I}_d^{\text{gt}}] \frac{\partial \hat{\mathcal{F}}_d(\mathcal{M})}{\partial m_v} $$

**Algorithm Steps:**
1.  Initialize scene parameters $\mathcal{M}^0$ [S1, unofficial].
2.  For each iteration $t = 1, 2, \dots, \mathcal{T}$:
    a.  For each measurement $d \in \{1, \dots, N_d\}$:
        i.  Sample $N$ light paths $\{\bar{\mathbf{x}}^i\}_{i=1}^N$ according to the current parameters: $\{\bar{\mathbf{x}}^i\}_{i=1}^N \sim \mu_d(\bar{\mathbf{x}} | \mathcal{M}^t)$ [S1, unofficial].
        ii. Compute the forward simulation estimate $I_d^{(t)} \leftarrow \hat{\mathcal{F}}_d(\mathcal{M}^t)$ using the sampled paths [S1, unofficial].
    b.  For each unknown parameter $v = 1, 2, \dots, N_u$:
        i.  Compute the gradient estimate $\mathcal{G}_v \leftarrow \frac{\partial \hat{\mathcal{F}}(\mathcal{M}^t)}{\partial m_v}$ using the sampled paths and the derivative of the SCF $S_{v,d}$ [S1, unofficial].
        ii. Update the parameter: $m_v^{(t+1)} \leftarrow m_v^{(t)} - \alpha \cdot \sum_{d=1}^{N_d} (I_d^{(t)} - I_d^{\text{gt}}) \mathcal{G}_v$ [S1, unofficial].
3.  Return $\mathcal{M}^{(\mathcal{T})}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mc_inverse_rendering(I_gt, alpha, M_init, N, T, N_d, N_u):
    """
    I_gt: List of N_d ground-truth measurements.
    alpha: Step size.
    M_init: Initial parameters M^0.
    N: Number of light paths per measurement.
    T: Number of iterations.
    N_d: Number of measurements.
    N_u: Number of unknown parameters.
    """
    # Path sampling, f_d, mu_d, and S_v_d are provided by the differentiable forward path tracer [G]
    M = M_init
    for t in range(1, T + 1):
        I_current = [0.0] * N_d
        paths = [None] * N_d
        for d in range(N_d):
            # Sample N light paths from mu_d(x|M^t)
            paths[d] = [sample_path(mu_d, M) for _ in range(N)]
            # Forward model estimation (Eq 47)
            I_current[d] = sum(f_d(x, M) / mu_d(x, M) for x in paths[d]) / N
        for v in range(N_u):
            grad_sum = 0.0
            for d in range(N_d):
                # Gradient estimation (Eq 46)
                grad_d = sum(f_d(x, M) * S_v_d(x, M, v) / mu_d(x, M) for x in paths[d]) / N
                error = I_current[d] - I_gt[d]
                grad_sum += error * grad_d
            M[v] = M[v] - alpha * grad_sum
    return M
```

**Edge Cases and Pitfalls:**
-   **Numerical Stability:** The gradient estimator divides by the sampling PDF $\mu_d$. If $\mu_d$ approaches zero where the SCF derivative is non-zero, the estimator can become numerically unstable [G].
-   **Degenerate Input:** The method requires a differentiable forward path tracer capable of evaluating $f_d$ and $S_{v,d}$. If the forward renderer lacks analytic derivatives for certain scene parameters, the gradient cannot be computed directly [G].
-   **Missing Implementation Details:** Specific variance reduction techniques or boundary derivative implementations are not given in the sources [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** Not given in the sources [S1, unofficial].
-   **Memory Complexity:** Not given in the sources [S1, unofficial].
-   **Strengths:** General framework applicable to various inverse problems; leverages existing forward path tracers [S1, unofficial].
-   **Limitations:** Computationally expensive due to repeated path sampling and gradient estimation for each parameter [S1, unofficial].
-   **When to Use:** When a differentiable forward renderer is available and the number of parameters is manageable; suitable for scattering tomography and material estimation [S1, unofficial].

## Background
-   **Origin:** The method is presented in "Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths" [S1, unofficial].
-   **History:** It extends the path integral formulation of rendering to inverse problems by differentiating the path integral with respect to scene parameters [S1, unofficial].
-   **Applications:** Scattering tomography, where cloud extinction coefficients are estimated from measurements [S1, unofficial].

## Sources
[S1] Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths, https://doi.org/10.48550/arxiv.2110.00085, fetched 2026-10-26 (unofficial)
