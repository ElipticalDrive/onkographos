# VoISDF Volume Rendering and Adaptive Sampling

Also called: VolSDF Training, Volume Rendering of Neural Implicit Surfaces, Volume Rendering of Neural Implicit Surfaces training

## Overview
VoISDF (Volume Rendering of Neural Implicit Surfaces) is a neural volume rendering technique that models volume density as a function of a Signed Distance Function (SDF) to improve geometry reconstruction [S3, unofficial]. Unlike prior methods that model geometry as a function of density, VoISDF extracts the surface as the zero level-set of the learned SDF, providing a well-defined surface and inductive bias [S3, unofficial]. It employs an adaptive sampling algorithm based on a theoretical error bound for the opacity approximation, avoiding the need for a second network or random sampling artifacts [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of images with camera parameters. For each pixel $p$, a triplet $(I_p, \mathbf{c}_p, \mathbf{v}_p)$ is provided, where $I_p \in \mathbb{R}^3$ is intensity, $\mathbf{c}_p \in \mathbb{R}^3$ is camera location, and $\mathbf{v}_p \in \mathbb{R}^3$ is viewing direction [S3, unofficial].
*   **Outputs:** Rendered image intensity $I(\mathbf{c}, \mathbf{v})$ and reconstructed geometry (SDF) [S3, unofficial].

**Data Structures:**
The system consists of two Multi-Layer Perceptrons (MLPs) and two scalar learnable parameters [S3, unofficial]:
1.  **Geometry Network ($f_\varphi$):** Approximates the SDF $d(\mathbf{x})$ and a global geometry feature $\mathbf{z} \in \mathbb{R}^{256}$ [S3, unofficial]. Output: $(d(\mathbf{x}), \mathbf{z}(\mathbf{x})) \in \mathbb{R}^{1+256}$ [S3, unofficial].
2.  **Radiance Network ($L_\psi$):** Represents the scene's radiance field [S3, unofficial]. Input: position $\mathbf{x}$, normal $\mathbf{n}$, view direction $\mathbf{v}$, and feature $\mathbf{z}$ [S3, unofficial]. Output: color $\in \mathbb{R}^3$ [S3, unofficial].
3.  **Parameters:** $\alpha, \beta \in \mathbb{R}$ (density model parameters) [S3, unofficial]. In implementation, $\alpha = \beta^{-1}$ [S3, unofficial].

**Formulas:**
*   **SDF Definition:** $d_\Omega(\mathbf{x}) = (-1)^{\mathbf{1}_\Omega(\mathbf{x})} \min_{\mathbf{y} \in \mathcal{M}} \|\mathbf{x} - \mathbf{y}\|$, where $\mathbf{1}_\Omega$ is the indicator function for object space $\Omega$ and $\mathcal{M}$ is its boundary [S3, unofficial].
*   **Density Conversion:** $\sigma(\mathbf{x}) = \alpha \Psi_\beta(-d_\Omega(\mathbf{x}))$, where $\Psi_\beta$ is the Laplace CDF [S3, unofficial]:
    $$ \Psi_\beta(s) = \begin{cases} \frac{1}{2} \exp\left(-\frac{s}{\beta}\right) & \text{if } s \leq 0 \\ 1 - \frac{1}{2} \exp\left(-\frac{s}{\beta}\right) & \text{if } s > 0 \end{cases} $$
*   **Transmittance and Opacity:** $T(t) = \exp\left(-\int_0^t \sigma(\mathbf{x}(s)) ds\right)$, $O(t) = 1 - T(t)$ [S3, unofficial].
*   **Rendering Equation:** $I(\mathbf{c}, \mathbf{v}) = \int_0^\infty L(\mathbf{x}(t), \mathbf{n}(t), \mathbf{v}) \tau(t) dt$, where $\tau(t) = \sigma(\mathbf{x}(t))T(t)$ [S3, unofficial].
*   **Rectangle Rule Approximation:** For samples $\mathcal{T} = \{t_i\}_{i=1}^n$, let $\delta_i = t_{i+1} - t_i$ and $\sigma_i = \sigma(\mathbf{x}(t_i))$ [S3, unofficial]. For $t \in [t_k, t_{k+1}]$:
    $$ \hat{R}(t) = \sum_{i=1}^{k-1} \delta_i \sigma_i + (t - t_k) \sigma_k $$
    $$ \widehat{O}(t) = 1 - \exp\left(-\hat{R}(t)\right) $$
*   **Error Bound:** The bound on the derivative of density is $\left| \frac{d}{ds} \sigma(\mathbf{x}(s)) \right| \leq \frac{\alpha}{2\beta} \exp\left(-\frac{d_i^*}{\beta}\right)$, where $d_i^* = \min_{s \in [t_i, t_{i+1}], \mathbf{y} \notin B_i \cup B_{i+1}} \|\mathbf{x}(s) - \mathbf{y}\|$ and $B_i = \{\mathbf{x} \mid \|\mathbf{x} - \mathbf{x}(t_i)\| < |d_i|\}$ [S3, unofficial].
    The error bound for opacity approximation is:
    $$ B_{\mathcal{T}, \beta} = \max_{k \in [n-1]} \left\{ \exp\left(-\hat{R}(t_k)\right) \left( \exp(\hat{E}(t_{k+1})) - 1 \right) \right\} $$
    where $\hat{E}(t) = \frac{\alpha}{4\beta} \left( \sum_{i=1}^{k-1} \delta_i^2 e^{-\frac{d_i^*}{\beta}} + (t - t_k)^2 e^{-\frac{d_k^*}{\beta}} \right)$ [S3, unofficial].

**Parameters:**
*   $\beta$: Scale parameter. Typical value: 0.001 [S3, unofficial].
*   $\epsilon$: Error threshold. Typical value: 0.1 [S3, unofficial].
*   $n$: Initial uniform samples. Default: 128 [S3, unofficial].
*   $m$: Final samples for rendering. Default: 64 [S3, unofficial].
*   $M$: Maximum ray length [S3, unofficial].

**Algorithm Steps:**
1.  Initialize uniform sampling $\mathcal{T} = \mathcal{T}_0$ with $n=128$ points: $t_k = (k-1)\frac{M}{n-1}$ for $k \in [n]$ [S3, unofficial].
2.  Initialize $\beta_+ > \beta$ such that $B_{\mathcal{T},\beta_+} \leq \epsilon$ using Lemma 2: $\beta \geq \frac{\alpha M^2}{4(n-1) \log(1 + \epsilon)}$ [S3, unofficial].
3.  While $B_{\mathcal{T},\beta} > \epsilon$ and not max_iter (max 5 iterations):
    a. Upsample $\mathcal{T}$ by adding $n$ points, where the number of points per interval is proportional to its current error bound (Eq 14) [S3, unofficial].
    b. If $B_{\mathcal{T},\beta_+} < \epsilon$, find $\beta_\star \in (\beta, \beta_+)$ such that $B_{\mathcal{T},\beta_\star} = \epsilon$ using bisection (max 10 iterations), then update $\beta_+ \leftarrow \beta_\star$ [S3, unofficial].
4.  Estimate $\hat{O}$ using the final $\mathcal{T}$ and $\beta_+$ [S3, unofficial].
5.  Return $\mathcal{S}$ by generating $m=64$ fresh samples using inverse transform sampling with $\hat{O}^{-1}$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def laplace_cdf(s, beta):
    if s <= 0:
        return 0.5 * math.exp(-s / beta)
    else:
        return 1.0 - 0.5 * math.exp(-s / beta)

def compute_density(d_om, alpha, beta):
    return alpha * laplace_cdf(-d_om, beta)

def compute_R_hat(t, T, sigma_vals):
    k = 0
    for i in range(len(T) - 1):
        if t <= T[i+1]:
            k = i
            break
    integral = 0.0
    for i in range(k):
        delta = T[i+1] - T[i]
        integral += delta * sigma_vals[i]
    delta_curr = t - T[k]
    integral += delta_curr * sigma_vals[k]
    return integral

def compute_E_hat(t, T, sigma_vals, alpha, beta, d_star_vals):
    k = 0
    for i in range(len(T) - 1):
        if t <= T[i+1]:
            k = i
            break
    err_sum = 0.0
    for i in range(k):
        delta = T[i+1] - T[i]
        err_sum += delta**2 * math.exp(-d_star_vals[i] / beta)
    delta_curr = t - T[k]
    err_sum += delta_curr**2 * math.exp(-d_star_vals[k] / beta)
    return (alpha / (4.0 * beta)) * err_sum

def compute_global_bound(T, sigma_vals, alpha, beta, d_star_vals):
    max_bound = 0.0
    for k in range(len(T) - 1):
        R_k = compute_R_hat(T[k], T, sigma_vals)
        E_k1 = compute_E_hat(T[k+1], T, sigma_vals, alpha, beta, d_star_vals)
        bound = math.exp(-R_k) * (math.exp(E_k1) - 1.0)
        if bound > max_bound:
            max_bound = bound
    return max_bound

def adaptive_sampling(ray_origin, ray_direction, sdf_fn, alpha, beta, epsilon, M, n_init=128, m_final=64, max_iter=5):
    n = n_init
    T = [(k - 1) * M / (n - 1) for k in range(1, n + 1)]
    
    # Initialize beta_plus using Lemma 2 lower bound
    beta_plus = max(beta, (alpha * M**2) / (4.0 * (n - 1) * math.log(1.0 + epsilon)))
    
    def get_sigma_and_dstar(current_beta):
        sigma_vals = []
        d_star_vals = []
        for t in T:
            x = ray_origin + t * ray_direction
            d_om = sdf_fn(x)
            sigma_vals.append(compute_density(d_om, alpha, current_beta))
            # [G] Sources do not give exact computation for d_i^*. Placeholder used.
            d_star_vals.append(0.0)
        return sigma_vals, d_star_vals

    sigma_vals, d_star_vals = get_sigma_and_dstar(beta_plus)
    
    iteration = 0
    while compute_global_bound(T, sigma_vals, alpha, beta, d_star_vals) > epsilon and iteration < max_iter:
        # Upsample T by adding n points proportional to error bound
        interval_bounds = []
        for k in range(len(T) - 1):
            R_k = compute_R_hat(T[k], T, sigma_vals)
            E_k1 = compute_E_hat(T[k+1], T, sigma_vals, alpha, beta, d_star_vals)
            bound = math.exp(-R_k) * (math.exp(E_k1) - 1.0)
            interval_bounds.append(bound)
            
        total_bound = sum(interval_bounds)
        new_points = []
        for k in range(len(T) - 1):
            num_pts = max(1, round(n * interval_bounds[k] / total_bound))
            for i in range(1, num_pts + 1):
                t_new = T[k] + (T[k+1] - T[k]) * i / (num_pts + 1)
                new_points.append(t_new)
        T = sorted(T + new_points)
        
        sigma_vals, d_star_vals = get_sigma_and_dstar(beta_plus)
        
        if compute_global_bound(T, sigma_vals, alpha, beta_plus, d_star_vals) < epsilon:
            low, high = beta, beta_plus
            for _ in range(10):
                mid = (low + high) / 2.0
                sigma_mid = []
                for t in T:
                    x = ray_origin + t * ray_direction
                    d_om = sdf_fn(x)
                    sigma_mid.append(compute_density(d_om, alpha, mid))
                if compute_global_bound(T, sigma_mid, alpha, mid, d_star_vals) > epsilon:
                    low = mid
                else:
                    high = mid
            beta_plus = (low + high) / 2.0
            
        iteration += 1
        
    sigma_vals_final = []
    for t in T:
        x = ray_origin + t * ray_direction
        d_om = sdf_fn(x)
        sigma_vals_final.append(compute_density(d_om, alpha, beta_plus))
        
    R_hat_vals = [0.0]
    for i in range(len(T) - 1):
        delta = T[i+1] - T[i]
        R_hat_vals.append(R_hat_vals[-1] + delta * sigma_vals_final[i])
    O_hat_vals = [1.0 - math.exp(-r) for r in R_hat_vals]
    
    samples = []
    for _ in range(m_final):
        u = (iteration + 1) / (m_final + 1.0) # Deterministic pseudo-random for reproducibility
        t_sample = 0.0
        for i in range(len(O_hat_vals) - 1):
            if O_hat_vals[i] <= u <= O_hat_vals[i+1]:
                frac = (u - O_hat_vals[i]) / (O_hat_vals[i+1] - O_hat_vals[i])
                t_sample = T[i] + frac * (T[i+1] - T[i])
                break
        samples.append(t_sample)
        
    return samples
```

## Operating characteristics
*   **Time and Memory Complexity:** The method requires iterative upsampling of samples, which increases computational cost per ray compared to fixed sampling [S3, unofficial]. However, it avoids the overhead of training a second network for inverse CDF sampling [S3, unofficial].
*   **Measured Performance:** On the BlendedMVS dataset, VolSDF improves Chamfer distance by a mean of 51.8% compared to NeRF++ [S3, unofficial]. VolSDF's mean PSNR is 27.08, compared to NeRF++'s 27.55 [S3, unofficial].
*   **Strengths:** Disentangles geometry and appearance effectively [S3, unofficial]. Avoids salt and pepper artifacts caused by random sampling in NeRF and artifacts from fixed uniform sampling [S3, unofficial]. Does not require object masks for training, unlike IDR [S3, unofficial].
*   **Limitations:** High $\beta$ makes training harder but potentially more accurate; low $\beta$ makes training easier but may result in less accurate surface learning [S1, unofficial].

## Background
VoISDF was introduced in the paper "Volume Rendering of Neural Implicit Surfaces" [S3, unofficial]. It addresses the limitations of prior neural volume rendering methods that modeled geometry as a function of density, which often led to noisy, low-fidelity reconstructions [S3, unofficial]. By using an SDF-based density model, it provides a principled way to reconstruct the surface as the zero level-set [S3, unofficial].

## Sources
[S1] omkarchittar/Neural_Surfaces, https://github.com/omkarchittar/Neural_Surfaces, fetched 2026-10-26 (unofficial)
[S2] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S3] Volume Rendering of Neural Implicit Surfaces, https://proceedings.neurips.cc/paper_files/paper/2021/file/25e2a30f44898b9f3e978b1786dcd85c-Paper.pdf, fetched 2026-10-26 (unofficial)
