# VoISDF Volume Rendering and Adaptive Sampling

Also called: VolSDF Training, Volume Rendering of Neural Implicit Surfaces, Volume Rendering of Neural Implicit Surfaces training

## Overview
VoISDF (Volume Rendering of Neural Implicit Surfaces) is a neural volume rendering method that models volume density as a transformed Signed Distance Function (SDF) to improve geometry reconstruction [S3, unofficial]. Unlike prior methods that extract geometry from an arbitrary level set of a generic density MLP, VoISDF extracts the surface as the zero level-set of the learned SDF, providing a well-defined surface and inductive bias [S3, unofficial]. It employs an adaptive sampling algorithm based on a theoretical error bound for the opacity approximation, avoiding the need for a second network or random sampling artifacts [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A collection of images with camera parameters. For each pixel $p$, the input is a triplet $(I_p, \mathbf{c}_p, \mathbf{v}_p)$, where $I_p \in \mathbb{R}^3$ is the intensity, $\mathbf{c}_p \in \mathbb{R}^3$ is the camera location, and $\mathbf{v}_p \in \mathbb{R}^3$ is the viewing direction [S3, unofficial].
*   **Output:** Rendered image intensity $I(\mathbf{c}, \mathbf{v})$ and a reconstructed 3D surface defined by $d_\Omega(\mathbf{x}) = 0$ [S3, unofficial].

**Data Structures:**
The system consists of two Multi-Layer Perceptrons (MLP) and two scalar learnable parameters [S3, unofficial]:
1.  **Geometry Network ($f_\varphi$):** Approximates the SDF $d(\mathbf{x})$ and a global geometry feature $\mathbf{z} \in \mathbb{R}^{256}$. Output: $(d(\mathbf{x}), \mathbf{z}(\mathbf{x})) \in \mathbb{R}^{1+256}$ [S3, unofficial].
2.  **Radiance Network ($L_\psi$):** Represents the scene's radiance field. Input: position $\mathbf{x}$, normal $\mathbf{n}$, view direction $\mathbf{v}$, and feature $\mathbf{z}$. Output: color $\in \mathbb{R}^3$ [S3, unofficial].
3.  **Parameters:** $\alpha, \beta \in \mathbb{R}$ (scalar learnable parameters). In implementation, $\alpha = \beta^{-1}$ is often chosen [S3, unofficial].
4.  **Positional Encoding:** Exploited for position $\mathbf{x}$ and view direction $\mathbf{v}$ in both networks [S3, unofficial].

**Formulas:**
*   **SDF Definition:** $d_\Omega(\mathbf{x}) = (-1)^{\mathbf{1}_\Omega(\mathbf{x})} \min_{\mathbf{y} \in \mathcal{M}} \|\mathbf{x} - \mathbf{y}\|$, where $\mathbf{1}_\Omega$ is the indicator function for object space $\Omega$ and $\mathcal{M}$ is its boundary [S3, unofficial].
*   **Density from SDF:** $\sigma(\mathbf{x}) = \alpha \Psi_\beta(-d_\Omega(\mathbf{x}))$, where $\Psi_\beta$ is the CDF of the Laplace distribution [S3, unofficial]:
    $$
    \Psi_\beta(s) = \begin{cases} \frac{1}{2} \exp\left(-\frac{s}{\beta}\right) & \text{if } s \leq 0 \\ 1 - \frac{1}{2} \exp\left(-\frac{s}{\beta}\right) & \text{if } s > 0 \end{cases}
    $$
*   **Transmittance and Opacity:** Along a ray $\mathbf{x}(t) = \mathbf{c} + t\mathbf{v}$, transmittance is $T(t) = \exp\left(-\int_0^t \sigma(\mathbf{x}(s)) ds\right)$ and opacity is $O(t) = 1 - T(t)$ [S3, unofficial].
*   **Rendering Equation:** $I(\mathbf{c}, \mathbf{v}) = \int_0^\infty L(\mathbf{x}(t), \mathbf{n}(t), \mathbf{v}) \tau(t) dt$, where $\tau(t) = \sigma(\mathbf{x}(t))T(t)$ is the PDF of opacity and $\mathbf{n}(t) = \nabla_{\mathbf{x}} d_\Omega(\mathbf{x}(t))$ [S3, unofficial].
*   **Rectangle Rule Approximation:** For samples $\mathcal{T} = \{t_i\}_{i=1}^n$, the integral of density is approximated as $\hat{R}(t) = \sum_{i=1}^{k-1} \delta_i \sigma_i + (t - t_k) \sigma_k$ for $t \in [t_k, t_{k+1}]$, where $\delta_i = t_{i+1} - t_i$ and $\sigma_i = \sigma(\mathbf{x}(t_i))$ [S3, unofficial]. The approximated opacity is $\widehat{O}(t) = 1 - \exp\left(-\widehat{R}(t)\right)$ [S3, unofficial].
*   **Error Bound:** The bound on the derivative of density is $\left| \frac{d}{ds} \sigma(\mathbf{x}(s)) \right| \leq \frac{\alpha}{2\beta} \exp\left(-\frac{d_i^*}{\beta}\right)$, where $d_i^* = \min_{s \in [t_i, t_{i+1}], \mathbf{y} \notin B_i \cup B_{i+1}} \|\mathbf{x}(s) - \mathbf{y}\|$ and $B_i = \{\mathbf{x} \mid \|\mathbf{x} - \mathbf{x}(t_i)\| < |d_i|\}$ [S3, unofficial]. The error bound for opacity approximation is:
    $$
    B_{\mathcal{T}, \beta} = \max_{k \in [n-1]} \left\{ \exp\left(-\widehat{R}(t_k)\right) \left( \exp(\widehat{E}(t_{k+1})) - 1 \right) \right\}
    $$
    where $\widehat{E}(t) = \frac{\alpha}{4\beta} \left( \sum_{i=1}^{k-1} \delta_i^2 e^{-\frac{d_i^*}{\beta}} + (t - t_k)^2 e^{-\frac{d_k^*}{\beta}} \right)$ [S3, unofficial].

**Parameters:**
*   $\beta$: Scale parameter of the Laplace distribution. Typical value: 0.001 [S3, unofficial]. High $\beta$ makes training harder but potentially more accurate; low $\beta$ makes training easier but less accurate [S1, unofficial].
*   $\epsilon$: Error threshold hyper-parameter. Typical value: 0.1 [S3, unofficial].
*   $n$: Number of initial uniform samples. Default: 128 [S3, unofficial].
*   $m$: Number of final samples for rendering. Default: 64 [S3, unofficial].
*   $M$: Large constant representing maximum ray length [S3, unofficial].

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
import random

def compute_sdf_to_density(sdf_val, alpha, beta):
    """Converts SDF to density using Laplace CDF [S3, unofficial]."""
    s = -sdf_val
    if s >= 0:
        psi = 1.0 - 0.5 * math.exp(-s / beta)
    else:
        psi = 0.5 * math.exp(-s / beta)
    return alpha * psi

def compute_R_hat(t, samples, sigmas):
    """Left Riemann sum approximation of integral of sigma up to t [S3, unofficial]."""
    integral = 0.0
    for i in range(len(samples) - 1):
        if t <= samples[i+1]:
            k = i
            integral += sum(sigmas[j] * (samples[j+1] - samples[j]) for j in range(k))
            integral += (t - samples[k]) * sigmas[k]
            return integral
    return integral

def compute_E_hat(t, samples, d_stars, alpha, beta):
    """Computes the error bound term E_hat(t) [S3, unofficial]."""
    term_sum = 0.0
    for i in range(len(samples) - 1):
        if t <= samples[i+1]:
            k = i
            term_sum += sum((samples[j+1] - samples[j])**2 * math.exp(-d_stars[j] / beta) for j in range(k))
            term_last = (t - samples[k])**2 * math.exp(-d_stars[k] / beta)
            return (alpha / (4 * beta)) * (term_sum + term_last)
    return 0.0

def compute_B_T_beta(samples, sigmas, d_stars, alpha, beta):
    """Computes the global error bound B_T,beta [S3, unofficial]."""
    max_error = 0.0
    for k in range(len(samples) - 1):
        t_k = samples[k]
        t_k1 = samples[k+1]
        r_hat_k = compute_R_hat(t_k, samples, sigmas)
        e_hat_k1 = compute_E_hat(t_k1, samples, d_stars, alpha, beta)
        interval_error = math.exp(-r_hat_k) * (math.exp(e_hat_k1) - 1)
        if interval_error > max_error:
            max_error = interval_error
    return max_error

def upsample_T(samples, error_bounds, n_add):
    """Adds n_add points proportional to error_bounds per interval [G]."""
    total_error = sum(error_bounds)
    new_points = []
    for i, err in enumerate(error_bounds):
        count = max(1, round(n_add * err / total_error)) if total_error > 0 else 1
        t_start, t_end = samples[i], samples[i+1]
        for j in range(1, count + 1):
            new_points.append(t_start + (t_end - t_start) * j / (count + 1))
    return sorted(list(set(samples + new_points)))

def inverse_transform_sampling(samples, sigmas, beta, m):
    """Generates m fresh samples using inverse CDF of approximated opacity [G]."""
    n = len(samples)
    O_vals = [1.0 - math.exp(-compute_R_hat(t, samples, sigmas)) for t in samples]
    fresh_samples = []
    for _ in range(m):
        u = random.random()
        idx = 0
        for i in range(n - 1):
            if O_vals[i] <= u <= O_vals[i+1]:
                idx = i
                break
        denom = O_vals[idx+1] - O_vals[idx]
        t = samples[idx] + (samples[idx+1] - samples[idx]) * (u - O_vals[idx]) / denom if denom > 1e-9 else samples[idx]
        fresh_samples.append(t)
    return sorted(fresh_samples)

def volsdf_adaptive_sampling(M, epsilon, beta_init, alpha_init, n_init=128, m_final=64, max_iter=5):
    """VoISDF Adaptive Sampling Algorithm [S3, unofficial]."""
    # 1. Initialize uniform sampling
    samples = [(k-1) * M / (n_init - 1) for k in range(1, n_init + 1)]
    
    # 2. Initialize beta_plus using Lemma 2
    beta_plus = max(beta_init, (alpha_init * M**2) / (4 * (n_init - 1) * math.log(1 + epsilon)))
    
    for _ in range(max_iter):
        # Compute densities and d_stars (d_stars requires geometric computation; sources defer explicit formula [S3, unofficial])
        sigmas = [compute_sdf_to_density(geometry_network(t)[0], alpha_init, beta_init) for t in samples]
        d_stars = [compute_d_star(samples[i], samples[i+1]) for i in range(len(samples)-1)]
        
        # Check condition B_T,beta > epsilon
        b_beta = compute_B_T_beta(samples, sigmas, d_stars, alpha_init, beta_init)
        if b_beta <= epsilon:
            break
            
        # Compute interval errors for upsampling
        interval_errors = []
        for k in range(len(samples)-1):
            r_hat_k = compute_R_hat(samples[k], samples, sigmas)
            e_hat_k1 = compute_E_hat(samples[k+1], samples, d_stars, alpha_init, beta_init)
            interval_errors.append(math.exp(-r_hat_k) * (math.exp(e_hat_k1) - 1))
            
        # 3a. Upsample
        samples = upsample_T(samples, interval_errors, n_init)
        
        # Recompute sigmas and d_stars for new samples
        sigmas = [compute_sdf_to_density(geometry_network(t)[0], alpha_init, beta_init) for t in samples]
        d_stars = [compute_d_star(samples[i], samples[i+1]) for i in range(len(samples)-1)]
        
        # 3b. Check if B_T,beta_plus < epsilon
        b_beta_plus = compute_B_T_beta(samples, sigmas, d_stars, alpha_init, beta_plus)
        if b_beta_plus < epsilon:
            # Bisection to find beta_star
            beta_low, beta_high = beta_init, beta_plus
            for _ in range(10):
                beta_mid = (beta_low + beta_high) / 2
                b_mid = compute_B_T_beta(samples, sigmas, d_stars, alpha_init, beta_mid)
                if b_mid > epsilon:
                    beta_low = beta_mid
                else:
                    beta_high = beta_mid
            beta_plus = beta_mid
            
    # 4. Estimate O_hat using final samples and beta_plus
    sigmas_final = [compute_sdf_to_density(geometry_network(t)[0], alpha_init, beta_plus) for t in samples]
    
    # 5. Return fresh samples
    return inverse_transform_sampling(samples, sigmas_final, beta_plus, m_final)
```

## Operating characteristics
*   **Performance:** On the BlendedMVS dataset, VolSDF improves Chamfer distance by a mean of 51.8% compared to NeRF++. VolSDF's mean PSNR is 27.08, compared to NeRF++'s 27.55 [S3, unofficial].
*   **Strengths:** Disentangles geometry and appearance better than NeRF; avoids salt-and-pepper artifacts from random sampling; does not require object masks unlike IDR [S3, unofficial].
*   **Limitations:** Training with high $\beta$ is harder; low $\beta$ may lead to less accurate surface learning [S1, unofficial]. The error bound calculation is computationally intensive due to the need to estimate $d_i^*$ [S3, unofficial].
*   **Complexity:** Time and memory complexity are not given in the sources.

## Background
VoISDF was introduced in the paper "Volume Rendering of Neural Implicit Surfaces" (2021) [S3, unofficial]. It builds on the principles of neural volume rendering and implicit surface representations [S1, unofficial]. It contrasts with NeRF, which uses random sampling and generic density MLPs, and IDR, which requires object masks [S3, unofficial].

## Sources
[S1] omkarchittar/Neural_Surfaces, https://github.com/omkarchittar/Neural_Surfaces, fetched 2026-10-26 (unofficial)
[S2] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S3] Volume Rendering of Neural Implicit Surfaces, https://proceedings.neurips.cc/paper_files/paper/2021/file/25e2a30f44898b9f3e978b1786dcd85c-Paper.pdf, fetched 2026-10-26 (unofficial)
