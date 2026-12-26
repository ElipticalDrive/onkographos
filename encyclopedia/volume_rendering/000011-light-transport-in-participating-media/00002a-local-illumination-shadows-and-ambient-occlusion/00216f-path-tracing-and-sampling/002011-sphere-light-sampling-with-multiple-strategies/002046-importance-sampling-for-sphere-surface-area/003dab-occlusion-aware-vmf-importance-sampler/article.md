# Occlusion-Aware vMF Importance Sampler

Also called: Spatially-varying vMF distribution, vMF mixture sampler

## Overview
This method provides a lightweight importance sampler for incoming radiance, using a Neural Graphics Primitive (NGP) to predict a mixture of von Mises-Fisher (vMF) distributions [S1]. It approximates the true distribution of incoming light from direct and indirect sources, including occlusions, by allowing the model to deactivate lobes for light sources occluded from a specific point in space [S1].

## How it works
**Inputs and outputs:** The method takes a 3D point $\mathbf{x}$ and a trained NGP as inputs [S1]. It outputs a mixture of $L$ vMF distributions parameterized by $\{\lambda_\ell(\mathbf{x}), \boldsymbol{\mu}_\ell(\mathbf{x}), \kappa_\ell(\mathbf{x})\}_{\ell=1}^L$ and the probability density value $\text{mixture}(\mathbf{d}; \mathbf{x})$ for any direction $\mathbf{d}$ [S1].

**Data structures:** The NGP uses a hash grid with a maximum resolution of $2048$ and a fixed hash map size of $2^{19}$ [S1]. The network is a 2-layer MLP with 64 hidden units [S1]. The MLP predicts $5L$ scalars per point $\mathbf{x}$, interpreted as $L$ sets of parameters $\{\boldsymbol{\mu}'_\ell(\mathbf{x}), \kappa_\ell(\mathbf{x}), \lambda_\ell(\mathbf{x})\}$ [S1].

**Steps:**
1. Query the NGP at point $\mathbf{x}$ to obtain $5L$ raw scalars [S1].
2. Parse the scalars into $L$ predicted source locations $\boldsymbol{\mu}'_\ell(\mathbf{x})$, concentration parameters $\kappa_\ell(\mathbf{x})$, and mixture weights $\lambda_\ell(\mathbf{x})$ [S1].
3. Compute the mean direction $\boldsymbol{\mu}_\ell(\mathbf{x})$ by normalizing the vector from $\mathbf{x}$ to $\boldsymbol{\mu}'_\ell(\mathbf{x})$ [S1].
4. Evaluate the mixture PDF or sample directions using the parsed parameters [S1].
5. Optimize the NGP parameters by minimizing the loss $\mathcal{L}_{vMF}$ to match the mixture distribution to the true incoming radiance distribution, accounting for occlusions [S1].

**Formulas:** The mixture distribution is defined as [S1]:
$$
\text{mixture}(\mathbf{d}; \mathbf{x}) = \frac{1}{Z} \sum_{\ell=1}^{L} \lambda_\ell(\mathbf{x}) \text{vMF}(\mathbf{d}; \boldsymbol{\mu}_\ell(\mathbf{x}), \kappa_\ell(\mathbf{x}))
$$
where $Z = \sum_{\ell=1}^{L} \lambda_\ell(\mathbf{x})$ is the partition function [S1]. The mean direction $\boldsymbol{\mu}_\ell(\mathbf{x})$ is derived from the raw NGP output $\boldsymbol{\mu}'_\ell(\mathbf{x})$ by normalizing the vector from the point to the predicted source location [S1]:
$$
\boldsymbol{\mu}_\ell(\mathbf{x}) = \frac{\boldsymbol{\mu}'_\ell(\mathbf{x}) - \mathbf{x}}{\| \boldsymbol{\mu}'_\ell(\mathbf{x}) - \mathbf{x} \|}
$$
This parameterization assigns a single vMF lobe to the location of a single direct or indirect light source in 3D, which is then projected onto the sphere [S1]. The coefficients $\lambda_\ell$ (mixture weights) and $\kappa_\ell$ (concentration) are non-negative scalars predicted directly by the NGP [S1].

The parameters are optimized to match the true incoming radiance distribution while accounting for occlusions [S1]. The loss function is [S1]:
$$
\mathcal{L}_{vMF} = \frac{1}{M} \sum_{j=1}^{M} \frac{\| Z \cdot \text{mixture}(\boldsymbol{\omega}^j_{in}; \mathbf{x}) - \bar{L}(\mathbf{x}, \boldsymbol{\omega}^j_{in}) \|^2}{p(\boldsymbol{\omega}^j_{in})}
$$
where $\bar{L}(\mathbf{x}, \boldsymbol{\omega}^j_{in}) = \| \hat{L}_{NeRF}(\mathbf{x}, \boldsymbol{\omega}^j_{in}) \|^2$ is the L2 norm of incident radiance across channels [S1]. The proposal distribution $p$ generates the samples and is based on the mixture distribution $q$ and a standard material-based importance sampling distribution [S1].

**Parameters:** The number of vMF lobes is $L = 128$ [S1]. The NGP maximum resolution is $2048$ [S1]. The MLP architecture uses 2 layers and 64 hidden units [S1].

**Edge cases and pitfalls:** If the predicted source location $\boldsymbol{\mu}'_\ell(\mathbf{x})$ coincides with $\mathbf{x}$, the mean direction $\boldsymbol{\mu}_\ell$ is undefined [G]. A fallback to a uniform direction or a small epsilon perturbation is required [G]. The parameters $\lambda_\ell$ and $\kappa_\ell$ must be non-negative [G]. The NGP output should be passed through a ReLU or softplus activation to enforce non-negativity, though the sources do not specify the exact activation function [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def vmf_pdf(d, mu, kappa):
    """Computes the PDF of a 3D von Mises-Fisher distribution [G]."""
    d = d / np.linalg.norm(d)
    mu = mu / np.linalg.norm(mu)
    cos_theta = np.clip(np.dot(d, mu), -1.0, 1.0)
    if kappa == 0:
        return 1.0 / (4.0 * math.pi)
    sinh_kappa = np.sinh(kappa)
    if sinh_kappa == 0:
        return 1.0 / (4.0 * math.pi)
    c_d = kappa / (4.0 * math.pi * sinh_kappa)
    return c_d * np.exp(kappa * cos_theta)

def sample_vmf(mu, kappa):
    """Samples from a 3D vMF distribution using standard rejection sampling [G]."""
    if kappa == 0:
        u1 = np.random.uniform(0, 1)
        u2 = np.random.uniform(0, 1)
        theta = 2 * np.pi * u1
        phi = np.arccos(2 * u2 - 1)
        return np.array([np.sin(phi)*np.cos(theta), np.sin(phi)*np.sin(theta), np.cos(phi)])
    while True:
        u1 = np.random.uniform(0, 1)
        u2 = np.random.uniform(0, 1)
        u3 = np.random.uniform(0, 1)
        z = (1 - (1 + kappa) * u1) / (1 + kappa * u1)
        if -1 <= z <= 1 and u2 * (1 - z**2) <= (kappa * z / (1 + kappa))**2:
            break
    theta = 2 * np.pi * u3
    cos_theta = z
    sin_theta = np.sqrt(1 - z**2)
    if abs(mu[2]) < 0.9:
        v1 = np.cross(mu, [0, 0, 1])
    else:
        v1 = np.cross(mu, [1, 0, 0])
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.cross(mu, v1)
    return mu * cos_theta + v1 * sin_theta * np.cos(theta) + v2 * sin_theta * np.sin(theta)

def get_ngp_params(x, ngp_model, L):
    """Retrieves the 5L parameters from the NGP for point x [S1]."""
    raw_output = ngp_model.forward(x)
    mu_prime = raw_output[:3*L].reshape(L, 3)
    kappa = raw_output[3*L:4*L]
    lambda_weights = raw_output[4*L:]
    return mu_prime, kappa, lambda_weights

def compute_mixture_pdf(d, x, ngp_model, L):
    """Computes the mixture PDF for direction d at point x [S1]."""
    mu_prime, kappa, lambda_weights = get_ngp_params(x, ngp_model, L)
    Z = np.sum(lambda_weights)
    if Z == 0:
        return 0.0
    total_pdf = 0.0
    for l in range(L):
        diff = mu_prime[l] - x
        norm_diff = np.linalg.norm(diff)
        if norm_diff < 1e-8:
            mu_l = np.array([1.0, 0.0, 0.0])
        else:
            mu_l = diff / norm_diff
        pdf_l = vmf_pdf(d, mu_l, kappa[l])
        total_pdf += lambda_weights[l] * pdf_l
    return total_pdf / Z

def compute_loss(x, samples, radiance_cache, ngp_model, proposal_dist, L):
    """Computes the L_vMF loss [S1]."""
    M = len(samples)
    mu_prime, kappa, lambda_weights = get_ngp_params(x, ngp_model, L)
    Z = np.sum(lambda_weights)
    L_sum = 0.0
    for j in range(M):
        omega = samples[j]
        mixture_pdf = compute_mixture_pdf(omega, x, ngp_model, L)
        L_neurf = radiance_cache(x, omega)
        L_bar = np.linalg.norm(L_neurf) ** 2
        p_omega = proposal_dist(omega)
        if p_omega == 0:
            continue
        term = (Z * mixture_pdf - L_bar) ** 2 / p_omega
        L_sum += term
    return L_sum / M
```

## Operating characteristics
- **Time Complexity:** Scales linearly with the number of lobes $L$ and the NGP lookup cost [S1].
- **Memory Complexity:** Determined by the NGP grid and hash map size $2^{19}$ [S1].
- **Performance:** Described as lightweight [S1].
- **Strengths:** Capable of modeling occlusions by deactivating lobes and provides spatially varying distributions [S1].
- **Limitations:** Requires optimizing NGP parameters via a loss function and relies on incident radiance estimates from a NeRF cache [S1].

## Background
The method originates from "Flash Cache: Reducing Bias in Radiance Cache Based Inverse Rendering" [S1]. It is designed to approximate the true distribution of incoming radiance, including occlusions, from direct and indirect light sources [S1]. The approach adapts vMF mixtures for spatial variation and occlusion awareness [S1].

## Sources
[S1] Flash Cache: Reducing Bias in Radiance Cache Based Inverse Rendering, https://doi.org/10.1007/978-3-031-73390-1_2, fetched 2026-10-27
