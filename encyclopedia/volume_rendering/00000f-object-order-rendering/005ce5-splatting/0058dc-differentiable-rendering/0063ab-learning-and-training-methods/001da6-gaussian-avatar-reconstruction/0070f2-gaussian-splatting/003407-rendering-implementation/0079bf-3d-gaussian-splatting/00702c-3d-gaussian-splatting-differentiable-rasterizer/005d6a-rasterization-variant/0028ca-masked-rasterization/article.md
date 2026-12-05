# Masked-Rasterization
## Overview
Masked-Rasterization is a differentiable rendering technique for 3D Gaussians that applies probabilistic masks during the alpha-compositing blending process, rather than modifying Gaussian attributes prior to rasterization [S1]. It solves the problem of "stale" Gaussians in pruning frameworks: when Gaussians are masked out (set to zero opacity/scale) in previous methods, they are filtered out before rasterization and receive no gradients, preventing them from updating their existence probability [S1]. By allowing masked Gaussians to participate in rasterization and receive gradients based on their "virtual contribution," this method enables dynamic assessment of their importance and prevents premature removal [S1]. It sets itself apart from siblings like [Gaussian Splat Rasterization (Vertex Shader)](3253-gaussian-splat-rasterization-vertex-shader.md) by specifically addressing the gradient flow for unselected Gaussians during the blending stage, rather than just optimizing the forward pass of visible splats [S1].

## How it works
**Inputs:**
- Set of $N$ 3D Gaussians $G_i$, each defined by mean $\boldsymbol{\mu}_i$, covariance $\boldsymbol{\Sigma}_i$, opacity $\sigma_i$, and spherical harmonics coefficients for color $\mathbf{c}_i$ [G].
- A probabilistic mask $m_i \in [0, 1]$ for each Gaussian, representing its probability of existence [S1].
- Camera parameters for projection [G].

**Outputs:**
- Rendered image color $C$ [G].
- Gradients for Gaussian attributes ($\boldsymbol{\mu}, \boldsymbol{\Sigma}, \sigma, \mathbf{c}$) and mask probabilities $m$ [S1].

**Data Structures:**
- **Gaussian Attributes:** Standard 3DGS representation [G].
- **Mask Array:** A float array of size $N$, storing $m_i$ [S1].
- **Tile/Screen Buffer:** Standard rasterization buffers for depth, transmittance, and accumulated color [G].

**Steps:**
1. **Projection and Alpha Computation:** For each Gaussian $G_i$, project the 3D mean $\boldsymbol{\mu}_i$ and covariance $\boldsymbol{\Sigma}_i$ to 2D screen space using the Jacobian of the projection transformation [G]. Compute the 2D alpha value $\alpha_i$ based on the projected Gaussian's density, opacity, and scale [G].
   $$ \alpha_i = \sigma_i \exp\left(-\frac{1}{2} \mathbf{x}^T \boldsymbol{\Sigma}_{2D}^{-1} \mathbf{x}\right) $$
   where $\mathbf{x}$ is the vector from the pixel center to the Gaussian mean in screen space [G].

2. **Zero-Alpha Filtering:** Filter out any splats where $\alpha_i = 0$ [S1]. All remaining splats (both masked and unmasked) proceed to rasterization [S1]. Note: If opacity or scale is set to zero *before* this step, $\alpha_i$ becomes zero, and the Gaussian is filtered out, preventing gradient updates [S1].

3. **Masked Rasterization (Blending):** For each pixel, iterate through the sorted list of splats [S1]. For each splat $G_i$ with mask $m_i$:
   - **Transmittance Update:** The transmittance $T$ is attenuated by the mask [S1]. If the Gaussian is masked ($m_i \approx 0$), it does not block light, but its presence is tracked for gradient purposes [S1].
     $$ T_{i+1} = T_i (1 - m_i \alpha_i) $$
   - **Color Accumulation:** The color contribution is scaled by the mask [S1].
     $$ C_{i+1} = C_i + m_i \alpha_i T_i \mathbf{c}_i $$
   - **Gradient Flow:** If $m_i = 0$, the Gaussian does not contribute to the final color $C$ or transmittance $T$ in the forward pass (effectively invisible) [S1]. However, the differentiable mask allows gradients to flow back to $m_i$ based on the "virtual" contribution it *would* have made if present [S1]. This updates the existence probability [S1]. If $m_i > 0$, standard gradients apply to $\alpha_i$ and $\mathbf{c}_i$ [S1]. Crucially, masked Gaussians ($m_i=0$) do *not* receive gradients for $\alpha_i$ (and thus do not update $\boldsymbol{\mu}, \boldsymbol{\Sigma}, \sigma$) in this step, but they *do* receive gradients for $m_i$ [S1].

4. **Mask Update:** Use the computed gradients for $m_i$ to update the existence probability of each Gaussian via an optimizer (e.g., Adam) [G]. This allows previously unselected Gaussians to increase their probability of existence if they are deemed important by the gradient signal [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def masked_rasterization(gaussians, masks, camera, resolution):
    # 1. Project and compute alpha
    splats = []
    for i, g in enumerate(gaussians):
        mu_2d, sigma_2d = project_to_screen(g.mu, g.sigma, camera)
        # Standard 3DGS alpha computation at center [G]
        alpha = g.opacity * np.exp(-0.5 * mahalanobis(mu_2d, sigma_2d, (0, 0)))
        if alpha > 1e-6:
            splats.append({'id': i, 'alpha': alpha, 'color': g.color, 'mask': masks[i], 'mu_2d': mu_2d, 'sigma_2d': sigma_2d, 'depth': g.depth})
    splats.sort(key=lambda x: x['depth'])

    # 2. Initialize buffers
    image = np.zeros(resolution)
    transmittance = np.ones(resolution)

    # 3. Rasterize
    for y in range(resolution[0]):
        for x in range(resolution[1]):
            T = transmittance[y, x]
            C = image[y, x]
            for s in splats:
                dx, dy = x - s['mu_2d'][0], y - s['mu_2d'][1]
                # Compute density at pixel (x,y) [G]
                alpha_i = s['alpha'] * np.exp(-0.5 * np.array([dx, dy]).T @ np.linalg.inv(s['sigma_2d']) @ np.array([dx, dy]))
                m_i = s['mask']
                # Masked compositing equations [S1]
                contribution = m_i * alpha_i * T * s['color']
                C += contribution
                T *= (1.0 - m_i * alpha_i)
            image[y, x] = C
            transmittance[y, x] = T

    # Backward pass computes gradients for masks and attributes; optimizer updates existence probability [G]
    return image

def project_to_screen(mu_3d, sigma_3d, camera):
    # Standard 3DGS projection using camera Jacobian [G]
    return mu_3d[:2], sigma_3d[:2, :2]

def mahalanobis(mu_2d, sigma_2d, pixel):
    # Standard 2D Gaussian density evaluation [G]
    diff = np.array(pixel) - mu_2d
    return diff.T @ np.linalg.inv(sigma_2d) @ diff
```

**Parameters:**
- **Mask Sampling:** Masks are sampled from a distribution based on the current existence probability of each Gaussian [S1].
- **Pruning Threshold:** Not explicitly defined in the method description, but experiments show pruning ratios of 62.4%–75.3% are achievable [S1].

**Edge Cases:**
- **Zero Alpha Filtering:** If a Gaussian's opacity or scale is set to zero *before* rasterization, $\alpha_i$ becomes zero, and the Gaussian is filtered out. This prevents it from receiving any gradient updates, which is the pitfall Masked-Rasterization aims to avoid [S1].
- **Mask Value 0:** If $m_i=0$, the Gaussian is invisible but still participates in the gradient computation for $m_i$. It does not update its geometric attributes ($\boldsymbol{\mu}, \boldsymbol{\Sigma}$) via $\alpha_i$ gradients [S1].

## Operating characteristics
- **Time Complexity:** Similar to standard 3D Gaussian Splatting rasterization, as all Gaussians are still splatted and sorted [G]. The masking adds minimal overhead (multiplication operations) [G].
- **Performance:** Experiments show rendering speedups of $2.05\times$ to $3.16\times$ on datasets like Mip-NeRF360, Tanks & Temples, and Deep Blending, with pruning ratios of 62.4%–75.3% and only a 0.02 PSNR decline on the first two datasets [S1].
- **Strengths:** Enables effective pruning by allowing unselected Gaussians to update their existence probability, preventing them from becoming stale [S1]. Outperforms methods that multiply masks with opacity/scale [S1].
- **Limitations:** Requires careful implementation of gradient flow for masks. If not implemented correctly, masked Gaussians may not receive meaningful gradients [S1].

## Background
Masked-Rasterization was introduced in the **MaskGaussian** paper by researchers from Shanghai AI Laboratory [S1]. It addresses limitations in previous 3D Gaussian pruning methods where multiplying masks with Gaussian attributes (opacity/scale) led to zero density values, causing Gaussians to be filtered out and preventing gradient updates [S1]. The method models Gaussians as probabilistic entities, allowing for dynamic assessment of their contribution to the evolving scene [S1].

## Sources
[S1] MaskGaussian: Adaptive 3D Gaussian Representation from Probabilistic Masks, https://doi.org/10.1109/cvpr52734.2025.00072, fetched 2026-10-30
