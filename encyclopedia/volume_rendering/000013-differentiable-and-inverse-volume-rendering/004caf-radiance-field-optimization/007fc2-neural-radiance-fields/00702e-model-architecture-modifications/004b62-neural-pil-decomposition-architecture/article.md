# Neural-PIL Decomposition Architecture

Also called: Coarse and Decomposition Networks, Neural-PIL Decomposition

## Overview
The Neural-PIL Decomposition Architecture enables reflectance decomposition and novel view synthesis under varying illumination by decoupling scene appearance into a coarse view/illumination-conditioned model and a fine material/geometry model [S1, unofficial]. It sets itself apart from sibling methods by replacing standard volumetric color integration with a single-point shading approach at the ray's expected termination, using a neural pre-integrated lighting field and low-dimensional auto-encoder manifolds for illumination and BRDF parameters [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Coarse Network Input:** 3D position $\mathbf{x} \in \mathbb{R}^3$, view direction $\boldsymbol{\omega}_o \in \mathbb{R}^3$, and illumination embedding $\mathbf{z}_l$ [S1, unofficial].
*   **Coarse Network Output:** Volume density $\sigma \in \mathbb{R}$ and view/illumination-conditioned color $\mathbf{c} \in \mathbb{R}^3$ [S1, unofficial].
*   **Decomposition Network Input:** 3D position $\mathbf{x} \in \mathbb{R}^3$ [S1, unofficial].
*   **Decomposition Network Output:** Volume density $\sigma \in \mathbb{R}$ and BRDF embedding $\mathbf{z}_b \in \mathbb{R}^4$ [S1, unofficial].

### Data Structures
1.  **Coarse Network:** MLP mapping $(\mathbf{x}, \boldsymbol{\omega}_o, \mathbf{z}_l) \rightarrow (\sigma, \mathbf{c})$ [S1, unofficial].
2.  **Decomposition Network:** MLP mapping $\mathbf{x} \rightarrow (\sigma, \mathbf{z}_b)$ [S1, unofficial].
3.  **Light-SMAE:** Frozen auto-encoder mapping environment maps to latent illumination manifold $\mathbf{z}_l$ [S1, unofficial].
4.  **BRDF-SMAE:** Frozen auto-encoder mapping $\mathbf{z}_b$ to physical BRDF parameters $\mathbf{b}$ [S1, unofficial].

### Rendering Process
The pipeline decouples integration from shading by evaluating a single shading point per ray:
1.  **Ray Termination:** Sample points along the camera ray. Compute the expected termination depth $t^*$ using the sample densities $\sigma$ from the decomposition network, analogous to a depth map [S1, unofficial].
2.  **Feature Extraction:** Query the decomposition network at the termination position $\mathbf{x}^*$ to obtain $\sigma$ and $\mathbf{z}_b$ [S1, unofficial].
3.  **Normal Estimation:** Compute the surface normal $\mathbf{n}$ by taking the gradient of density with respect to position through the decomposition network:
    $$ \mathbf{n} = \frac{\nabla_{\mathbf{x}} \sigma}{\| \nabla_{\mathbf{x}} \sigma \|} $$
    [S1, unofficial].
4.  **BRDF Reconstruction:** Convert the BRDF embedding $\mathbf{z}_b$ to physical BRDF parameters $\mathbf{b}$ using the frozen BRDF-SMAE decoder [S1, unofficial].
5.  **Neural Pre-Integrated Lighting:** Compute the pre-integrated illumination $\tilde{L}_i(\boldsymbol{\omega}_r, \mathbf{b})$ using the Neural-PIL network, which approximates hemispherical light integration conditioned on surface roughness and viewing direction $\boldsymbol{\omega}_r$ [S1, unofficial].
6.  **Shading:** Render the final color $\mathbf{c}$ at $\mathbf{x}^*$ using the rendering equation (Equation 2 in [S1, unofficial]) with $\mathbf{b}$, $\mathbf{n}$, and $\tilde{L}_i$ [S1, unofficial].

### Training Protocol
Training follows a three-phase protocol to manage memory and stability [S1, unofficial]:
1.  **Phase 1: Manifold Training.** Train Light-SMAE on environment maps and BRDF-SMAE on BRDF datasets. Freeze both networks [S1, unofficial].
2.  **Phase 2: Neural-PIL Training.** Train the Neural-PIL network using the latent space created by the frozen Light-SMAE encoder [S1, unofficial].
3.  **Phase 3: Joint Scene Optimization.** Jointly optimize the Coarse and Decomposition networks on scene images. Only the illumination embedding $\mathbf{z}_l$ is optimized via the decomposition network path; the loss is not backpropagated to the illumination inputs in the coarse network [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.autograd as autograd

class CoarseNetwork(nn.Module):
    def forward(self, x, wo, zl):
        # MLP predicting sigma and c
        pass

class DecompositionNetwork(nn.Module):
    def forward(self, x):
        # MLP predicting sigma and zb
        pass

class BRDF_SMAE_Decoder(nn.Module):
    def forward(self, zb):
        # Frozen decoder predicting physical BRDF parameters b
        pass

class NeuralPIL(nn.Module):
    def forward(self, wr, b):
        # Predicts pre-integrated illumination L_tilde
        pass

def sample_along_ray(origin, direction, num_samples, near, far):
    t = torch.linspace(near, far, num_samples)
    return origin + direction * t[:, None]

def compute_expected_depth(t, sigma):
    alpha = 1.0 - torch.exp(-sigma)
    transmittance = torch.cat([torch.ones(1, device=sigma.device), torch.cumprod(1.0 - alpha[:-1] + 1e-10, dim=0)])
    weights = transmittance * alpha
    return torch.sum(weights * t) / (torch.sum(weights) + 1e-10)

def shade_with_brdf(b, n, L_tilde):
    # Applies the rendering equation (Equation 2 in [S1, unofficial])
    # b contains BRDF coefficients; n is surface normal; L_tilde is illumination
    pass

def compute_normal(decomp_net, x):
    x.requires_grad_(True)
    sigma, _ = decomp_net(x)
    grad_sigma = autograd.grad(sigma.sum(), x, create_graph=True)[0]
    return grad_sigma / (grad_sigma.norm(dim=-1, keepdim=True) + 1e-8)

def render_ray(origin, direction, coarse_net, decomp_net, brdf_decoder, neural_pil, zl):
    t = torch.linspace(0.0, 10.0, 64)
    points = origin + direction * t[:, None]
    sigma_samples, _ = decomp_net(points)
    t_star = compute_expected_depth(t, sigma_samples)
    idx = torch.argmin(torch.abs(t - t_star))
    x_star = points[idx]
    sigma_star, zb = decomp_net(x_star)
    n = compute_normal(decomp_net, x_star)
    b = brdf_decoder(zb)
    wr = 2 * torch.dot(n, direction) * n - direction
    L_tilde = neural_pil(wr, b)
    c = shade_with_brdf(b, n, L_tilde)
    return c

def train_step(coarse_net, decomp_net, brdf_decoder, neural_pil, optimizer, image, x, wo, zl):
    sigma_coarse, c_coarse = coarse_net(x, wo, zl)
    sigma_decomp, zb = decomp_net(x)
    loss = torch.nn.functional.mse_loss(c_coarse, image)
    optimizer.zero_grad()
    loss.backward()
    # Optimization constraint: only zl is updated via decomposition path;
    # loss is not backpropagated to illumination in the coarse network [S1, unofficial].
    optimizer.step()
```

### Parameters and Edge Cases
*   **BRDF Embedding Size:** $\mathbf{z}_b \in \mathbb{R}^4$ [S1, unofficial].
*   **Illumination Embedding Size:** Not given in the sources [S1, unofficial].
*   **Edge Case - Degenerate Geometry:** If $\nabla_{\mathbf{x}} \sigma \approx \mathbf{0}$, normal estimation becomes unstable. Add a small epsilon to the norm denominator [G].
*   **Edge Case - Single-Surface Assumption:** The expected termination approach assumes a single dominant surface per ray; transparent or multi-layered scenes may require full volumetric integration instead [G].

## Operating characteristics
*   **Memory:** The multi-stage protocol separates manifold learning from scene optimization to ease memory requirements during joint training [S1, unofficial].
*   **Speed:** Rendering avoids costly Monte Carlo sampling or environment map convolution by using the Neural-PIL network for closed-form lighting approximation [S1, unofficial].
*   **Strengths:** Enables explicit control over illumination and material properties; robust to varying lighting conditions in input images [S1, unofficial].
*   **Limitations:** Not given in the sources.

## Background
The Neural-PIL Decomposition Architecture was introduced in "Neural-PIL: Neural Pre-Integrated Lighting for Reflectance Decomposition" [S1, unofficial]. It addresses standard NeRF's inability to handle varying illumination by explicitly modeling lighting and material components separately, leveraging pre-integrated lighting techniques adapted for neural rendering [S1, unofficial].

## Sources
[S1] Neural-PIL: Neural Pre-Integrated Lighting for Reflectance Decomposition, https://doi.org/10.48550/arxiv.2110.14373, fetched 2026-10-26 (unofficial)
