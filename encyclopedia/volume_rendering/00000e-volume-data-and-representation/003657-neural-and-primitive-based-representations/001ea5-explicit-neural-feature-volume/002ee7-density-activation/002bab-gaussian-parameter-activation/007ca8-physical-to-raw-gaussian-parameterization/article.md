# Physical to Raw Gaussian Parameterization

Also called: Raw to Physical Gaussian Parameterization, inverse activation mapping, raw parameter extraction

## Overview
This method defines the bidirectional mapping between unconstrained raw network outputs and valid physical Gaussian parameters, ensuring valid ranges for optimization [S1, unofficial]. It differs from [Gaussian Parameter Activation](5079-gaussian-parameter-activation.md) by explicitly handling the inverse transformation required for optimizer updates, whereas the parent focuses on the forward activation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Forward (Raw $\to$ Physical): Input is an unconstrained raw tensor of shape $(N, 9)$. Output is a physical parameter tensor of shape $(N, 9)$ [S1, unofficial].
- Inverse (Physical $\to$ Raw): Input is a physical parameter tensor of shape $(N, 9)$. Output is a raw tensor of shape $(N, 9)$ [S1, unofficial].

**Data Structure Layout:**
The 9 columns correspond to specific Gaussian attributes in the following fixed order:
1. $x$: Horizontal position
2. $y$: Vertical position
3. $sx$: Horizontal scale
4. $sy$: Vertical scale
5. $\theta$: Rotation angle
6. $r$: Red color component
7. $g$: Green color component
8. $b$: Blue color component
9. $\alpha$: Opacity
The raw layout uses the same column order but stores pre-activation values $[rx, ry, rsx, rsy, r\theta, rr, rg, rb, r\alpha]$ [S1, unofficial].

**Parameters:**
- $W$: Image width in pixels.
- $H$: Image height in pixels.
- $min\_scale$: Minimum scale offset added to the softplus output, default $0.5$ [S1, unofficial].
- $\epsilon$: Small constant for numerical stability in inverse functions, e.g., $10^{-6}$ [G].

**Forward Mapping (Raw $\to$ Physical):**
Given raw tensor $R \in \mathbb{R}^{N \times 9}$:
1. **Position:** $x = \sigma(R[:, 0]) \cdot (W - 1)$, $y = \sigma(R[:, 1]) \cdot (H - 1)$ [S1, unofficial]. This maps raw values to pixel coordinates $[0, W-1]$ and $[0, H-1]$ [S1, unofficial].
2. **Scale:** $sx = \text{softplus}(R[:, 2]) + min\_scale$, $sy = \text{softplus}(R[:, 3]) + min\_scale$, where $\text{softplus}(z) = \ln(1 + e^z)$ [S1, unofficial]. The addition of $min\_scale$ prevents scales from becoming too small [S1, unofficial].
3. **Rotation:** $\theta = R[:, 4]$ [S1, unofficial]. Rotation is unconstrained and passed through directly [S1, unofficial].
4. **Color:** $r = \sigma(R[:, 5])$, $g = \sigma(R[:, 6])$, $b = \sigma(R[:, 7])$ [S1, unofficial]. Colors are mapped to $[0, 1]$ via sigmoid [S1, unofficial].
5. **Opacity:** $\alpha = \sigma(R[:, 8])$ [S1, unofficial]. Opacity is mapped to $[0, 1]$ via sigmoid [S1, unofficial].

**Inverse Mapping (Physical $\to$ Raw):**
Given physical tensor $P \in \mathbb{R}^{N \times 9}$ with components $x, y, sx, sy, \theta, r, g, b, \alpha$:
1. **Position:** $rx = \sigma^{-1}(x / (W - 1))$, $ry = \sigma^{-1}(y / (H - 1))$, where $\sigma^{-1}(p) = \ln(p / (1 - p))$ is the logit function [S1, unofficial].
2. **Scale:** $rsx = \text{softplus}^{-1}((sx - min\_scale).\text{clamp\_min}(\epsilon))$, $rsy = \text{softplus}^{-1}((sy - min\_scale).\text{clamp\_min}(\epsilon))$, where $\text{softplus}^{-1}(z) = \ln(e^z - 1)$ [S1, unofficial]. The $\max(\cdot, \epsilon)$ clamp ensures the argument to the inverse softplus is positive [S1, unofficial].
3. **Rotation:** $r\theta = \theta$ [S1, unofficial]. Rotation remains unchanged [S1, unofficial].
4. **Color:** $rr = \sigma^{-1}(r)$, $rg = \sigma^{-1}(g)$, $rb = \sigma^{-1}(b)$, applying logit to color components with clamping [S1, unofficial].
5. **Opacity:** $r\alpha = \sigma^{-1}(\alpha)$, applying logit to opacity with clamping [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def raw_to_physical(raw: torch.Tensor, W: int, H: int, min_scale: float = 0.5) -> torch.Tensor:
    """Converts raw (N, 9) tensor to physical (N, 9) Gaussian parameters.
    Columns: [x, y, sx, sy, theta, r, g, b, alpha]"""
    rx, ry, rsx, rsy, rtheta, rr, rg, rb, ralpha = raw.split(1, dim=1)
    x = torch.sigmoid(rx) * (W - 1)
    y = torch.sigmoid(ry) * (H - 1)
    sx = F.softplus(rsx) + min_scale
    sy = F.softplus(rsy) + min_scale
    theta = rtheta
    r = torch.sigmoid(rr)
    g = torch.sigmoid(rg)
    b = torch.sigmoid(rb)
    alpha = torch.sigmoid(ralpha)
    return torch.cat([x, y, sx, sy, theta, r, g, b, alpha], dim=1)

def physical_to_raw(physical: torch.Tensor, W: int, H: int, min_scale: float = 0.5, eps: float = 1e-6) -> torch.Tensor:
    """Converts physical (N, 9) Gaussian parameters back to raw (N, 9) tensor.
    Columns: [x, y, sx, sy, theta, r, g, b, alpha]"""
    x, y, sx, sy, theta, r, g, b, alpha = physical.split(1, dim=1)
    x_norm = (x / (W - 1)).clamp(eps, 1 - eps)
    y_norm = (y / (H - 1)).clamp(eps, 1 - eps)
    rx = torch.log(x_norm / (1 - x_norm))
    ry = torch.log(y_norm / (1 - y_norm))
    sx_raw = (sx - min_scale).clamp_min(eps)
    sy_raw = (sy - min_scale).clamp_min(eps)
    rsx = torch.log(torch.exp(sx_raw) - 1)
    rsy = torch.log(torch.exp(sy_raw) - 1)
    rtheta = theta
    r_norm = r.clamp(eps, 1 - eps)
    g_norm = g.clamp(eps, 1 - eps)
    b_norm = b.clamp(eps, 1 - eps)
    rr = torch.log(r_norm / (1 - r_norm))
    rg = torch.log(g_norm / (1 - g_norm))
    rb = torch.log(b_norm / (1 - b_norm))
    alpha_norm = alpha.clamp(eps, 1 - eps)
    ralpha = torch.log(alpha_norm / (1 - alpha_norm))
    return torch.cat([rx, ry, rsx, rsy, rtheta, rr, rg, rb, ralpha], dim=1)
```

**Edge Cases and Pitfalls:**
- **Numerical Stability:** Inverse sigmoid and inverse softplus require inputs strictly within $(0, 1)$ and $(0, \infty)$ respectively [S1, unofficial]. Clamping with $\epsilon$ is mandatory to prevent `NaN` or `Inf` gradients [G].
- **Scale Minimum:** The `min_scale` parameter prevents scales from collapsing to zero, which can cause numerical instability in rendering or optimization [S1, unofficial].
- **Rotation:** Rotation is unconstrained, meaning it can take any real value [S1, unofficial]. This is handled directly without activation [G].

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of Gaussians [G]. The operations are element-wise and independent [G].
- **Memory Complexity:** $O(N)$ for storing the input and output tensors [G].
- **Strengths:** Simple, differentiable, and ensures valid parameter ranges for optimization [G].
- **Limitations:** The choice of activation functions (sigmoid for position/color/opacity, softplus for scale) imposes specific inductive biases [G]. For example, sigmoid constrains positions to a bounded range, which may not be suitable for unbounded scenes without coordinate normalization [G].

## Background
This parameterization is used in 2D Gaussian Splatting methods that utilize neural networks to predict Gaussian parameters from latent codes or other inputs [S1, unofficial]. It ensures that the raw outputs of the network are transformed into valid physical parameters before rendering and that gradients can be backpropagated correctly through the activation functions [S1, unofficial]. The specific formulation with `min_scale=0.5` and sigmoid/softplus activations is documented in the context of PCA-initialized 2D Gaussian Splatting [S1, unofficial].

## Sources
[S1] mohammedawad99/2d-gaussian-splatting-pca-init, https://github.com/mohammedawad99/2d-gaussian-splatting-pca-init, fetched 2026-11-05 (unofficial)
