# Ray-Confidence Modeling
## Overview
Ray-confidence modeling estimates the reliability of volumetric primitives based on ray coverage to adaptively control their shape and regularization strength [S1]. It solves the problem of over-smoothing or artifacts in sparse-view reconstruction by assigning higher confidence (and thus sharper, Gaussian-like shapes) to well-observed regions and lower confidence (heavier tails) to occluded or sparsely sampled areas [S1].
## How it works
**Inputs:**
- Set of learnable 3D Student’s $t$ primitives $M_T = \{T_i\}_{i=1}^M$ [S1].
- Ray coverage metric $c_i \in [0, 1]$ for each primitive $i$, representing the fraction of the primitive's support sphere covered by rays [S1].
- Current degrees of freedom $\nu_i$ for each primitive [S1].
- Primitive local axes scaling factors $a_i, b_i, c_i$ and camera direction vectors $u_{ij}$ [S1].
**Outputs:**
- Target degrees of freedom $\nu_i^{\text{target}}$ for each primitive [S1].
- Regularization loss $\mathcal{L}_\nu$ [S1].
**Data Structures:**
- Primitive $i$ stores $\boldsymbol{\mu}_i \in \mathbb{R}^3$, $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$, $\nu_i \in \mathbb{R}$, $\rho_i \in \mathbb{R}$ [S1].
**Steps:**
1. **Compute Effective Directional Ratio $e_{ij}$:** For each primitive $i$ and camera $j$, compute $e_{ij} = \frac{\alpha}{\sqrt{(a_i u_{ij}^x)^2 + (b_i u_{ij}^y)^2 + (c_i u_{ij}^z)^2}}$, where $u_{ij}$ is the normalized direction from primitive center to camera in local coordinates, and $\alpha$ is a scaling factor [S1].
2. **Compute Ray Coverage Confidence $c_i$:** Calculate $c_i$, the fraction of the primitive's sphere covered by rays [S1]. The exact geometric integration method is not specified in the provided text [G].
3. **Compute Target Degrees of Freedom $\nu_i^{\text{target}}$:** Map the confidence $c_i$ to a target degree of freedom using a sigmoid function controlled by temperature $T$ [S1]:
   $$\text{logit}(c_i) = \log\left(\frac{c_i}{1 - c_i}\right)$$
   $$\nu_i^{\text{target}} = \nu_{\min} + (\nu_{\max} - \nu_{\min}) \cdot \sigma\left(\frac{\text{logit}(c_i)}{T}\right)$$
   where $\sigma(x) = \frac{1}{1 + e^{-x}}$ is the sigmoid function [S1]. High confidence ($c_i \to 1$) yields $\nu_i^{\text{target}} \to \nu_{\max}$ (Gaussian-like, sharp) [S1]. Low confidence ($c_i \to 0$) yields $\nu_i^{\text{target}} \to \nu_{\min}$ (heavy-tailed, robust to outliers) [S1].
4. **Compute Regularization Loss:** Apply a soft log-space Mean Squared Error (MSE) loss to regularize the current $\nu_i$ toward $\nu_i^{\text{target}}$ [S1]:
   $$\mathcal{L}_\nu = \frac{\lambda_\nu}{M} \sum_{i=1}^M \omega(c_i) \left( \log \nu_i - \log \nu_i^{\text{target}} \right)^2$$
   where $\omega(c_i)$ is a weighting function that emphasizes low-confidence primitives [S1]. The exact form of $\omega(c_i)$ is not specified in the provided text [G].
**Parameters:**
- Temperature $T$: Controls the steepness of the sigmoid mapping [S1].
- $\nu_{\min}, \nu_{\max}$: Bounds for degrees of freedom [S1].
- $\lambda_\nu$: Regularization weight [S1].
- $\alpha$: Scaling factor for directional ratio [S1].
**Edge Cases and Pitfalls:**
- **Boundary Values:** $c_i$ must be clamped away from $0$ and $1$ to avoid $\log(0)$ in the logit function [S1].
- **Coverage Computation:** The method for calculating $c_i$ (ray coverage fraction) is not detailed [G].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_confidence_modeling(c_values, nus, T, nu_min, nu_max, lambda_nu):
    """
    c_values: List of ray coverage fractions c_i for each primitive.
    nus: List of current degrees of freedom nu_i for each primitive.
    T: Temperature parameter.
    nu_min, nu_max: Bounds for degrees of freedom.
    lambda_nu: Regularization weight.
    """
    M = len(c_values)
    loss = 0.0
    target_nus = []
    
    for i in range(M):
        c = c_values[i]
        # Clamp to avoid log(0) or division by zero
        if c <= 0.0:
            c = 1e-9
        elif c >= 1.0:
            c = 1.0 - 1e-9
            
        logit_c = math.log(c / (1.0 - c))
        sigmoid_val = 1.0 / (1.0 + math.exp(-logit_c / T))
        target_nu = nu_min + (nu_max - nu_min) * sigmoid_val
        target_nus.append(target_nu)
        
        # omega(c_i) emphasizes low-confidence primitives; exact form not specified in sources [G]
        # weight = 1.0 - c  # Example placeholder
        
        log_diff = math.log(nus[i]) - math.log(target_nu)
        loss += log_diff ** 2  # Weight omitted due to unspecified form [G]
        
    loss = (lambda_nu / M) * loss
    return loss, target_nus
```
## Subtopics

### [Uncertainty-aware sensor model (beams)](22002-uncertainty-aware-sensor-model-beams.md)
A sensor model that incorporates angular uncertainty, improving reconstruction of thin objects and surfaces compared to a model that disregards it. On the Newer College dataset, it significantly improves the ability to reconstruct surfaces and thin objects at higher resolutions. On the Panoptic Flat dataset (no noise), there is no difference in performance between 'ours (rays)' and 'ours (beams)'.

### Uncertainty-agnostic sensor model (rays)
A sensor model that disregards angular uncertainty [S2]. On the Panoptic Flat dataset (no noise), there is no difference in performance between 'ours (rays)' and 'ours (beams)' [S2].

## Operating characteristics
- **Performance:** On the Newer College dataset, the uncertainty-aware model performs on par with TSDF-based methods (voxblox) in surface reconstruction and superior in thin object reconstruction [S2]. On the Panoptic Flat dataset (no noise), there is no difference in performance between 'ours (rays)' and 'ours (beams)' [S2].
- **Strengths:** Better reconstruction of thin objects and surfaces in noisy data [S2].
- **Limitations:** Performance gain is negligible in noise-free scenarios [S2].
## Background
The ray-confidence modeling method is part of the TR-GS framework, which uses Student’s $t$ primitives for volumetric representation [S1]. The framework was introduced in "TR-GS: High-Fidelity Sparse-View CT Volumetric Rendering via t-Distribution Gaussian Splatting and Ray-Confidence Modeling" [S1]. The method is evaluated in [S2], which compares 'ours (rays)' and 'ours (beams)' on the Newer College and Panoptic Flat datasets [S2].
## Sources
[S1] TR-GS: High-Fidelity Sparse-View CT Volumetric Rendering via t-Distribution Gaussian Splatting and Ray-Confidence Modeling, https://doi.org/10.1145/3767308.3835527, fetched 2026-10-27
[S2] Efficient volumetric mapping of multi-scale environments using wavelet-based compression, https://zenodo.org/records/7993757, fetched 2026-10-27
