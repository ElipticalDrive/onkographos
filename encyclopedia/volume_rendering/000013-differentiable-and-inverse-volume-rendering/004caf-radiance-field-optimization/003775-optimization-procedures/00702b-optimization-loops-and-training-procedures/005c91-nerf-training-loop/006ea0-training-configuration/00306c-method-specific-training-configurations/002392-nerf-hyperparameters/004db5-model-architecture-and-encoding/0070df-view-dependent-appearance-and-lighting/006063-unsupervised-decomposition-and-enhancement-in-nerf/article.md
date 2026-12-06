# Unsupervised Decomposition and Enhancement in NeRF

Also called: LLNeRF, Lighting up NeRF

## Overview
This method decomposes the view-dependent color in a Neural Radiance Field (NeRF) into a view-dependent lighting component and a view-independent reciprocal color basis, then enhances the lighting component without ground truth supervision [S1]. It addresses the problem of color distortion and noise bias in low-light image synthesis by correcting the convergence bias introduced by non-linear ISP processes in RAW images [S1]. Unlike 2D Retinex methods that require ground truth, this approach leverages 3D geometry and priors to constrain the decomposition and enhancement [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** Spatial coordinates $\tau$, view directions $\mathbf{d}$, and low-light RAW training images [S1].
- **Outputs:** Enhanced color $\hat{c}$, enhanced image $I_e$, and enhancement parameters $\alpha, \gamma$ [S1].

**Data Structures:**
The model consists of three main neural network components [S1]:
1. **Lighting MLP ($F_1$):** Takes $\tau$ and $\mathbf{d}$ as input [S1].
2. **Reciprocal MLP ($F_2$):** Takes $\tau$ as input [S1].
3. **Enhancement Model ($\phi$):** Composed of Feature MLP 1 (8x256 channels), Feature MLP 2 (1x256 channels), a Coeff MLP (outputs $\alpha$ as a 1-channel scalar and $\gamma$ as a 3-channel vector), and a Color MLP (3-channel output) [S1].

**Formulas:**
The decomposition is defined as [S1]:
$$ v = F_1(\tau, \mathbf{d}; \Theta_{F1}) $$
$$ r = F_2(\tau; \Theta_{F2}) $$
$$ c = v \circ r $$
where $\circ$ denotes pixel-wise multiplication [S1].

The enhancement function $\phi$ applies dynamic gamma correction to $v$ [S1]:
$$ \hat{v} = \phi(v) = \left( \frac{v}{\gamma_0} \right)^{\frac{\alpha}{1+\gamma}} $$
where $\alpha$ is a scalar adjusting global lighting gain, $\gamma$ is a 3D vector for color distortion correction, and $\gamma_0$ is a fixed initialization value for the non-linear transform [S1].

The enhanced color $\hat{c}$ and enhanced image $I_e$ are computed as [S1]:
$$ \hat{c} = \hat{v} \circ r $$
$$ I_e = \{ \hat{c}_r \}, \quad \text{where } \hat{c}_r = \sum_i w_i \hat{v}_i \circ r_i $$
summing over all samples $i$ along the ray with weights $w_i$ [S1].

**Loss Functions:**
1. **Gray-world Prior-based Colorimetric Supervision ($L_c$):** Corrects bias and improves brightness [S1]:
   $$ L_c = \mathbb{E}[(\hat{c}_r - e)^2] + \lambda_1 \mathbb{E}\left[ \frac{\text{var}_c(\hat{c}_r)}{\beta_1 + \text{var}_c(r_r)} \right] + \lambda_2 \|\gamma\|^2 $$
   where $e=0.55$ is the target brightness, $\text{var}_c$ is channel-wise variance, and $\lambda_1, \lambda_2, \beta_1$ are hyper-parameters [S1].

2. **Smoothness Prior-based Supervision ($L_s$):** Constrains the gradient of integrated coefficients with respect to the integrated view-dependent component $v_r$ to preserve local structure [S1]:
   $$ L_s = L_{s\alpha} + L_{s\gamma} $$
   $$ L_{s\alpha} = \frac{1}{2} \left[ \frac{(\alpha_r - \alpha_{rh})^2}{(v_r - v_{rh})^2 + \epsilon_1} + \frac{(\alpha_r - \alpha_{rv})^2}{(v_r - v_{rv})^2 + \epsilon_1} \right] $$
   where $\alpha_{rh}, \alpha_{rv}, v_{rh}, v_{rv}$ are integrated values of neighboring rays in horizontal and vertical directions. $\epsilon_1$ prevents division by zero [S1].

3. **Data Supervision:** Optimizes the radiance field geometry using RAW data [S1]:
   $$ \mathcal{L}_{data} = \mathbb{E}[\eta(\tilde{c}_r) - \eta(c_r)] $$
   where $\tilde{c}_r$ is the observed RAW pixel, $c_r$ is the predicted color, and $\eta(y) = \log(y + \epsilon_2)$ is a tone mapping function amplifying errors in dark regions. $\epsilon_2$ is a small constant [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_enhanced_color(spatial_coords, view_dirs, weights, 
                           F1, F2, phi, hyperparams):
    # 1. Decompose into lighting (v) and reciprocal (r) components
    v = F1(spatial_coords, view_dirs) 
    r = F2(spatial_coords)
    
    # 2. Apply enhancement function phi to v
    alpha, gamma = phi(v)
    
    # Dynamic gamma correction
    gamma0 = hyperparams['gamma0']
    enhanced_v = (v / gamma0) ** (alpha / (1 + gamma))
    
    # 3. Compute enhanced color per sample
    enhanced_c_sample = enhanced_v * r
    
    # 4. Volume render the enhanced color (weighted sum along ray)
    enhanced_color = sum(w * c for w, c in zip(weights, enhanced_c_sample))
    
    return enhanced_color

def compute_losses(enhanced_color, raw_image, r_component, 
                   alpha, gamma, v_component, neighbors, hyperparams):
    e = hyperparams['e']
    lambda1 = hyperparams['lambda1']
    lambda2 = hyperparams['lambda2']
    beta1 = hyperparams['beta1']
    epsilon1 = hyperparams['epsilon1']
    epsilon2 = hyperparams['epsilon2']
    
    # 1. Gray-world Prior Loss (Lc)
    term1 = sum((c - e)**2 for c in enhanced_color) / len(enhanced_color)
    
    def channel_variance(arr):
        return [sum((c - sum(c)/3)**2 for c in ray) / 3 for ray in arr]
            
    var_c_enhanced = channel_variance(enhanced_color)
    var_c_r = channel_variance(r_component)
    term2 = lambda1 * sum(v / (beta1 + vr) for v, vr in zip(var_c_enhanced, var_c_r)) / len(var_c_enhanced)
    
    term3 = lambda2 * sum(g**2 for g in gamma) / len(gamma)
    
    Lc = term1 + term2 + term3
    
    # 2. Smoothness Loss (Ls)
    alpha_h = neighbors['alpha_h']
    alpha_v = neighbors['alpha_v']
    v_h = neighbors['v_h']
    v_v = neighbors['v_v']
    
    denom_h = [(vh - vc)**2 + epsilon1 for vh, vc in zip(v_h, v_component)]
    denom_v = [(vv - vc)**2 + epsilon1 for vv, vc in zip(v_v, v_component)]
    
    Lsa = 0.5 * (sum((ah - a)**2 / dh for ah, a, dh in zip(alpha_h, alpha, denom_h)) / len(alpha_h) +
                 sum((av - a)**2 / dv for av, a, dv in zip(alpha_v, alpha, denom_v)) / len(alpha_v))
    
    gamma_h = neighbors['gamma_h']
    gamma_v = neighbors['gamma_v']
    Lsg = 0.5 * (sum((gh - g)**2 / dh for gh, g, dh in zip(gamma_h, gamma, denom_h)) / len(gamma_h) +
                 sum((gv - g)**2 / dv for gv, g, dv in zip(gamma_v, gamma, denom_v)) / len(gamma_v))
                 
    Ls = Lsa + Lsg
    
    # 3. Data Loss (L_data)
    def tone_mapping(y):
        return math.log(y + epsilon2)
        
    L_data = sum(tone_mapping(ri) - tone_mapping(ec) for ri, ec in zip(raw_image, enhanced_color)) / len(raw_image)
    
    total_loss = Lc + Ls + L_data
    return total_loss
```

**Parameters:**
- $\alpha$: Scalar output by $\phi$, adjusts global lighting gain [S1].
- $\gamma$: 3D vector output by $\phi$, corrects color distortion [S1].
- $\gamma_0$: Fixed initialization value for the non-linear transform [S1].
- $e$: Hyper-parameter for gray-world prior, set to 0.55 [S1].
- $\lambda_1, \lambda_2, \beta_1$: Hyper-parameters for $L_c$ [S1].
- $\epsilon_1$: Small constant in smoothness loss denominator [S1].
- $\epsilon_2$: Small constant in tone mapping function [S1].

**Pitfalls:**
- In RAW images, non-linear ISP processes change the noise distribution [S1]. Without correction, the predicted color $c_r$ converges to a biased value $\bar{c} + b$ instead of the true color $\bar{c}$, leading to color distortions [S1]. The method mitigates this via the gray-world prior and smoothness constraints [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1]
- **Memory Complexity:** Not given in the sources. [S1]
- **Strengths:** Unsupervised; leverages 3D geometry to constrain decomposition; corrects color bias in low-light RAW images; preserves geometry while enhancing lighting [S1].
- **Limitations:** Relies on the assumption that noise in RAW images is zero-mean before ISP [S1]. Performance depends on the quality of the gray-world prior assumption [S1].
- **When to use:** Low-light image synthesis where ground truth is unavailable and color accuracy is critical [S1].
- **When not to use:** When ground truth is available and supervised methods might be more effective; when the scene does not adhere to the gray-world prior [S1].

## Background
The method was proposed in "Lighting up NeRF via Unsupervised Decomposition and Enhancement" [S1]. It builds on the observation that view-dependent color variations are often dominated by lighting, which can be separated from the material color basis [S1]. It addresses limitations of 2D Retinex methods that require ground truth [S1].

## Sources
[S1] Lighting up NeRF via Unsupervised Decomposition and Enhancement, https://doi.org/10.1109/iccv51070.2023.01161, fetched 2026-10-29
