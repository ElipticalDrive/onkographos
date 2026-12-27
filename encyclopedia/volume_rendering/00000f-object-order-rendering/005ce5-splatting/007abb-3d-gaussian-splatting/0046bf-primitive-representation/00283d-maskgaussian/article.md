# MaskGaussian

Also called: Mask-based pruning, Masked Gaussian Splatting

## Overview
MaskGaussian is a differentiable rendering method that models 3D Gaussian primitives as probabilistic entities, attaching a learnable inclusion probability to each primitive to control model size during training [S2]. It solves the problem of sub-optimized reconstruction caused by deterministic pruning, where Gaussians removed early in training cannot recover even if they become important later [S2]. It sets itself apart from standard mask-based pruning (e.g., Compact3DGS) by applying the mask during alpha-compositing rather than to Gaussian attributes like opacity or scale, ensuring that masked-out Gaussians still participate in rasterization and receive meaningful gradients [S2].

## How it works
**Inputs and Outputs:**
- **Inputs:** 3D Gaussian primitives (mean $\boldsymbol{\mu}$, covariance $\Sigma$, color $\mathbf{c}$, base opacity $\alpha$), camera parameters, and a target scene [S2].
- **Outputs:** A rendered 2D image and a set of pruned 3D Gaussians (those with high existence probability) [S2].

**Data Structures:**
Each Gaussian $i$ is augmented with two learnable mask scores (logits) $s_i \in \mathbb{R}^2$ [S2]. These logits are optimized alongside the primitive's geometric and appearance attributes [S2].

**Numbered Steps:**

1.  **Mask Sampling:** For each Gaussian $i$, sample a binary mask $\mathcal{M}_i \in \{0, 1\}$ indicating presence or absence [S2]. This is done by applying the Gumbel-Softmax relaxation to the log-softmax of the two logits $s_i$, using a straight-through estimator to allow gradients to flow to $s_i$ [S1, unofficial][S2].
    $$ \mathcal{M}_i = \text{StraightThrough}(\text{GumbelSoftmax}(\log \text{softmax}(s_i); \tau)) $$
    The temperature parameter is $\tau = 1$ [S1, unofficial].

2.  **Standard Splatting (Alpha Generation):** Splat all Gaussians in the standard way *without* applying the mask to their attributes [S2]. This computes the projected opacity $\alpha_i$ and color $\mathbf{c}_i$ for every Gaussian, ensuring that even masked-out Gaussians generate valid alpha values and pass through the alpha-filtering stage [S2].

3.  **Masked Rasterization:** Perform alpha-compositing from front to back [S2]. Apply the mask $\mathcal{M}_i$ to the transmittance attenuation and color accumulation steps [S2].
    -   **Transmittance Update:**
        $$ T_{i+1} = \mathcal{M}_i \cdot (1 - \alpha_i) \cdot T_i + (1 - \mathcal{M}_i) \cdot T_i $$
        If $\mathcal{M}_i = 1$, transmittance attenuates by $(1-\alpha_i)$ [S2]. If $\mathcal{M}_i = 0$, transmittance remains unchanged ($T_{i+1} = T_i$) [S2].
    -   **Color Accumulation:**
        $$ \mathbf{c}(\mathbf{x}) = \sum_{i=1}^N \mathcal{M}_i \cdot \mathbf{c}_i \cdot \alpha_i \cdot T_i $$
        Masked Gaussians ($\mathcal{M}_i=0$) contribute zero color to the pixel but remain in the computation pipeline [S2].

4.  **Gradient Backpropagation:** Compute the loss $L$ and backpropagate to the mask logits $s_i$ [S2]. The gradient with respect to the mask $\mathcal{M}_i$ is derived as [S2]:
    $$ \frac{\partial L}{\partial \mathcal{M}_i} = \alpha_i \cdot T_i \cdot \frac{\partial L}{\partial \mathbf{c}(\mathbf{x})} \cdot (\mathbf{c}_i - \mathbf{b}_{i+1}) $$
    where $\mathbf{b}_{i+1}$ is the background color rendered behind the $i$-th Gaussian:
    $$ \mathbf{b}_{i+1} = \sum_{j=i+1}^N \mathcal{M}_j \cdot \mathbf{c}_j \cdot \alpha_j \cdot T_j $$
    This gradient allows unsampled (masked-out) Gaussians to receive updates based on their "virtual" contribution [S2].

5.  **Loss Function:** The total loss combines the rendering loss and a sparsity term [S1, unofficial][S2]:
    $$ L = L_{render} + \lambda_m \cdot L_m $$
    Where $L_{render}$ is typically $(1 - \lambda_D)L_1 + \lambda_D L_{D-SSIM}$ [S1, unofficial], and $L_m$ is the squared loss on the average number of Gaussians:
    $$ L_m = \left( \frac{1}{N} \sum_{i=1}^N \mathcal{M}_i \right)^2 $$
    The hyperparameter $\lambda_m$ balances the trade-off between rendering quality and model size [S2].

6.  **Pruning Procedure:** Periodically remove Gaussians that are consistently sampled as absent [S2]. Sample each Gaussian 10 times [S2]. If a Gaussian is never sampled (mask is 0 in all 10 draws), it is permanently deleted [S1, unofficial][S2]. This is applied at every densification step and every 1,000 iterations after densification ends [S1, unofficial][S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def softmax(x):
    max_val = max(x)
    exps = [math.exp(v - max_val) for v in x]
    sum_exps = sum(exps)
    return [e / sum_exps for e in exps]

def project_gaussian(g, camera):
    """Computes 2D screen-space properties for a single Gaussian."""
    # Transform 3D covariance to 2D via view matrix W and projection Jacobian J [G]
    # Compute projected opacity alpha_i and color c_i from SH and alpha_base [G]
    # Return dict with 'alpha', 'color', 'depth', 'screen_coords'
    pass  # Standard 3DGS rasterization projection [G]

def mask_gaussian_forward(gaussians, logits, camera, height, width):
    """
    gaussians: list of dicts with 'mu', 'cov', 'sh_coeffs', 'alpha_base'
    logits: list of [s_i0, s_i1] for each Gaussian
    camera: projection matrix and view parameters
    height, width: image dimensions
    Returns: rendered_image, intermediates for backward pass, masks
    """
    # 1. Project all Gaussians to 2D screen space
    projected = []
    for g in gaussians:
        proj = project_gaussian(g, camera)
        projected.append(proj)
        
    # 2. Sort by depth (front to back)
    projected.sort(key=lambda p: p['depth'])
    
    # 3. Initialize screen buffers
    image = [[0.0, 0.0, 0.0] for _ in range(height * width)]
    transmittance = [1.0] * (height * width)
    
    # Store intermediates for backward pass
    intermediates = []
    masks = []
    
    # 4. Mask sampling (Gumbel-Softmax with straight-through)
    for s in logits:
        u1, u2 = random.random(), random.random()
        g1, g2 = -math.log(-math.log(u1)), -math.log(-math.log(u2))
        y = [s[0] + g1, s[1] + g2]
        soft = softmax([v / 1.0 for v in y])  # tau = 1
        hard = [1.0, 0.0] if soft[0] > soft[1] else [0.0, 1.0]
        masks.append(hard[0])  # M_i in {0, 1}
        intermediates.append({'soft': soft, 'hard': hard[0]})
        
    # 5. Rasterization
    for i, p in enumerate(projected):
        M_i = masks[i]
        alpha_i = p['alpha']
        c_i = p['color']
        coords = p['screen_coords']
        T_i = transmittance[coords]
        
        # Store T_i and c_i for b_{i+1} calculation
        intermediates[i]['T_i'] = T_i
        intermediates[i]['c_i'] = c_i
        intermediates[i]['alpha_i'] = alpha_i
        
        # Update transmittance and color according to formulas
        if M_i == 1.0:
            color_contrib = [c_i[k] * alpha_i * T_i for k in range(3)]
            image[coords] = [image[coords][k] + color_contrib[k] for k in range(3)]
            transmittance[coords] = T_i * (1.0 - alpha_i)
        else:
            # M_i == 0: transmittance unchanged, color contrib 0
            pass
            
    return image, intermediates, masks

def mask_gaussian_backward(intermediates, masks, grad_color):
    """
    grad_color: gradient of loss w.r.t. final image color (shape (3,) per pixel)
    Returns: gradients for logits
    """
    grad_logits = []
    accumulated_color = [0.0, 0.0, 0.0]
    
    # Iterate backwards to compute b_{i+1}
    for i in range(len(intermediates) - 1, -1, -1):
        inter = intermediates[i]
        M_i = masks[i]
        alpha_i = inter['alpha_i']
        c_i = inter['c_i']
        T_i = inter['T_i']
        
        # b_{i+1} is the accumulated color from later Gaussians
        b_i_plus_1 = accumulated_color
        
        # Gradient w.r.t mask M_i
        # dL/dM_i = alpha_i * T_i * (dL/dc(x)) . (c_i - b_{i+1})
        dL_dc = grad_color
        dL_dM = alpha_i * T_i * sum(dL_dc[k] * (c_i[k] - b_i_plus_1[k]) for k in range(3))
        
        # Straight-through: gradient flows to soft probabilities
        soft = inter['soft']
        grad_logits.append([dL_dM * soft[0], dL_dM * soft[1]])
        
        # Update accumulated color for next iteration (backwards)
        if M_i == 1.0:
            accumulated_color = [accumulated_color[k] + c_i[k]*alpha_i*T_i for k in range(3)]
            
    return grad_logits
```

**Parameters:**
-   $\tau$ (Temperature): 1 [S1, unofficial].
-   $\lambda_m$ (Sparsity weight): 0.1 (iterations 19,000–20,000), 0.0005 (0–30,000 iterations), or 0.001 (0–30,000 iterations) [S2]. Note that [S1, unofficial] cites a value of $5 \times 10^{-4}$ for a similar sparsity term in a related context, but [S2] explicitly defines $\lambda_m$ for the squared loss $L_m$ with the values above.
-   Pruning frequency: Every 1,000 iterations after densification ends, and at every densification step [S1, unofficial][S2].
-   Sample count for pruning: 10 independent draws [S1, unofficial][S2].

**Edge Cases and Pitfalls:**
-   **Irreversibility:** Once a mask logit is pushed negative, the gradient reaching it is too weak to pull it back, even if sparsity pressure is released. Masked primitives do not recover [S1, unofficial].
-   **Gradient Binding:** Unlike methods that multiply masks with opacity or scale, MaskGaussian does not bind mask gradients to these attributes. This prevents fine Gaussians from being disadvantaged by negative gradients intended to shrink them [S2].
-   **Zero Density Filtering:** Previous methods that multiply masks with opacity result in zero density $\alpha$, causing the Gaussian to be filtered out before rasterization and preventing gradient updates. MaskGaussian avoids this by applying the mask during blending [S2].

## Subtopics

### [Sparsity Regularization for Pruning](9357-sparsity-regularization-for-pruning.md)
A technique used within MaskGaussian to guide the learnable mask parameters toward a condensed representation by promoting both fine-grained sparsity and structural coherence. It uses an L2 norm on group activations to encourage switching off entire anchors together, differing from standard L1 penalties.

## Operating characteristics
-   **Time Complexity:** Not given in the sources.
-   **Memory Complexity:** Not given in the sources.
-   **Measured Performance:**
    -   **Mip-NeRF360:** 27.43 PSNR, 1.205M Gaussians, 384.7 FPS (vs. 3DGS: 27.45 PSNR, 3.204M Gaussians, 187.8 FPS) [S2].
    -   **Tanks & Temples:** 23.72 PSNR, 0.590M Gaussians, 558.3 FPS (vs. 3DGS: 23.74 PSNR, 1.825M Gaussians, 254.5 FPS) [S2].
    -   **Deep Blending:** 29.69 PSNR, 0.694M Gaussians, 637.1 FPS (vs. 3DGS: 29.53 PSNR, 2.815M Gaussians, 201.3 FPS) [S2].
    -   Pruning ratios: 62.4%, 67.7%, and 75.3% with speedups of 2.05x, 2.19x, and 3.16x respectively [S2].
-   **Strengths:** Allows masked Gaussians to receive gradients, enabling dynamic assessment of their contribution. Avoids the "zero density" problem of attribute-based masking [S2].
-   **Limitations:** The sparsity weight $\lambda_m$ does not directly control the final model size; the resulting size varies by scene texture and densification supply [S1, unofficial]. The mask is effectively irreversible [S1, unofficial].

## Background
MaskGaussian was introduced to address the limitations of deterministic pruning in 3D Gaussian Splatting, where pruned Gaussians cannot recover [S2]. It builds on Compact3DGS by making pruning probabilistic and introduces masked-rasterization to allow gradients to flow to unsampled Gaussians [S2]. The method was published in 2025 [S2].

## Sources
[S1] One Setting, Any Scene: Tuning-Free Model-Size Control for 3D Gaussian Splatting, https://doi.org/10.21203/rs.3.rs-10987108/v1, fetched 2026-10-26 (unofficial)
[S2] MaskGaussian: Adaptive 3D Gaussian Representation from Probabilistic Masks, https://doi.org/10.1109/cvpr52734.2025.00072, fetched 2026-10-30
