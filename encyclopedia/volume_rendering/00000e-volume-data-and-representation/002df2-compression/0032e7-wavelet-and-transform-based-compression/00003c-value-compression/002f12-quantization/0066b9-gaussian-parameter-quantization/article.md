# Gaussian Parameter Quantization

Also called: AIR Quantization, Quantization Schemes for AIR

## Overview
Gaussian Parameter Quantization is a set of methods applied to the predicted parameters of 2D Gaussian Splatting representations to reduce bit-per-pixel (bpp) and inference time while maintaining reconstruction quality [S1, unofficial]. It addresses the challenge of compressing feed-forward predicted Gaussian primitives without reintroducing per-image iterative post-optimization, which is common in optimization-based pipelines [S1, unofficial]. Unlike sibling methods that may rely on fixed bit-widths or vector quantization, this approach focuses on adaptive range parameterization for uniform quantization, specifically comparing Per-image Range, Learned Global Range, and Adaptive Range variants [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of predicted Gaussian parameters $G$ (position, scale, rotation, color, opacity) for a specific image [S1, unofficial].
*   **Output:** Quantized Gaussian parameters $\hat{G}$ and the metadata required to decode them, such as the quantization ranges [S1, unofficial].

**Data Structures:**
The method operates on standard Gaussian splatting attributes [S1, unofficial]. The specific bit allocation and decoding rules are not fully disclosed in the primary text, though comparisons reference Image-GS using 16-bit for position/scale and 8-bit for rotation/color [S1, unofficial].

**Parameters:**
*   $\bar{\alpha}$: Learnable base scale for the quantization range [S1, unofficial].
*   $\bar{\beta}$: Learnable base shift for the quantization range [S1, unofficial].
*   $g(\cdot)$: A neural network head that predicts bounded image-dependent offsets [S1, unofficial].
*   $z_{cls}$: The [CLS] token embedding from the Vision Transformer (ViT) backbone [S1, unofficial].
*   $\gamma$: Weight for the quantization error loss term [S1, unofficial].
*   $Q(\cdot)$: The uniform quantization function [S1, unofficial].

**Steps:**
1.  **Initialize Base Ranges:** Maintain global learnable base scale $\bar{\alpha}$ and shift $\bar{\beta}$ for each Gaussian parameter type [S1, unofficial].
2.  **Predict Offsets:** Compute image-dependent offsets $[\Delta\alpha, \Delta\beta]$ using the network head $g$ on the ViT [CLS] token $z_{cls}$:
    $$ [\Delta\alpha, \Delta\beta] = g(z_{cls}) $$
    [S1, unofficial]
3.  **Compute Effective Range:** Calculate the effective quantization parameters for the image:
    $$ \alpha = \bar{\alpha} + \Delta\alpha $$
    $$ \beta = \bar{\beta} + \Delta\beta $$
    [S1, unofficial]
4.  **Quantize:** Apply uniform quantization $Q(\cdot)$ to the Gaussian parameters $G$ using the effective range $(\alpha, \beta)$ [S1, unofficial].
5.  **Training (Quantization-Aware):** During finetuning, quantization is enabled only on the final-stage Gaussian set $G_S$ [S1, unofficial]. The model is trained using a combined loss:
    $$ L_q = L_{render}(R(Q(G_S)), I_{gt}) + \gamma L_{err} $$
    where $L_{render}$ is the rendering loss between the rendered image from quantized Gaussians and the ground truth, and $L_{err}$ penalizes the quantization error [S1, unofficial].
6.  **Gradient Estimation:** Use the Straight-Through Estimator (STE) to pass gradients through the non-differentiable rounding operator in $Q(\cdot)$ during backpropagation [S1, unofficial].
7.  **Inference:** The pipeline remains fully feed-forward, with the quantization range adjusted adaptively for each image using the predicted offsets, avoiding iterative fitting [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_parameter_quantization(G, z_cls, alpha_bar, beta_bar, g):
    # 1. Predict image-dependent offsets from ViT [CLS] token
    delta_alpha, delta_beta = g(z_cls)
    # 2. Compute effective quantization range
    alpha = alpha_bar + delta_alpha
    beta = beta_bar + delta_beta
    # 3. Apply uniform quantization Q(·) to Gaussian parameters
    # Note: Exact bit allocation and decoding rules are provided in supplementary material [S1, unofficial]
    G_quantized = uniform_quantize(G, alpha, beta)
    return G_quantized, alpha, beta

def train_quantization(G_S, I_gt, Q, R, gamma):
    # 4. Enable quantization only on final-stage Gaussian set G_S
    G_q = Q(G_S)
    # 5. Compute quantization-aware rendering loss
    I_pred = R(G_q)
    L_render = compute_rendering_loss(I_pred, I_gt)
    L_err = compute_quantization_error_loss(G_S, G_q)
    L_q = L_render + gamma * L_err
    return L_q
```

**Edge Cases and Pitfalls:**
*   **Range Selection:** Direct quantization requires an appropriate range; deriving it via iterative fitting reintroduces per-image post-optimization, which is unsuitable for feed-forward settings [S1, unofficial].
*   **Non-Differentiability:** The rounding operator is non-differentiable; this is handled by the Straight-Through Estimator (STE) [S1, unofficial].

## Subtopics

### Per-image Range
A quantization variant that directly uses the parameter range of each predicted Gaussian set, adapting to the specific statistics of the predicted Gaussians for each image [S1, unofficial]. In comparisons, it achieves 29.37 dB PSNR, 0.973 MS-SSIM, 0.234 LPIPS, 3.14 bpp, and 298 ms inference time [S1, unofficial].

### Learned Global Range
A quantization variant that learns a fixed global quantization range for all images, without adapting to individual image statistics during inference [S1, unofficial]. In comparisons, it achieves 29.17 dB PSNR, 0.975 MS-SSIM, 0.223 LPIPS, 3.21 bpp, and 298 ms inference time [S1, unofficial].

### Adaptive Range
A quantization variant that adjusts a global range with image-dependent offsets predicted from the ViT [CLS] token, combining the stability of a global base with the flexibility of image-specific adaptation without iterative fitting [S1, unofficial]. In comparisons, it achieves 30.23 dB PSNR, 0.979 MS-SSIM, 0.214 LPIPS, 3.28 bpp, and 300 ms inference time [S1, unofficial].

### Image-Adaptive Quantization with ViT Offsets
This variant describes the specific implementation of the Adaptive Range method using a ViT backbone [S1, unofficial]. It uses uniform quantization with a global base quantizer and image-adaptive offsets predicted from the ViT [CLS] token to avoid per-image post-optimization [S1, unofficial]. Key details include maintaining learnable base scale $\bar{\alpha}$ and shift $\bar{\beta}$, predicting bounded offsets $[\Delta\alpha, \Delta\beta] = g(z_{cls})$, and using the Straight-Through Estimator (STE) for gradients [S1, unofficial]. Quantization is enabled only on the final-stage Gaussian set $G_S$ during finetuning, with a quantization-aware rendering loss added [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The method is fully feed-forward, avoiding the iterative optimization loops required by methods like GaussianImage [S1, unofficial]. Inference times are comparable across quantization variants (approx. 298–300 ms) and slightly slower than the unquantized baseline (292 ms) due to the overhead of the offset prediction network and quantization operations [S1, unofficial].

**Measured Performance:**
Evaluated on the DIV2K dataset with a patch size of 7 [S1, unofficial]:
*   **AIR w/o Quantization:** 30.76 dB PSNR, 0.984 MS-SSIM, 0.193 LPIPS, 0.193 bpp [S1, unofficial].
*   **AIR + Per-image Range:** 29.37 dB PSNR, 0.973 MS-SSIM, 0.234 LPIPS, 3.14 bpp, 298 ms [S1, unofficial].
*   **AIR + Learned Global Range:** 29.17 dB PSNR, 0.975 MS-SSIM, 0.223 LPIPS, 3.21 bpp, 298 ms [S1, unofficial].
*   **AIR + Adaptive Range:** 30.23 dB PSNR, 0.979 MS-SSIM, 0.214 LPIPS, 3.28 bpp, 300 ms [S1, unofficial].

**Comparison with Siblings:**
*   **GaussianImage:** Achieves 26.42 dB PSNR with 3.51 bpp and 4446 Gaussians [S1, unofficial]. It requires 300 iterations of refinement on the converged full-precision representation, making it slower and less suitable for feed-forward applications [S1, unofficial].
*   **Image-GS:** Achieves 30.17 dB PSNR with 6.04 bpp and 3091 Gaussians [S1, unofficial]. It is optimized from scratch for 600 iterations with specific bit-widths (16-bit for position/scale, 8-bit for rotation/color) [S1, unofficial]. AIR's Adaptive Range achieves competitive PSNR (30.23 dB) to Image-GS (30.17 dB) while using a significantly lower bitrate (3.28 vs 6.04 bpp) and avoiding per-image iterative fitting [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Fully feed-forward inference; avoids per-image iterative fitting; Adaptive Range provides a good balance between quality and bitrate; lower inference time compared to optimization-based quantization methods [S1, unofficial].
*   **Limitations:** Requires training a quantization-aware model; the specific bit allocation details are not fully disclosed in the primary text; performance is dependent on the quality of the ViT backbone and the offset prediction head [S1, unofficial].

## Background
Gaussian Parameter Quantization was introduced in the context of the AIR (Amortized Image Reconstruction) framework, a self-supervised feed-forward 2D Gaussian Splatting reconstruction method [S1, unofficial]. The work was published as a preprint in 2026 [S1, unofficial]. The method builds upon prior work in Gaussian Image compression, such as GaussianImage and Image-GS, aiming to provide a more efficient, feed-forward alternative that avoids the computational cost of iterative refinement [S1, unofficial].

## Sources
[S1] AIR: Amortized Image Reconstruction Framework for Self-Supervised Feed-Forward 2D Gaussian Splatting, https://doi.org/10.48550/arXiv.2605.20820, fetched 2026-10-29 (unofficial)
