# Gaussian Parameter Quantization

Also called: AIR Quantization, Quantization Schemes for AIR

## Overview
Gaussian Parameter Quantization is a set of methods applied to predicted Gaussian parameters to reduce bit-per-pixel (bpp) and inference time while maintaining reconstruction quality [S1, unofficial]. It solves the problem of high storage and latency costs of full-precision 2D Gaussian primitives by mapping continuous values to discrete indices [S1, unofficial]. It is distinguished from sibling methods like GaussianImage and Image-GS by performing quantization directly on the feed-forward prediction without requiring per-image iterative post-optimization or refinement [S1, unofficial]. Unlike standard scalar quantization which often uses fixed ranges, this method employs adaptive range strategies (Per-image, Learned Global, Adaptive) to balance reconstruction quality against bitrate and speed [S1, unofficial].

## How it works

**Inputs and Outputs**
*   **Input:** A set of predicted Gaussian primitives $G$ for a specific image, where each primitive contains continuous parameters (position, scale, rotation, color, opacity) [S1, unofficial].
*   **Output:** A quantized representation $Q(G)$ suitable for storage or transmission, and the corresponding rendered image [S1, unofficial].

**Data Structures**
The specific bit allocation and decoding rules are defined in the supplementary material of the source paper [S1, unofficial]. The source notes that Image-GS uses 16-bit for position and scale, and 8-bit for rotation and color [S1, unofficial]. For AIR variants, the bit allocation is kept consistent across compared methods to ensure fair evaluation, but exact bit-widths per attribute for AIR are "Not given in the sources" beyond the general bpp metrics [S1, unofficial].

**Parameters**
*   $\bar{\alpha}$: Learnable base scale for the quantization range [S1, unofficial].
*   $\bar{\beta}$: Learnable base shift for the quantization range [S1, unofficial].
*   $\Delta \alpha, \Delta \beta$: Image-dependent offsets predicted by a network $g$ [S1, unofficial].
*   $\gamma$: Weight for the quantization error loss term [S1, unofficial].
*   $Q(\cdot)$: The quantization function [S1, unofficial].
*   $R(\cdot)$: The rendering function [S1, unofficial].

**Steps**
1.  **Range Determination:** Determine the quantization range $[\alpha, \beta]$ based on the chosen variant [S1, unofficial]:
    *   *Per-image Range:* Calculate the min/max of the predicted Gaussian parameters for the current image [S1, unofficial].
    *   *Learned Global Range:* Use the fixed learned parameters $\bar{\alpha}, \bar{\beta}$ [S1, unofficial].
    *   *Adaptive Range:* Compute effective range parameters using offsets predicted from the ViT [CLS] token $z_{cls}$:
        $$ [\Delta \alpha, \Delta \beta] = g(z_{cls}) $$
        $$ \alpha = \bar{\alpha} + \Delta \alpha $$
        $$ \beta = \bar{\beta} + \Delta \beta $$
        [S1, unofficial]
2.  **Quantization:** Apply uniform quantization to each Gaussian parameter $p$ using the determined range $[\alpha, \beta]$ and target bit-depth [S1, unofficial]. The source notes that the rounding operator is non-differentiable [S1, unofficial].
3.  **Training (Quantization-Aware):** During the finetuning phase, quantization is enabled only on the final-stage Gaussian set $G_S$ [S1, unofficial]. The straight-through estimator (STE) is used to pass gradients through the rounding operator during backpropagation [S1, unofficial]. The total loss includes the standard rendering loss and a quantization error penalty:
    $$ L_q = L_{render}(R(Q(G_S)), I_{gt}) + \gamma L_{err} $$
    where $L_{err}$ penalizes the difference between the quantized and original parameters [S1, unofficial].
4.  **Inference:** The pipeline remains fully feed-forward [S1, unofficial]. The quantization range is adjusted adaptively for each image (in the Adaptive variant) or fixed (in Global/Per-image variants), and the Gaussian parameters are quantized directly without iterative fitting [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def quantize_gaussians(gaussians, quantization_mode, base_scale, base_shift, 
                       offset_predictor, cls_token, ste_enabled=True):
    """
    Quantize Gaussian parameters based on the specified mode.
    
    Args:
        gaussians: List of dicts with keys 'pos', 'scale', 'rot', 'color'.
        quantization_mode: 'per_image', 'global', or 'adaptive'.
        base_scale: Learnable base scale parameter ($\bar{\alpha}$) [S1, unofficial].
        base_shift: Learnable base shift parameter ($\bar{\beta}$) [S1, unofficial].
        offset_predictor: Neural network $g(z_{cls})$ for adaptive offsets [S1, unofficial].
        cls_token: ViT [CLS] token for adaptive mode [S1, unofficial].
        ste_enabled: Boolean flag for Straight-Through Estimator [S1, unofficial].
        
    Returns:
        quantized_gaussians: List of quantized Gaussian dicts.
    """
    quantized_gaussians = []
    
    # Determine range parameters
    if quantization_mode == 'per_image':
        # Calculate min/max for each attribute across the current Gaussian set
        min_vals = {}
        max_vals = {}
        for attr in ['pos', 'scale', 'rot', 'color']:
            vals = [g[attr] for g in gaussians]
            min_vals[attr] = min(vals)
            max_vals[attr] = max(vals)
        alpha = min_vals
        beta = max_vals
        
    elif quantization_mode == 'global':
        alpha = base_scale
        beta = base_shift
        
    elif quantization_mode == 'adaptive':
        # Predict bounded offsets from ViT CLS token
        delta_alpha, delta_beta = offset_predictor(cls_token)
        alpha = base_scale + delta_alpha
        beta = base_shift + delta_beta
        
    else:
        raise ValueError("Unknown quantization mode")

    for g in gaussians:
        q_g = {}
        for attr in ['pos', 'scale', 'rot', 'color']:
            val = g[attr]
            # Uniform quantization over [alpha, beta]
            a = alpha[attr] if isinstance(alpha, dict) else alpha
            b = beta[attr] if isinstance(beta, dict) else beta
            
            # Normalize to [0, 1]
            normalized = (val - a) / (b - a)
            normalized = max(0.0, min(1.0, normalized))
            
            # Quantize to integer levels (e.g., 256 levels for 8-bit)
            # Note: Exact bit-depths per attribute are implementation-specific [S1, unofficial]
            levels = 256
            idx = int(round(normalized * (levels - 1)))
            
            # Dequantize
            reconstructed = a + (idx / (levels - 1)) * (b - a)
            
            if ste_enabled:
                # Straight-Through Estimator: gradient passes through as identity
                # during backward pass, but forward pass uses rounded value [S1, unofficial].
                q_val = reconstructed
            else:
                q_val = reconstructed
                
            q_g[attr] = q_val
        quantized_gaussians.append(q_g)
        
    return quantized_gaussians
```

**Edge Cases and Pitfalls**
*   **Non-differentiability:** The rounding operator is non-differentiable [S1, unofficial]. This is handled by the Straight-Through Estimator (STE) during training [S1, unofficial].
*   **Range Selection:** Direct quantization requires an appropriate range [S1, unofficial]. Optimization-based pipelines derive this from iterative fitting, which reintroduces per-image post-optimization, defeating the purpose of a feed-forward model [S1, unofficial].
*   **Stage-wise Quantization:** Quantization is enabled only on the final-stage Gaussian set $G_S$ during finetuning to maintain the benefits of stage-wise reconstruction supervision in earlier stages [S1, unofficial].

## Subtopics

### Per-image Range
A quantization variant that directly uses the parameter range (min/max) of each predicted Gaussian set for the current image [S1, unofficial]. It adapts to the specific content of each image but requires computing statistics per image [S1, unofficial]. It achieves 29.37 dB PSNR, 0.973 MS-SSIM, 0.234 LPIPS, 3.51 bpp, and 298 ms inference time [S1, unofficial].

### Learned Global Range
A quantization variant that learns a fixed global quantization range ($\bar{\alpha}, \bar{\beta}$) applied to all images [S1, unofficial]. It avoids per-image computation but may not adapt well to content variations [S1, unofficial]. It achieves 29.17 dB PSNR, 0.975 MS-SSIM, 0.223 LPIPS, 6.04 bpp, and 298 ms inference time [S1, unofficial].

### Adaptive Range
A quantization variant that adjusts a global range with image-dependent offsets predicted from the ViT [CLS] token [S1, unofficial]. It combines the efficiency of global parameters with the adaptability of per-image ranges without iterative fitting [S1, unofficial]. It achieves 30.23 dB PSNR, 0.979 MS-SSIM, 0.214 LPIPS, 3.28 bpp, and 300 ms inference time [S1, unofficial].

### Image-Adaptive Quantization with ViT Offsets
A specific implementation of adaptive quantization where uniform quantization of Gaussian parameters uses a global base quantizer with image-adaptive offsets predicted from the ViT [CLS] token [S1, unofficial]. It avoids per-image post-optimization by predicting bounded offsets $[\Delta \alpha, \Delta \beta] = g(z_{cls})$ and computing effective range $\alpha = \bar{\alpha} + \Delta \alpha, \beta = \bar{\beta} + \Delta \beta$ [S1, unofficial]. It uses the straight-through estimator for gradients and adds a quantization-aware rendering loss during finetuning [S1, unofficial].

## Operating characteristics

**Time and Memory Complexity**
*   **Time:** The method is fully feed-forward [S1, unofficial]. Inference times are reported as ~298-300 ms for AIR variants on the tested hardware, significantly faster than optimization-based methods like GaussianImage which require hundreds of iterations of refinement [S1, unofficial].
*   **Memory:** Bit-per-pixel (bpp) is reduced compared to full-precision storage [S1, unofficial]. AIR with Adaptive Range achieves 3.28 bpp, compared to 6.04 bpp for Image-GS [S1, unofficial].

**Measured Performance**
Tests were conducted on DIV2K dataset with a patch size of 7 [S1, unofficial].
*   **AIR without Quantization:** 30.76 dB PSNR, 0.984 MS-SSIM, 0.193 LPIPS, 0.193 bpp, 292 ms [S1, unofficial].
*   **AIR with Per-image Range:** 29.37 dB PSNR, 0.973 MS-SSIM, 0.234 LPIPS, 3.51 bpp, 298 ms [S1, unofficial].
*   **AIR with Learned Global Range:** 29.17 dB PSNR, 0.975 MS-SSIM, 0.223 LPIPS, 6.04 bpp, 298 ms [S1, unofficial].
*   **AIR with Adaptive Range:** 30.23 dB PSNR, 0.979 MS-SSIM, 0.214 LPIPS, 3.28 bpp, 300 ms [S1, unofficial].
*   **Comparison:** GaussianImage achieves 26.42 dB PSNR with 3.51 bpp and 4446 Gaussians [S1, unofficial]. Image-GS achieves 30.17 dB PSNR with 6.04 bpp and 3091 Gaussians [S1, unofficial].

**Strengths and Limitations**
*   **Strengths:** Maintains fully feed-forward inference speed [S1, unofficial]. Avoids per-image iterative post-optimization [S1, unofficial]. Adaptive Range offers a good trade-off between quality and bitrate [S1, unofficial].
*   **Limitations:** Quantization is lossy [G]. The exact bit allocation details are in supplementary material and not fully specified in the main text [S1, unofficial]. Performance depends on the accuracy of the offset predictor in Adaptive Range [S1, unofficial].

**When to Use**
Use when a feed-forward, real-time capable Gaussian splatting reconstruction is required, and storage/bandwidth constraints necessitate compression without sacrificing the speed benefits of amortized prediction [S1, unofficial].

**When Not to Use**
Do not use if maximum possible reconstruction quality (PSNR/SSIM) is required and iterative optimization is acceptable, as unquantized AIR achieves higher metrics (30.76 dB) [S1, unofficial].

## Background

**Origin**
Gaussian Parameter Quantization was introduced in the AIR (Amortized Image Reconstruction) framework, a self-supervised feed-forward 2D Gaussian Splatting method [S1, unofficial]. The work builds upon prior quantization schemes in GaussianImage and Image-GS [S1, unofficial].

**History and Development**
The method was developed to address the high bitrate and inference latency of Gaussian Splatting representations [S1, unofficial]. Previous methods like GaussianImage relied on post-optimization for quantization, which is incompatible with feed-forward pipelines [S1, unofficial]. AIR introduced adaptive range quantization using ViT offsets to enable direct quantization of predicted Gaussians [S1, unofficial].

**Usage**
Used in feed-forward image reconstruction and novel view synthesis using 2D Gaussian Splatting, particularly in scenarios requiring efficient storage and fast inference [S1, unofficial].

## Sources

[S1] AIR: Amortized Image Reconstruction Framework for Self-Supervised Feed-Forward 2D Gaussian Splatting, https://doi.org/10.48550/arXiv.2605.20820, fetched 2026-10-29 (unofficial)
