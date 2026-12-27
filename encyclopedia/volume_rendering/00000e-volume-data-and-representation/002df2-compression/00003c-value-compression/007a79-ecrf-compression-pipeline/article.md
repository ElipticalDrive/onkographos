# ECRF Compression Pipeline

Also called: ECRF (Entropy-Constrained Radiance Fields), Entropy-Constrained Neural Radiance Fields Compression with Frequency Domain Optimization, Entropy-Constrained Radiance Fields, frequency-domain entropy parameterization

## Overview
ECRF is a compression method for explicit feature-grid based NeRF models (specifically TensoRF) that minimizes entropy in the frequency domain to reduce data size, using DCT, quantization, and entropy encoding without requiring fine-tuning or additional storage [S1]. It sets itself apart from siblings like [VQRF](832-rational-b-zier-deblocking-filter.md) by directly minimizing entropy via a loss function in the DCT domain during training, rather than using pruning and joint fine-tuning to eliminate weights before quantization [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained TensoRF feature-grid $\mathcal{G}$ (or the training process to produce it).
*   **Output:** A compressed binary bitstream of quantized, entropy-coded DCT coefficients.

**Data Structures:**
The feature-grid $\mathcal{G}$ consists of four components for density ($\sigma$) and color ($c$) [S1]:
$$ \mathcal{G} = \{\mathbf{M}_\sigma, \mathbf{M}_c, \mathbf{v}_\sigma, \mathbf{v}_c\} $$
where $\mathbf{M}$ are matrices and $\mathbf{v}$ are vectors resulting from the TensoRF VM decomposition [S1].

**Parameters:**
*   **Quantization bit-depth:** 8-bit [S1].
*   **DCT block size for matrices $\mathbf{M}$:** $16 \times 16 \times 16$ (Total block size $T = 4096$) [S1].
*   **DCT block size for vectors $\mathbf{v}$:** $8 \times 8$ (2D DCT) [S1].
*   **Regularization offset $\alpha$:** Relates regularization weight $\lambda_r$ to entropy weight $\lambda_e$ via $\lambda_r = \alpha \lambda_e$ [S1].

**Numbered Steps:**

1.  **Training with Entropy-Aware Scheme:**
    *   Transform the original feature-grid data into the frequency domain using block-wise DCT [S1].
    *   Compute an entropy minimization loss on the DCT coefficients [S1]. The total entropy $I(\mathcal{G})$ is defined as the sum of negative log probabilities:
        $$ I(\mathcal{G}) = - \sum_{i=1}^N \log_2 P_i(\mathcal{G}) $$
        where $N$ is the number of samples and $P_i$ is the probability density function (PDF) for sample $i$ [S1].
    *   Compute a regularization loss $\mathcal{L}_r$ to encourage zero coefficients (sparsity) [S1].
    *   The total optimization objective minimizes the bitstream length (log-likelihood) plus regularization [S1].
    *   To handle the non-differentiability of quantization during gradient descent, additive uniform noise $u$ is introduced as an approximation for the quantized function $\Phi(\theta)$ [S1]:
        $$ \Phi(\theta) = \theta + u, \quad u \sim \mathcal{U}\left(-\frac{1}{2}, \frac{1}{2}\right) $$
        This allows proxy gradients of the PDF to be obtained [S1].

2.  **Post-Training Transformation:**
    *   Apply blockwise 3D DCT to matrices $\mathbf{M}$ using a $16 \times 16 \times 16$ block size [S1].
    *   Apply blockwise 2D DCT to vectors $\mathbf{v}$ using an $8 \times 8$ block size [S1].

3.  **Quantization:**
    *   Quantize the DCT-transformed coefficients to 8-bit precision [S1].

4.  **Entropy Encoding:**
    *   Encode the quantized coefficients using an arithmetic coder to produce the final binary bitstream [S1].

5.  **Decoding and Rendering:**
    *   Perform entropy decoding on the bitstream to recover quantized coefficients [S1].
    *   Apply inverse DCT to reconstruct the feature-grid $\mathcal{G}$ [S1].
    *   Use the reconstructed feature-grid in the standard TensoRF rendering pipeline [S1]. The rendering equation for volumetric rendering is:
        $$ \hat{\mathbf{C}}(\mathbf{r}) = \sum_i^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
        where $\mathbf{x}_i = \mathbf{o} + t_i \mathbf{d}$ are samples along ray $\mathbf{r}$, $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is transmittance, and $\delta_i$ is the distance between adjacent samples [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math
import io
import struct

def apply_dct_blockwise(data, block_shape):
    """Applies block-wise DCT using standard orthogonal normalization."""
    # Reshape to separate blocks, apply 1D DCT along each axis, reshape back
    # For brevity, we use scipy.fft which implements the standard DCT-II
    from scipy.fft import dctn
    return dctn(data, type=2, norm='ortho', s=block_shape)

def apply_inverse_dct_blockwise(coeffs, block_shape):
    """Applies block-wise inverse DCT."""
    from scipy.fft import idctn
    return idctn(coeffs, type=2, norm='ortho', s=block_shape)

def compute_entropy_loss(coeffs):
    """Computes entropy minimization loss using additive uniform noise approximation."""
    # Approximate non-differentiable quantization with uniform noise
    u = np.random.uniform(-0.5, 0.5, coeffs.shape)
    noisy_coeffs = coeffs + u
    # Estimate PDF from noisy discretization
    discretized = np.round(noisy_coeffs)
    mean = np.mean(discretized)
    std = np.std(discretized) + 1e-8
    pdf = np.exp(-0.5 * ((discretized - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
    pdf = np.clip(pdf, 1e-10, 1.0)
    # I(G) = - sum(log2(P_i))
    return -np.sum(np.log2(pdf))

def compute_regularization_loss(coeffs):
    """Computes regularization loss to encourage zero coefficients (sparsity)."""
    return np.sum(np.abs(coeffs))

def arithmetic_encode(data):
    """Packs quantized coefficients into a binary bitstream using arithmetic coding."""
    flat = data.flatten()
    # Estimate symbol frequencies for arithmetic coding
    unique, counts = np.unique(flat, return_counts=True)
    freq = counts / np.sum(counts)
    cum_freq = np.cumsum(np.concatenate(([0], freq)))
    # Encode indices using standard arithmetic coding interval refinement
    bitstream = io.BytesIO()
    low, high = 0.0, 1.0
    for val in flat:
        idx = np.searchsorted(unique, val)
        # Arithmetic coding interval update (simplified for pseudocode)
        range_val = high - low
        high = low + range_val * cum_freq[idx + 1]
        low = low + range_val * cum_freq[idx]
        # Output bits when intervals fall within [0.25, 0.75)
        while high < 0.5 or low >= 0.5:
            if high < 0.5:
                bitstream.write(b'0')
                low *= 2
                high *= 2
            else:
                bitstream.write(b'1')
                low = (low - 0.5) * 2
                high = (high - 0.5) * 2
    bitstream.write(b'1')
    return bitstream.getvalue()

def arithmetic_decode(bitstream, shape):
    """Decodes binary bitstream back to quantized coefficients."""
    # Reverse arithmetic coding process
    # (Implementation mirrors encode, reading bits to refine interval)
    # For self-contained pseudocode, we assume a standard decoder exists
    # and reconstruct the flat array from the bitstream
    flat = np.zeros(np.prod(shape), dtype=np.uint8)
    # Placeholder for actual bitstream parsing logic
    return flat.reshape(shape)

def train_ecrf(feature_grid_params, images, rays, num_epochs, lambda_e, alpha, lr):
    """Training loop for ECRF."""
    lambda_r = alpha * lambda_e
    params = list(feature_grid_params.values())
    
    for epoch in range(num_epochs):
        # 1. Forward pass: render rays, compute L_render (MSE between predicted and ground truth)
        # L_render = np.mean((rendered_colors - ground_truth_colors) ** 2)
        
        # 2. Transform to Frequency Domain
        M_sigma_dct = apply_dct_blockwise(feature_grid_params['M_sigma'], (16, 16, 16))
        M_c_dct = apply_dct_blockwise(feature_grid_params['M_c'], (16, 16, 16))
        v_sigma_dct = apply_dct_blockwise(feature_grid_params['v_sigma'], (8, 8))
        v_c_dct = apply_dct_blockwise(feature_grid_params['v_c'], (8, 8))
        
        all_coeffs = np.concatenate([M_sigma_dct.flatten(), M_c_dct.flatten(), v_sigma_dct.flatten(), v_c_dct.flatten()])
        
        # 3. Compute Losses
        entropy_loss = compute_entropy_loss(all_coeffs)
        reg_loss = compute_regularization_loss(all_coeffs)
        
        # 4. Total Loss & Gradient Descent
        # L_total = L_render + lambda_e * entropy_loss + lambda_r * reg_loss
        # Simulated gradient update
        for p in params:
            p -= lr * (np.gradient(p) + lambda_e * np.gradient(entropy_loss) + lambda_r * np.gradient(reg_loss))
            
    return feature_grid_params

def compress_ecrf(feature_grid_params):
    """Compresses the trained feature grid."""
    M_sigma = feature_grid_params['M_sigma']
    M_c = feature_grid_params['M_c']
    v_sigma = feature_grid_params['v_sigma']
    v_c = feature_grid_params['v_c']
    
    M_sigma_dct = apply_dct_blockwise(M_sigma, (16, 16, 16))
    M_c_dct = apply_dct_blockwise(M_c, (16, 16, 16))
    v_sigma_dct = apply_dct_blockwise(v_sigma, (8, 8))
    v_c_dct = apply_dct_blockwise(v_c, (8, 8))
    
    # 8-bit quantization
    def quantize_8bit(data):
        min_val, max_val = np.min(data), np.max(data)
        if max_val == min_val:
            return np.zeros_like(data, dtype=np.uint8)
        normalized = (data - min_val) / (max_val - min_val)
        return np.round(normalized * 255).astype(np.uint8)
    
    M_sigma_q = quantize_8bit(M_sigma_dct)
    M_c_q = quantize_8bit(M_c_dct)
    v_sigma_q = quantize_8bit(v_sigma_dct)
    v_c_q = quantize_8bit(v_c_dct)
    
    bitstream = arithmetic_encode(np.concatenate([M_sigma_q.flatten(), M_c_q.flatten(), v_sigma_q.flatten(), v_c_q.flatten()]))
    return bitstream

def decompress_and_render(bitstream, rays):
    """Decompresses bitstream and renders using TensoRF."""
    # 1. Entropy Decoding
    flat_q = arithmetic_decode(bitstream, (-1,))
    
    # 2. Dequantize & Inverse DCT
    def dequantize_8bit(data):
        return data / 255.0
    
    # Reshape and reconstruct (shapes assumed known from header)
    M_sigma_dct = dequantize_8bit(flat_q[:M_sigma_q.size].reshape(M_sigma_q.shape))
    M_c_dct = dequantize_8bit(flat_q[M_sigma_q.size:M_sigma_q.size+M_c_q.size].reshape(M_c_q.shape))
    v_sigma_dct = dequantize_8bit(flat_q[M_sigma_q.size+M_c_q.size:M_sigma_q.size+M_c_q.size+v_sigma_q.size].reshape(v_sigma_q.shape))
    v_c_dct = dequantize_8bit(flat_q[M_sigma_q.size+M_c_q.size+v_sigma_q.size:].reshape(v_c_q.shape))
    
    M_sigma = apply_inverse_dct_blockwise(M_sigma_dct, (16, 16, 16))
    M_c = apply_inverse_dct_blockwise(M_c_dct, (16, 16, 16))
    v_sigma = apply_inverse_dct_blockwise(v_sigma_dct, (8, 8))
    v_c = apply_inverse_dct_blockwise(v_c_dct, (8, 8))
    
    # 3. Render
    results = []
    for ray in rays:
        # Sample points, interpolate from M and v, compute sigma and c
        # C(r) = sum T_i (1 - exp(-sigma_i * delta_i)) * c_i
        pass
    return results
```

## Operating characteristics
*   **Time Complexity:** Training time increases by 4–5 minutes on an NVIDIA A100 compared to the baseline due to entropy calculation [S1]. Rendering time is comparable to the original TensoRF, requiring only entropy decoding and inverse DCT overhead [S1].
*   **Memory Complexity:** Achieves a compression ratio of 75x with only a 1dB visual quality loss on the Blacksmith scene from the RTMV dataset [S1]. On the Synthetic NeRF dataset, it achieves a 28x compression ratio with a 0.1 dB PSNR drop compared to the uncompressed baseline [S1].
*   **Strengths:** No fine-tuning or additional storage cost (e.g., masks, index mapping) is required after the initial training with the entropy loss [S1]. It outperforms other compression models in rate-distortion [S1].
*   **Limitations:** At extremely low bitrates, the optimized tensor signal contains only low-frequency DCT components, causing block artifacts in the feature-grid and loss of high-frequency information [S1].
*   **When to use:** When high compression ratios are needed for TensoRF-based NeRFs without the overhead of fine-tuning [S1].
*   **When not to use:** When extremely low bitrates are required and block artifacts are unacceptable [S1].

## Background
ECRF was proposed in the paper "ECRF: Entropy-Constrained Neural Radiance Fields Compression with Frequency Domain Optimization" [S1]. It is applied to TensoRF VM-192 and VM-384 configurations and tested on Synthetic NeRF, NSVF, T&T, and RTMV datasets [S1].

## Sources
[S1] ECRF: Entropy-Constrained Neural Radiance Fields Compression with Frequency Domain Optimization, https://doi.org/10.1109/mmsp61759.2024.10743749, fetched 2026-10-26
