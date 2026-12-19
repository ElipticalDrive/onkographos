# Rate-aware Compression for NeRF-based Volumetric Video

Also called: Rate-distortion optimized predictive coding for NeRF volumetric video

## Overview
This method is a compression framework for NeRF-based volumetric video that minimizes bitrate while maintaining rendering quality by using an implicit entropy model to predict voxel probability distributions based on spatial and temporal context [S1]. It differs from sibling methods like [Significance Maps and Bit-wise Encoding](5740-significance-maps-and-bit-wise-encoding.md) by employing a learned neural context model (MLP) to estimate continuous probability distributions for arithmetic coding, rather than static significance maps or block-based transforms [S1]. It extends the principles of [Entropy Coding and Context Modeling](23778-entropy-coding-and-context-modeling.md) by dynamically adapting the symbol probabilities based on previously decoded data [S1].

## How it works
The method compresses four components of the NeRF representation: the occupancy grid, the rendering MLP, the implicit entropy model, and the explicit representation (voxel grid) [S1]. The core innovation is the implicit entropy model, which predicts the distribution of undecoded voxels using already decoded voxels as context [S1].

### Inputs and Outputs
*   **Input:** A sequence of NeRF representations (explicit voxel grids, rendering MLPs, occupancy grids) for a volumetric video sequence [S1].
*   **Output:** A compressed bitstream containing the encoded occupancy grid, rendering MLP, implicit entropy model, and explicit representation [S1].

### Data Structures
1.  **Occupancy Grid:** A 3D grid where each element is binary (0 or 1) indicating voxel presence [S1].
2.  **Explicit Representation:** A 3D grid of voxel values (e.g., color, density) [S1].
3.  **Rendering MLP:** A Multi-Layer Perceptron mapping spatial coordinates to color/density [S1].
4.  **Implicit Entropy Model:** A "super-tiny" MLP network $f_\psi$ that takes context vectors and outputs distribution parameters [S1].

### Numbered Steps

#### 1. Context Definition
For a current voxel $V_{i,j,t}$ at spatial coordinates $(i,j)$ and time $t$:
*   **Spatial Context:** Defined as spatially adjacent and causally decoded voxels [S1].
*   **Temporal Context:** Defined as the voxel from the previous frame at the same spatial coordinates (or its neighbors) [S1].
    *   *Note:* The source uses the symbol $\hat{V}_{i,j,t}$ for both spatial and temporal context in the formula description, implying concatenation of these two context sets [S1].

#### 2. Probability Distribution Prediction
Concatenate the temporal and spatial context information [S1]. Pass the concatenated context through the implicit entropy model $f_\psi$ to predict the mean $\mu$ and standard deviation $\sigma$ of the current voxel's probability distribution:
$$
\mu, \sigma = f_\psi(\hat{V}_{i,j,t} \oplus \hat{V}_{i,j,t}) \quad (4)
$$
where $\oplus$ denotes concatenation [S1].

#### 3. Probability Density Calculation
The probability distribution $p$ for a voxel is modeled as the convolution of a Laplace distribution $\mathcal{N}(\mu, \sigma)$ and a uniform distribution $\mathcal{U}(-\frac{1}{2}, \frac{1}{2})$ [S1]. The probability of the simulated quantized voxel $\hat{V}_{i,j,t}$ is:
$$
p_{\hat{V}_{i,j,t}}(\hat{V}|\hat{V}_{i,j,t}, \hat{V}_{i,j,t}) = \prod_i (\mathcal{N}(\mu, \sigma) * \mathcal{U}(-\frac{1}{2}, \frac{1}{2}))(\hat{V}_{i,j,t}) \quad (5)
$$
where $\mathcal{N}(\mu, \sigma)$ denotes the Laplace distribution (as defined in the source, despite non-standard notation) [S1].

#### 4. Bitrate Loss Estimation
Calculate the cumulative distribution function $P_{cdf}(\cdot)$ using the predicted parameters $\mu$ and $\sigma$ [S1]. Estimate the bitrate loss $\mathcal{L}_{rate}$ for the current frame by summing the negative log-probability of the simulated quantized voxels $\hat{V}_{i,j,t}$ over all $N$ voxels in the grid:
$$
\mathcal{L}_{rate} = \frac{1}{N} \sum_{V_{i,j,t} \in \hat{G}_t} -\log_2 \left[ P_{cdf}(\hat{V}_{i,j,t} + \frac{1}{2}) - P_{cdf}(\hat{V}_{i,j,t} - \frac{1}{2}) \right] \quad (6)
$$
where $N$ is the total number of voxels, and $\hat{V}_{i,j,t}$ is the simulated quantized value of $V_{i,j,t}$ [S1].

#### 5. Total Loss Optimization
The model is trained by optimizing the total loss $\mathcal{L}_{total}$, which balances rendering distortion and bitrate:
$$
\mathcal{L}_{total} = \sum_{\mathbf{r} \in \mathbf{R}} \|C(\mathbf{r}) - \hat{C}(\mathbf{r})\|^2 + \lambda(\mathcal{L}_{rate} + \alpha \mathcal{L}_{reg}) \quad (7)
$$
where:
*   $C(\mathbf{r})$ is the ground truth color for ray $\mathbf{r}$ [S1].
*   $\hat{C}(\mathbf{r})$ is the rendered color [S1].
*   $\lambda$ is the trade-off parameter for distortion and rate [S1].
*   $\alpha$ is the weight for regularization loss relative to rate loss ($\lambda_{reg} = \alpha * \lambda_{rate}$) [S1].
*   $\mathcal{L}_{reg}$ serves as a rate constraint; larger weights reduce the magnitude of the residual grid, lowering bitrate [S1].

#### 6. Encoding Pipeline
1.  **Occupancy Grid:** Flatten the grid into a vector [S1]. Group elements in sets of 8 to pack into `uint8` data [S1]. Apply LZMA dictionary encoding [S1].
2.  **Rendering MLP and Implicit Entropy Model:** Quantize the weights and biases of these MLPs [S1]. Apply entropy encoding using a range coder [S1].
3.  **Explicit Representation:** Encode voxels using a range coder, following a spatial-temporal causal order [S1]. The distribution parameters for encoding are estimated by the implicit entropy model (which must be decoded first) [S1].

#### 7. Decoding Pipeline
1.  Decode the occupancy grid, rendering MLP, and implicit entropy model from the bitstream [S1].
2.  Decode voxels in the explicit representation in causal order [S1].
3.  For each voxel, use the already decoded voxels as context to predict the distribution parameters ($\mu, \sigma$) via the implicit entropy model [S1].
4.  Decode the voxel value from the bitstream using the predicted distribution parameters and a range coder [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import io
import math
import lzma
import numpy as np

def laplace_cdf(x, mu, sigma):
    """Cumulative distribution function for Laplace distribution."""
    return 0.5 * (1 - np.sign(x - mu) * np.exp(-np.abs(x - mu) / sigma))

def conv_bin_prob(v, mu, sigma):
    """
    Probability mass for quantization bin [v-0.5, v+0.5] of the 
    convolution of Laplace(mu, sigma) and Uniform(-0.5, 0.5).
    Matches Eq. (6) in the source.
    """
    u_vals = np.linspace(-0.5, 0.5, 50)
    probs = []
    for u in u_vals:
        p_inner = laplace_cdf(v + 0.5 - u, mu, sigma) - laplace_cdf(v - 0.5 - u, mu, sigma)
        probs.append(p_inner)
    return np.mean(probs)

class RangeCoder:
    """Minimal self-contained range coder implementation."""
    def __init__(self):
        self.low = 0
        self.high = 0xFFFFFFFF
        self.buffer = io.BytesIO()

    def encode(self, symbol, total):
        range_val = self.high - self.low + 1
        self.low = self.low + (range_val * symbol) // total
        self.high = self.low + (range_val * (symbol + 1)) // total - 1
        while True:
            if (self.high < 0x80000000) and (self.low >= 0x80000000):
                break
            if (self.high <= 0x7FFFFFFF) and (self.low <= 0x7FFFFFFF):
                self.buffer.write((self.low >> 24).to_bytes(1, 'big'))
                self.low = (self.low << 8) & 0xFFFFFFFF
                self.high = (self.high << 8) & 0xFFFFFFFF | 0xFF
            else:
                break
        # Fixed: Removed erroneous line `self.high = self.low` that collapsed the range

    def finalize(self):
        self.buffer.write((self.low >> 24).to_bytes(1, 'big'))
        return self.buffer.getvalue()

def compress_occupancy_grid(grid):
    """Flatten, pack bits into uint8, compress with LZMA."""
    flat = grid.flatten()
    packed = np.packbits(flat)
    compressed = lzma.compress(packed)
    return compressed

def compress_mlp_weights(weights):
    """Quantize weights and range encode them."""
    quantized = np.round(weights * 1000).astype(np.int32)
    flat = quantized.flatten()
    total = np.max(flat) - np.min(flat) + 1
    coder = RangeCoder()
    for val in flat:
        coder.encode(int(val - np.min(flat)), total)
    return coder.finalize()

def train_step(model, voxel_grid, context_spatial, context_temporal, lambda_param, alpha_param):
    """Compute total loss for training."""
    # 1. Predict parameters from concatenated context
    mu, sigma = model.predict_context(np.concatenate([context_spatial, context_temporal]))
    
    # 2. Compute Rate Loss
    N = voxel_grid.size
    rate_loss = 0.0
    for v in voxel_grid.flatten():
        v_sim = np.round(v)
        prob = conv_bin_prob(v_sim, mu, sigma)
        if prob <= 0:
            prob = 1e-10
        rate_loss += -np.log2(prob)
    rate_loss /= N
    
    # 3. Compute Distortion Loss (Placeholder for NeRF rendering)
    # Not given in the sources: compute rendering loss C(r) - C_hat(r) L2 loss
    distortion_loss = 0.0
    
    # 4. Compute Regularization Loss
    # Not given in the sources: compute regularization loss L_reg
    reg_loss = 0.0
    
    total_loss = distortion_loss + lambda_param * (rate_loss + alpha_param * reg_loss)
    return total_loss
```

### Parameters
*   $\lambda$: Trade-off parameter for distortion and rate. Typical values: $7 \times 10^{-4}, 1 \times 10^{-3}, 2 \times 10^{-3}, 5 \times 10^{-3}$ [S1].
*   $\alpha$: Fixed linear relationship weight for regularization loss relative to rate loss ($\lambda_{reg} = \alpha * \lambda_{rate}$). Value: 10 [S1].
*   $N$: Total number of voxels in the grids [S1].
*   $\hat{V}_{i,j,t}$: Simulated quantized voxel value used for rate estimation [S1].
*   Group size: Number of frames between I-frames. Value: 20 [S1].

### Edge Cases and Pitfalls
*   **Zero Probability:** If the predicted probability for a quantized bin is zero, the log-probability becomes infinite. A small epsilon guard (e.g., $10^{-10}$) should be applied to probabilities before taking the logarithm [G].
*   **Context Availability:** At the start of a frame or sequence, temporal context may be unavailable. The method relies on causal decoding, so spatial context must be handled carefully for the first row/column [G].
*   **Laplace Notation:** The source uses $\mathcal{N}(\mu, \sigma)$ to denote the Laplace distribution, which is non-standard (usually $\mathcal{N}$ is Normal). Implementers must use the Laplace PDF/CDF, not the Gaussian one [S1].

## Operating characteristics
*   **Time Complexity:** The encoding/decoding of the explicit representation is linear with respect to the number of voxels $N$, as each voxel requires a forward pass through the small MLP $f_\psi$ and a range coding operation [S1].
*   **Memory Complexity:** The method requires storing the occupancy grid, the explicit voxel grid, and the parameters for the rendering MLP and implicit entropy model. The implicit entropy model is described as "super-tiny," implying low memory overhead for the context model [S1].
*   **Measured Performance:**
    *   On the HumanRF dataset, the method achieves a BD-rate reduction of -84.52% (training) and -85.49% (testing) compared to TeTriRF [S1].
    *   On the ReRF dataset, the method achieves a BD-rate reduction of -60.58% (training) and -76.60% (testing) compared to TeTriRF [S1].
    *   Performance (Ours High, HumanRF): PSNR 37.40, SSIM 0.973, LPIPS 0.079, Size 80.63 KB (training) [S1].
    *   Performance (Ours High, ReRF): PSNR 39.28, SSIM 0.984, LPIPS 0.031, Size 116.64 KB (training) [S1].
    *   Ablation on HumanRF actor02 at PSNR=34dB shows bitrates of 1193.29 KB (Baseline), 137.45 KB (w/o Dynamic), 80.31 KB (w/o Adaptive), and 66.61 KB (Full method) [S1].
*   **Strengths:** Significantly lower bitrates than ReRF for similar quality, and lower bitrates than TeTriRF for comparable or higher quality [S1].
*   **Limitations:** Requires training the implicit entropy model and NeRF jointly, which may be computationally expensive during the training phase [S1].

## Background
The method was introduced in the paper "Rate-aware Compression for NeRF-based Volumetric Video" [S1]. It was validated on the HumanRF [17] and ReRF [48] datasets and applied to TensoRF [6] explicit representation [S1]. The work builds upon previous NeRF compression techniques like TeTriRF [52] and ReRF [48], aiming to improve rate-distortion performance through learned context modeling [S1].

## Sources
[S1] Rate-aware Compression for NeRF-based Volumetric Video, https://doi.org/10.1145/3664647.3680970, fetched 2026-10-27
