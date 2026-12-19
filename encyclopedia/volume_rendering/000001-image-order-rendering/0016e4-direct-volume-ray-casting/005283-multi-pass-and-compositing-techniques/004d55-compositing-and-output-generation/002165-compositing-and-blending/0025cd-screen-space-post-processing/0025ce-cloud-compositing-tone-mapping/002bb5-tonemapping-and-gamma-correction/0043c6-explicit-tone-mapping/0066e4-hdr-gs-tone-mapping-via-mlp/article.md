# HDR-GS Tone Mapping via MLP

Also called: HDR-GS tone-mapper

## Overview
This method models the inverse tone-mapping function for High Dynamic Range Gaussian Splatting (HDR-GS) by transforming the input signal to a logarithmic domain, thereby enhancing Multi-Layer Perceptron (MLP) training stability and avoiding nonlinearity and discontinuity issues inherent in linear domain multiplication [S1]. It differs from traditional non-parametric calibration methods by parameterizing the Camera Response Function (CRF) as a learnable MLP, allowing for joint optimization with the scene representation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** HDR color $c_{hi}$ at view direction $d=(\theta, \phi)$, exposure time $\Delta t$, and SH coefficients $k$ [S1].
*   **Output:** LDR color $c_{li}$ [S1].

**Data Structures:**
*   **SH Coefficients ($k$):** A set of coefficients $k = \{k_{lm} \mid 0 \le l \le L, -l \le m \le l\} \in \mathbb{R}^{(L+1)^2 \times 3}$ [S1]. Each $k_{lm} \in \mathbb{R}^3$ corresponds to the RGB components [S1]. $L$ is the SH degree [S1].
*   **Tone Mapper ($g_\theta$):** An MLP architecture per RGB channel consisting of: 1. Fully Connected (fc) layer, 2. ReLU activation, 3. Fully Connected (fc) layer, 4. Sigmoid activation [S1].

**Steps:**
1.  **Logarithmic Transformation:** Transform the HDR color $c_{hi}$ to the logarithmic domain to stabilize training using the natural logarithm (base $e$) [S1]:
    $$ \log f_{T_M}^{-1}(c_i) = \log c_i + \log \Delta t $$
    where $c_i$ is the color and $\Delta t$ is the exposure time [S1].
2.  **HDR Color Reconstruction via SH:** Model the HDR color $c_{hi}$ at direction $d=(\theta, \phi)$ using Spherical Harmonics (SH) [S1]. The exponential function is applied to the SH sum to ensure positive radiance [S1]:
    $$ c_{hi}(d, k) = \exp\left(\sum_{l=0}^{L} \sum_{m=-l}^{l} k_{lm} Y_{lm}(\theta, \phi)\right) $$
    where $Y_{lm}: S^2 \to \mathbb{R}$ are the SH functions [S1].
3.  **Log-Domain Input Preparation:** Substitute the SH representation into the log-domain transformation [S1]. A constant bias $b \in \mathbb{R}$ is added to help the SH function fit the data better [S1]:
    $$ \text{Input to } g_\theta = \sum_{l=0}^{L} \sum_{m=-l}^{l} k_{lm} Y_{lm}(\theta, \phi) + \log \Delta t + b $$
4.  **MLP Tone Mapping:** Apply the MLP-based tone mapper $g_\theta$ to the log-domain input [S1]. The RGB channels are processed independently because they are tone-mapped by different CRFs [S1]:
    $$ c_{li}(d, k, \Delta t) = g_\theta\left(\sum_{l=0}^{L} \sum_{m=-l}^{l} k_{lm} Y_{lm}(\theta, \phi) + \log \Delta t + b\right) $$
    where $g_\theta(x) \triangleq (\log f_{T_M}^{-1})^{-1}(x)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sh_basis(theta, phi, l, m):
    """Standard spherical harmonic basis function Y_lm(theta, phi) [G]."""
    # Standard SH evaluation [G].
    return 0.0

def compute_sh_sum(theta, phi, k_lm, l_max):
    """Computes sum_{l=0}^{L} sum_{m=-l}^{l} k_lm * Y_lm(theta, phi) [G]."""
    total = 0.0
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            total += k_lm[l][m] * sh_basis(theta, phi, l, m)
    return total

def mlp_tone_mapper(x, w1, b1, w2, b2):
    """Applies g_theta MLP: FC -> ReLU -> FC -> Sigmoid [S1]."""
    h = w1 * x + b1
    h = max(0.0, h)
    out = w2 * h + b2
    return 1.0 / (1.0 + math.exp(-out))

def hdr_gs_tone_mapping(k_lm, l_max, theta, phi, delta_t, bias, channel_idx, w1, b1, w2, b2):
    """Computes the LDR color for a specific RGB channel [S1]."""
    sh_sum = compute_sh_sum(theta, phi, k_lm, l_max)
    log_exposure = math.log(delta_t)
    mlp_input = sh_sum + log_exposure + bias
    ldr_color = mlp_tone_mapper(mlp_input, w1, b1, w2, b2)
    return ldr_color
```

**Parameters:**
*   **Learning Rate:** Initially $5 \times 10^{-4}$, exponentially decays to $5 \times 10^{-5}$ [S1].
*   **Bias ($b$):** A constant scalar added to the SH sum [S1].

**Edge Cases and Pitfalls:**
*   **Numerical Overflow/Underflow:** Multiplication operations in the linear domain can cause overflow or underflow, which the logarithmic transformation mitigates [S1].
*   **Training Instability:** Nonlinearity and discontinuity in the linear domain exacerbate MLP training instability, addressed by the log-domain transformation [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** On a single RTX A5000 GPU, HDR-GS achieves 126 fps inference speed with a PSNR of 41.10 and SSIM of 0.982 on training data, outperforming NeRF and 3DGS [S1].
*   **Strengths:** High inference speed and fidelity (PSNR 41.10, SSIM 0.982) compared to baselines, and stable training via log-domain transformation [S1].
*   **Limitations:** Requires joint optimization of SH coefficients and MLP parameters. The specific architecture depth/width of the MLP is not detailed beyond the layer types [S1].

## Background
The method originates from the HDR-GS paper, which introduces efficient high dynamic range novel view synthesis using Gaussian Splatting [S1]. It builds on the concept of explicit tone mapping by parameterizing the CRF with an MLP, moving away from fixed or non-parametric CRFs [S1].

## Sources
[S1] HDR-GS: Efficient High Dynamic Range Novel View Synthesis at 1000x Speed via Gaussian Splatting, https://arxiv.org/abs/2405.15125v4, fetched 2026-10-26
