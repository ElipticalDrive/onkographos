# Trust Prediction Network

Also called: Accumulated-path trust predictor, History Trust Predictors

## Overview
The Trust Prediction Network is a lightweight convolutional neural network that predicts temporal trust values for accumulated and denoised path histories in stochastic Gaussian splatting denoising [S1, unofficial]. It solves the problem of spurious disocclusion resets and temporal jitter by dynamically weighting the blend between current observations and previous frame states based on motion, depth, and photometric consistency [S1, unofficial]. It differs from sibling methods like Geometry Confidence Measurement by focusing specifically on the reliability of reprojection-based temporal accumulation rather than geometric surface validity [S1, unofficial](15151-geometry-confidence-measurement.md).

## How it works
The method predicts two trust scalars per pixel: $t_s$ for the accumulated path and $t_h$ for the denoised path [S1, unofficial]. These values determine how much the previous frame's state influences the current frame's output [S1, unofficial].

### Inputs and Outputs
**Inputs:** An 8-channel per-pixel feature map assembled during reprojection [S1, unofficial]. The features are derived from warping the previous frame's state to the current view [S1, unofficial].
**Outputs:** Two scalar trust maps, $t_s$ (accumulated path trust) and $t_h$ (denoised path trust), both in the range $[0, 1]$ [S1, unofficial].

### Data Structures
The input is a tensor of shape $(H, W, 8)$, where $H$ and $W$ are the image dimensions [S1, unofficial]. The channels are defined as follows [S1, unofficial]:

| Channel | Description | Formula/Source |
| :--- | :--- | :--- |
| 0 | Luminance difference | $Y_{\text{cur}} - Y_{\text{stoch}}$ |
| 1 | Reprojected previous trust | $t_s^{\text{prev}}$ |
| 2 | Squared compressed motion | $m_{\text{comp}}^2$ |
| 3 | Accumulated history length | $L_s^{\text{norm}}$ |
| 4 | Compressed motion magnitude | $m_{\text{comp}}$ |
| 5 | Relative depth difference | $\Delta d_{\text{rel}}$ |
| 6 | Motion-gated depth difference | $\Delta d_{\text{rel}} \cdot m_{\text{comp}}$ |
| 7 | Forward-facing neural-view scalar | $V_2$ |

*   $Y_{\text{cur}}$: Luminance of the current stochastic sample [S1, unofficial].
*   $Y_{\text{stoch}}$: Luminance of the reprojected accumulated mean [S1, unofficial].
*   $m$: Screen-space motion magnitude [S1, unofficial].
*   $m_{\text{comp}} = \frac{m}{m + 20}$: Soft-compressed motion magnitude [S1, unofficial].
*   $L_s^{\text{norm}}$: Accumulated-path history length, normalized [S1, unofficial].
*   $\Delta d_{\text{rel}}$: Relative depth difference between current and reprojected depth [S1, unofficial].
*   $V_2$: Forward-facing neural-view scalar baked into surfels [S1, unofficial].

### Reprojection and Feature Assembly
Before feature extraction, the previous frame's state is warped to the current view [S1, unofficial]:
1.  **Unproject:** Each current pixel is unprojected to world space using its depth [S1, unofficial].
2.  **Reproject:** The world position is projected into the previous image plane [S1, unofficial].
3.  **Resample:** Values are retrieved using a 16-tap Catmull-Rom filter [S1, unofficial].
4.  **Hole Filling:** If the current depth is invalid (hole), the depth is borrowed from the average valid depth in a $3 \times 3$ neighborhood [S1, unofficial]. If the neighborhood is empty, the far plane depth is used [S1, unofficial].

### Network Architecture
The network consists of two branches: one for $t_s$ and one for $t_h$ [S1, unofficial]. All layers use SiLU activations and a hidden width of 8 [S1, unofficial].

#### Accumulated-Path Trust ($t_s$)
The predictor for $t_s$ is a deep separable convolutional stack with a $5 \times 5$ receptive field [S1, unofficial]. The layer sequence is:
1.  Pointwise $1 \times 1$ encoder (input channels $\to$ 8) [S1, unofficial].
2.  Depthwise $3 \times 3$ convolution (padding 1) + Pointwise $1 \times 1$ convolution (8 $\to$ 8) [S1, unofficial].
3.  Pointwise $1 \times 1$ convolution (8 $\to$ 8) [S1, unofficial].
4.  Depthwise $3 \times 3$ convolution (padding 1) + Pointwise $1 \times 1$ convolution (8 $\to$ 8) [S1, unofficial].
5.  Pointwise head: $1 \times 1$ convolution (8 $\to$ 1) [S1, unofficial].
6.  Sigmoid activation on the output [S1, unofficial].

**Initialization:** The head bias is initialized to 0, resulting in $t_s = 0.5$ at the start [S1, unofficial].

#### Denoised-Path Trust ($t_h$)
The predictor for $t_h$ is a tiny head [S1, unofficial]:
1.  Depthwise $3 \times 3$ convolution (padding 1) with SiLU activation [S1, unofficial].
2.  Pointwise $1 \times 1$ convolution projecting to a scalar [S1, unofficial].
3.  Sigmoid activation on the output [S1, unofficial].

**Initialization:** The output bias is initialized to -4, resulting in $t_h \approx 0.02$ at cold start, ensuring the denoised path initially trusts the current frame almost entirely [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def silu(x):
    return x * sigmoid(x)

def depthwise_conv2d(input_tensor, kernel):
    """Applies a depthwise 3x3 convolution with padding 1."""
    H, W, C = input_tensor.shape
    padded = np.pad(input_tensor, ((1, 1), (1, 1), (0, 0)), mode='constant')
    out = np.zeros((H, W, C))
    for c in range(C):
        for i in range(H):
            for j in range(W):
                out[i, j, c] = np.sum(padded[i:i+3, j:j+3, c] * kernel[:, :, c])
    return out

def pointwise_conv2d(input_tensor, kernel, bias=None):
    """Applies a 1x1 convolution (fully connected per pixel)."""
    H, W, C_in = input_tensor.shape
    C_out = kernel.shape[1]
    out = np.zeros((H, W, C_out))
    for i in range(H):
        for j in range(W):
            vec = input_tensor[i, j, :]
            out[i, j, :] = vec @ kernel
            if bias is not None:
                out[i, j, :] += bias
    return out

def predict_trust(features):
    """
    Predicts t_s and t_h from 8-channel features.
    features: (H, W, 8)
    """
    # Initialize weight tensors with zeros (actual values loaded from training)
    # Hidden width is 8 for all layers
    w_enc = np.zeros((8, 8))
    b_enc = np.zeros(8)
    w_dw1 = np.zeros((3, 3, 8))
    w_pw1 = np.zeros((8, 8))
    b_pw1 = np.zeros(8)
    w_pw2 = np.zeros((8, 8))
    b_pw2 = np.zeros(8)
    w_dw2 = np.zeros((3, 3, 8))
    w_pw3 = np.zeros((8, 8))
    b_pw3 = np.zeros(8)
    w_head_s = np.zeros((8, 1))
    b_head_s = np.zeros(1) # Initialized to 0

    w_dw_h = np.zeros((3, 3, 8))
    w_head_h = np.zeros((8, 1))
    b_head_h = np.full(1, -4.0) # Initialized to -4

    # --- Accumulated Path Trust (t_s) ---
    x = pointwise_conv2d(features, w_enc, b_enc)
    x = silu(x)

    x = depthwise_conv2d(x, w_dw1)
    x = silu(x)
    x = pointwise_conv2d(x, w_pw1, b_pw1)
    x = silu(x)

    x = pointwise_conv2d(x, w_pw2, b_pw2)
    x = silu(x)

    x = depthwise_conv2d(x, w_dw2)
    x = silu(x)
    x = pointwise_conv2d(x, w_pw3, b_pw3)
    x = silu(x)

    t_s_raw = pointwise_conv2d(x, w_head_s, b_head_s)
    t_s = sigmoid(t_s_raw)

    # --- Denoised Path Trust (t_h) ---
    x_h = depthwise_conv2d(features, w_dw_h)
    x_h = silu(x_h)
    t_h_raw = pointwise_conv2d(x_h, w_head_h, b_head_h)
    t_h = sigmoid(t_h_raw)

    return t_s, t_h

def apply_static_override(t_s, t_h, is_static):
    """Overrides t_s to 1 when camera is static."""
    if is_static:
        return np.ones_like(t_s), t_h
    return t_s, t_h
```

### Parameters
*   **Hidden Width:** 8 for all layers [S1, unofficial].
*   **Activation:** SiLU for all layers [S1, unofficial].
*   **Static Camera Override:** When the camera is static, $t_s$ is overridden to 1, as samples are i.i.d. and the running mean is the minimum-variance estimator [S1, unofficial].

### Edge Cases and Pitfalls
*   **Holes:** Invalid current depths (holes from stochastic sampling) are filled by borrowing the average valid depth in a $3 \times 3$ neighborhood [S1, unofficial]. If the neighborhood is empty, the far plane depth is used [S1, unofficial].
*   **Cold Start:** The denoised path trust $t_h$ starts low ($\approx 0.02$) to trust the current frame initially [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The network is lightweight, with a hidden width of 8 and small kernels ($3 \times 3$) [S1, unofficial]. The accumulated path predictor has a $5 \times 5$ receptive field [S1, unofficial]. The denoised path predictor is even smaller [S1, unofficial]. The inference budget is dominated by the accumulated path predictor [S1, unofficial].
*   **Memory Complexity:** The network weights are small (hidden width 8) [S1, unofficial]. The input feature map is 8 channels per pixel [S1, unofficial].
*   **Strengths:** Efficiently suppresses residual temporal jitter and spurious disocclusion resets [S1, unofficial]. The static camera override provides optimal stability when motion is absent [S1, unofficial].
*   **Limitations:** Relies on accurate reprojection [S1, unofficial]. If reprojection fails (e.g., large occlusions), the trust features may be misleading, though the network is designed to detect such inconsistencies via motion and depth cues [S1, unofficial].
*   **When to use:** When denoising stochastic Gaussian splatting outputs with temporal accumulation [S1, unofficial].
*   **When not to use:** If reprojection is not available or unreliable [S1, unofficial].

## Background
The Trust Prediction Network is part of the denoising pipeline for stochastic Gaussian splatting, as described in "Ultra-fast Neural Inference for Stochastic Gaussian Splatting Denoising" [S1, unofficial]. It is designed to work alongside spatial filtering and other temporal consistency measures to produce high-quality, jitter-free renders [S1, unofficial]. The method builds on the concept of reprojection confidence measurement (15150-reprojection-confidence-measurement.md) [S1, unofficial].

## Sources
[S1] Ultra-fast Neural Inference for Stochastic Gaussian Splatting Denoising, https://arxiv.org/abs/2609.25604, fetched 2026-10-29 (unofficial)
