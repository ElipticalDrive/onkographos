# Dual-EMA Temporal Denoising with Variance Gate

Also called: Accumulated and Denoised paths, Two-path EMA denoiser

## Overview
Dual-EMA Temporal Denoising with Variance Gate is a temporal denoising method that maintains two parallel exponential-moving-average (EMA) chains to balance asymptotic quality with temporal stability [S1, unofficial]. It solves the problem where spatial filtering of noisy stochastic samples lowers the quality ceiling once history is long, by keeping an accumulated path over raw samples for stable regions and a denoised path over spatially filtered frames for short histories and disoccluded regions [S1, unofficial]. It sets itself apart from single-path accumulators by using a variance gate to blend these two paths per pixel, and from its parent [Temporal Reprojection for Linear Models](11484-temporal-reprojection-for-linear-models.md) by operating on pixel colors and luminance moments rather than linear model coefficients [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Current frame's stochastic color samples ($x_{\text{raw}}$), spatially filtered color samples ($x_{\text{denoised}}$), reprojection data (depth, motion vectors) for warping previous state, and camera parameters [S1, unofficial].
*   **Output:** Final denoised color ($C_{\text{final}}$) [S1, unofficial].

**Data Structures:**
Per-pixel state for each path (Accumulated $S$, Denoised $H$):
*   `mean`: Running mean of the path ($X_S, X_H$) [S1, unofficial].
*   `n`: Effective sample count / history length ($n_s, n_h$) [S1, unofficial].
*   `y2`: Parallel running average of squared luminance for the accumulated path ($\bar{y}^2$) [S1, unofficial].
*   `y_bar`: Running average of luminance for the accumulated path ($\bar{y}$), required for variance calculation [G].

**Parameters:**
*   $n_{s,\text{max}}$: History cap for accumulated path = 128 frames [S1, unofficial].
*   $n_{h,\text{max}}$: History cap for denoised path = 24 frames [S1, unofficial].
*   $\tau$: Time constant for variance gate = 8 frames [S1, unofficial].
*   $\gamma$: Learned scalar for variance gate [S1, unofficial].
*   $\epsilon$: Small constant for numerical stability in standard error calculation [G].

**Steps:**

1.  **Reprojection:** Warp the previous temporal state (means $X_{\text{prev}}$, counts $n_{\text{prev}}$, and $\bar{y}^2_{\text{prev}}$ for accumulated path) into the current camera view using depth and motion vectors [S1, unofficial].
2.  **Trust Prediction:** Predict a trust weight $t \in [0, 1]$ for each path based on reprojection-derived motion, depth, and photometric consistency cues [S1, unofficial].
    *   For the accumulated path, $t_s$ is predicted by a convolutional network [S1, unofficial].
    *   For the denoised path, $t_h$ is predicted by a tiny head biased to distrust history at initialization [S1, unofficial].
    *   $t=1$ appends the current frame as one full sample; $t=0$ discards history and restarts; fractional values discount stale history [S1, unofficial].
3.  **EMA Update:** Update the mean and history length for each path using the predicted trust $t$ and the current frame's value $x$ [S1, unofficial].
    *   Calculate new denominator: $d = n \cdot t + 1$ [S1, unofficial].
    *   Update mean: $X = \frac{X_{\text{prev}} \cdot n \cdot t + x}{d}$ [S1, unofficial].
    *   Update history length: $n \leftarrow \min(d, n_{\text{max}})$ [S1, unofficial].
    *   For the accumulated path, also update the squared luminance average: $\bar{y}^2 \leftarrow \frac{\bar{y}^2_{\text{prev}} \cdot n \cdot t + y^2}{d}$ where $y$ is the luminance of $x$ [S1, unofficial].
4.  **Variance Calculation (Accumulated Path Only):** Compute temporal variance and standard error of the mean [S1, unofficial].
    *   Variance: $\text{var} = \max(\bar{y}^2 - \bar{y}^2, 0)$ (Note: Source text contains a typo $\bar{y}^2 - \bar{y}^2$; standard variance is $E[Y^2] - (E[Y])^2$, i.e., $\bar{y}^2 - (\bar{y})^2$) [S1, unofficial].
    *   Standard Error: $\text{err} = \sqrt{\text{var}/(n_s + \epsilon)}$ [S1, unofficial].
5.  **Variance-Gated Composition:** Blend the denoised path mean ($D = X_H$) and accumulated path mean ($S = X_S$) using a gate weight $g$ [S1, unofficial].
    *   Calculate reliability factor: $r = 1 - e^{-n_s/\tau}$ [S1, unofficial].
    *   Calculate gate weight: $g = 1 - r \cdot (1 - \text{clamp}(\gamma \cdot \text{err}, 0, 1))$ [S1, unofficial].
    *   Final color: $C_{\text{final}} = g \cdot D + (1 - g) \cdot S$ [S1, unofficial].
6.  **Stabilization Pass (STAB):** Apply a lightweight TAA variant to suppress residual temporal jitter of the composited output [S1, unofficial].
    *   Neighborhood clamping [S1, unofficial].
    *   Uniform blend weight [S1, unofficial].
    *   Color-consistency rescue against spurious disocclusion resets from depth jitter [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def update_dual_ema(state_prev, x_raw, x_denoised, trust_net_accum, trust_net_denoised, gamma, tau, eps, n_s_max, n_h_max):
    """
    state_prev: dict with keys 'X_s', 'n_s', 'y2_s', 'y_bar_s', 'X_h', 'n_h'
    x_raw: current raw stochastic color sample
    x_denoised: current spatially filtered color sample
    trust_net_accum, trust_net_denoised: functions predicting trust t from cues
    gamma: learned scalar
    tau: time constant (8)
    eps: small constant
    n_s_max: 128
    n_h_max: 24
    """
    # Step 1: Reprojection
    # Standard reprojection using depth and motion vectors. Not detailed in sources.
    X_s_prev = reproject(state_prev['X_s'])
    n_s_prev = reproject(state_prev['n_s'])
    y2_s_prev = reproject(state_prev['y2_s'])
    y_bar_s_prev = reproject(state_prev['y_bar_s'])
    
    X_h_prev = reproject(state_prev['X_h'])
    n_h_prev = reproject(state_prev['n_h'])
    
    # Handle invalid reprojections (e.g., disocclusion) by resetting n to 0 or small value.
    # Standard depth/motion validation. Not detailed in sources.
    X_s_prev, n_s_prev = handle_invalid_reprojection(X_s_prev, n_s_prev)
    X_h_prev, n_h_prev = handle_invalid_reprojection(X_h_prev, n_h_prev)
    
    # Step 2: Trust Prediction
    # Predict trust from motion, depth, photometric cues. Not detailed in sources.
    t_s = trust_net_accum()
    t_h = trust_net_denoised()
    
    # Step 3: EMA Update
    # Accumulated Path
    d_s = n_s_prev * t_s + 1
    X_s = (X_s_prev * n_s_prev * t_s + x_raw) / d_s
    n_s = min(d_s, n_s_max)
    
    # Update squared luminance average and luminance mean for accumulated path
    y_s = luminance(x_raw)
    y2_s = (y2_s_prev * n_s_prev * t_s + y_s * y_s) / d_s
    y_bar_s = (y_bar_s_prev * n_s_prev * t_s + y_s) / d_s
    
    # Denoised Path
    d_h = n_h_prev * t_h + 1
    X_h = (X_h_prev * n_h_prev * t_h + x_denoised) / d_h
    n_h = min(d_h, n_h_max)
    
    # Step 4: Variance Calculation (Accumulated Path)
    # Corrected from source typo: var = max(y2 - y_bar^2, 0)
    var = max(y2_s - y_bar_s * y_bar_s, 0)
    err = math.sqrt(var / (n_s + eps))
    
    # Step 5: Variance-Gated Composition
    r = 1 - math.exp(-n_s / tau)
    g = 1 - r * (1 - clamp(gamma * err, 0, 1))
    C_final = g * X_h + (1 - g) * X_s
    
    # Step 6: Stabilization Pass (STAB)
    # Lightweight TAA variant with neighborhood clamping and color-consistency rescue.
    # Not detailed in sources.
    C_final = stab_pass(C_final)
    
    return {
        'X_s': X_s, 'n_s': n_s, 'y2_s': y2_s, 'y_bar_s': y_bar_s,
        'X_h': X_h, 'n_h': n_h
    }, C_final

def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))

def luminance(color):
    return 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]

def reproject(value):
    # Standard reprojection using depth and motion vectors. Not detailed in sources.
    return value

def handle_invalid_reprojection(value, n):
    # Reset n to 0 or small value if reprojection is invalid. Not detailed in sources.
    return value, n

def stab_pass(color):
    # Neighborhood clamping, uniform blend, color-consistency rescue. Not detailed in sources.
    return color
```

## Subtopics

### Variance-Guided Temporal Denoising
A classic real-time Monte Carlo denoiser, minimally adapted to the stochastic stream for comparison [S1, unofficial]. It applies a 3x3 depth hole-fix, performs temporal accumulation with per-pixel luminance moments, and applies an $\tilde{a}$-trous wavelet filter edge-stopped by depth and variance-guided luminance [S1, unofficial]. Parameters are hand-tuned [S1, unofficial]. It serves as a baseline (ST-TAA) to evaluate the Dual-EMA method [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Dominated by the convolutional network for trust prediction ($f_\theta$) and the reprojection step [S1, unofficial]. The EMA updates and variance gate are $O(1)$ per pixel [S1, unofficial].
*   **Memory Complexity:** Per-pixel storage for two paths: means, history lengths, and squared luminance average for the accumulated path [S1, unofficial].
*   **Measured Performance:** Evaluated on PSNR, SSIM, LPIPS(VGG), and ColorVideoVDP (JOD units) [S1, unofficial]. Compared against SVGF and 1024-sample reference accumulation [S1, unofficial].
*   **Strengths:** Maintains high asymptotic quality in stable regions (accumulated path) while reacting quickly to changes and handling disocclusion (denoised path) [S1, unofficial].
*   **Limitations:** Requires a convolutional network for trust prediction, increasing inference cost [S1, unofficial]. Early in the sequence, the denoised path dominates, which may be noisier than a pure accumulator if the spatial filter is aggressive [S1, unofficial].
*   **When to Use:** Real-time stochastic rendering where temporal coherence is important and abrupt changes occur [S1, unofficial].
*   **When Not to Use:** Static scenes with no motion, where simple accumulation suffices, or when computational budget is extremely limited for neural inference [S1, unofficial].

## Background
Originated in the paper "Ultra-fast Neural Inference for Stochastic Gaussian Splatting Denoising" [S1, unofficial]. It is designed for stochastic rasterization of 1 spp streams [S1, unofficial]. The method builds on the concept of temporal reprojection but extends it to a two-path EMA structure with a variance-based gate [S1, unofficial].

## Sources
[S1] Ultra-fast Neural Inference for Stochastic Gaussian Splatting Denoising, https://arxiv.org/abs/2609.25604, fetched 2026-10-29 (unofficial)
