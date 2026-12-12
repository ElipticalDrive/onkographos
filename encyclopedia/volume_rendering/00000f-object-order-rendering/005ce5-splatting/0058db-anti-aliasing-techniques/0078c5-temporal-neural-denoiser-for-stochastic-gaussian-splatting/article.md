# Temporal Neural Denoiser for Stochastic Gaussian Splatting

Also called: Stochastic Gaussian Splatting Denoiser, Stochastic Gaussian Splatting Denoising, StochasticSplats, Temporal Neural Denoiser

## Overview
A lightweight temporal neural denoiser for view-consistent stochastic splatting that suppresses Monte Carlo noise while retaining sort-free, blend-free rasterization performance [S1, unofficial]. It operates on a per-pixel stream shared by view-consistent stochastic splatting renderers, combining dual-path exponential moving average accumulation, per-pixel learned trust prediction for history validation, a fixed anisotropic spatial filter, and a variance-gated composition with stabilization [S1, unofficial]. Unlike generic temporal anti-aliasing (TAA) or frame averaging, which are insufficient under free camera navigation for stochastic splatting, this method uses a dedicated denoiser because heuristics and generic anti-aliasing methods malfunction due to semi-transparent fragments jittering between frames and no noise-free G-Buffer guidance [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input $o_t$**: The current stochastic observation per pixel, containing colour, depth, and decoded payload [S1, unofficial].
*   **Input $h_{t-1}$**: The temporal state from the previous frame, containing accumulated history buffers and counters [S1, unofficial].
*   **Output $\tilde{I}_t$**: The denoised output frame [S1, unofficial].

**Data Structures:**
The temporal state $h_{t-1}$ maintains two exponential moving averages per pixel and associated counters:
1.  $S_t$: Accumulated mean over raw stochastic samples, converging to the unbiased alpha-blended image [S1, unofficial].
2.  $D_t$: Denoised mean over spatially filtered frames, suppressing visually prominent noise in disocclusions with low frame accumulation [S1, unofficial].
3.  $n_s, n_h$: Integer counters tracking the effective history length for the raw and history paths, respectively [S1, unofficial].
4.  $\text{var}_t$: Per-pixel variance metric used for gating [S1, unofficial].

**Numbered Steps:**
1.  **Reprojection and Consistency:** Reproject the temporal state $h_{t-1}$ into the current view using depth and motion vectors from $o_t$, then derive consistency features $c_t$ [S1, unofficial].
2.  **Trust Prediction:** Pass $c_t$ through the trust network $f_\theta$ to predict trust values $(t_s, t_h)$ for the raw sample path and history path [S1, unofficial].
3.  **Spatial Filtering:** Apply the fixed anisotropic filter $F_\phi$ to $o_t$ to produce the filtered observation $d_t$ [S1, unofficial].
4.  **Dual-Path Accumulation:** Update the temporal state using $\mathcal{U}$ with $o_t$, $d_t$, $h_{t-1}$, $t_s$, and $t_h$ to compute the new accumulated mean $S_t$ and denoised mean $D_t$ [S1, unofficial].
5.  **Variance Gating:** Compute the variance metric $\text{var}_t$ and pass it through the variance gate $\mathcal{G}_\gamma$ along with $n_s$ and $n_h$ to obtain the gating weight $g_t$ [S1, unofficial].
6.  **Composition:** Blend the two means per pixel to produce the output frame $\tilde{I}_t$ [S1, unofficial].

**Formulas:**
The core recurrence equations are [S1, unofficial]:
$$
\begin{aligned}
c_t &= \mathcal{R}(o_t, h_{t-1}), & (t_s, t_h) &= f_\theta(c_t), \\
d_t &= F_\phi(o_t), & (S_t, D_t) &= \mathcal{U}(o_t, d_t, h_{t-1}, t_s, t_h), \\
g_t &= \mathcal{G}_\gamma(\text{var}_t, n_s, n_h), & \tilde{I}_t &= g_t D_t + (1 - g_t) S_t.
\end{aligned}
$$
Here $o_t$ is the current stochastic observation (colour, depth, decoded payload), $h_{t-1}$ the temporal state, and $\tilde{I}_t$ the output frame [S1, unofficial]. $\mathcal{R}$ reprojects the state into the current view and derives consistency features [S1, unofficial]. $f_\theta$ predicts how much reprojected history each of two complementary paths may trust [S1, unofficial]. $F_\phi$ is a fixed anisotropic kernel with footprints parameterised by learned neural-view scalars $\phi$ [S1, unofficial]. $\mathcal{U}$ is the exponential-moving-average update yielding an accumulated mean $S_t$ over raw samples and a denoised mean $D_t$ over filtered frames [S1, unofficial]. $\mathcal{G}_\gamma$ is a variance gate fusing the two means per pixel [S1, unofficial].

**Parameters:**
*   $\theta$: Parameters for the trust networks $f_\theta$ [S1, unofficial].
*   $\phi$: Parameters for the anisotropic filter footprints $F_\phi$ [S1, unofficial].
*   $\gamma$: Scalar parameter for the variance gate $\mathcal{G}_\gamma$ [S1, unofficial].
*   These are optimised jointly under a single photometric objective on $\tilde{I}_t$ through the same recurrent state transition used at inference [S1, unofficial].
*   Stochastic suffix length $K$: 8 [S1, unofficial].
*   History caps $n_{\max}$: 24 for denoised output, 128 for accumulated path [S1, unofficial].
*   Disocclusion mask depth threshold $\tau_d$: 0.02 (relative) [S1, unofficial].
*   Disocclusion mask min opacity/colour tolerance: 0.6 / 0.05 [S1, unofficial].
*   Disocclusion trust penalty weight: 0.03 (adds 0.05 on both paths in fast transfer) [S1, unofficial].
*   Filter axis-symmetry regulariser: 0.01 [S1, unofficial].
*   Gate warmup: 2000 steps [S1, unofficial].
*   Gate scalar minimum scale: $10^{-4}$ [S1, unofficial].
*   Gate time constant $\tau$: 8 frames [S1, unofficial].
*   Near-static trust regularisers ($t_s / t_h$): 0.01 / 0.01 (0.005 / 0.005 in fast transfer) [S1, unofficial].
*   Loss function: L1 + 0.05 SSIM + 0.01 LPIPS [S1, unofficial].
*   Auxiliary vanilla-colour loss: 0.2 applied to the accumulated path [S1, unofficial].
*   Temporal step ratio: 0.7 [S1, unofficial].
*   Chain-length curriculum: 2 to 128 [S1, unofficial].
*   Max perturbation angle/position: $3.0^\circ$ / $0.003 \times \text{scene radius}$ [S1, unofficial].
*   Drift/lateral-dolly chain fractions: 0.25 / 0.25 [S1, unofficial].
*   Lateral dolly total length: 0.5 to 1.1 m [S1, unofficial].
*   Finetune steps: 15k (4k for fast transfer) [S1, unofficial].
*   Trust feature $V_2$: Set to zero in the zero-shot variant to neutralise the neural-view payload [S1, unofficial].
*   Spatial filter fallback: Fixed isotropic kernel with $x = y = 2$ and $\rho = 0$ in the covariance parameterisation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Free Camera Navigation:** Generic TAA fails because semi-transparent fragments jitter between frames [S1, unofficial].
*   **No G-Buffer:** The method is designed for purely noisy inputs; it cannot use noise-free G-buffers which are unavailable in stochastic splatting [S1, unofficial].
*   **Disocclusions:** The denoised path ($D_t$) suppresses noise in disocclusions where frame accumulation is low, using depth threshold $\tau_d=0.02$, min opacity 0.6, and colour tolerance 0.05 for detection [S1, unofficial].
*   **MSAA Sampling:** In the official viewer, all MSAA samples share one draw by default; a small fix is required so that each MSAA sample draws an independent stochastic sample [S1, unofficial].
*   **Zero-Shot Transfer:** Deploying the room checkpoint verbatim on every scene neutralises the neural-view payload ($V_2=0$) and falls back to the isotropic filter, trading a small PSNR/CVVDP margin for slightly better SSIM/LPIPS [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def temporal_neural_denoiser_step(o_t, h_prev, params):
    """
    Single step of the Temporal Neural Denoiser for Stochastic Gaussian Splatting.
    
    Args:
        o_t: Current stochastic observation (tensor: [H, W, C+D+Payload])
        h_prev: Temporal state from previous frame (dict containing S_prev, D_prev, n_s, n_h, var_prev)
        params: Model parameters (theta, phi, gamma, n_max_s, n_max_h, tau_d, min_scale)
        
    Returns:
        I_tilde_t: Denoised output frame (tensor: [H, W, C])
        h_curr: Updated temporal state
    """
    # 1. Reprojection and Consistency Features
    # [G] Standard inverse depth warping using motion vectors from o_t depth/pose.
    # Consistency features c_t encode reprojection error and depth difference.
    c_t = reprojection_operator(o_t, h_prev)
    
    # 2. Trust Prediction
    # [G] Small convolutional network predicting scalar trust maps t_s, t_h in [0, 1].
    t_s, t_h = trust_network(c_t, params.theta)
    
    # 3. Spatial Filtering
    # [G] Fixed anisotropic kernel with footprint orientation/scale from phi.
    d_t = anisotropic_filter(o_t, params.phi)
    
    # 4. Dual-Path EMA Update
    # Update counters with history caps
    n_s = min(h_prev['n_s'] + 1, params.n_max_s)
    n_h = min(h_prev['n_h'] + 1, params.n_max_h)
    # EMA blending using trust weights
    S_curr = t_s * o_t + (1.0 - t_s) * h_prev['S']
    D_curr = t_h * d_t + (1.0 - t_h) * h_prev['D']
    
    # 5. Variance Gating
    # [G] Compute variance of stochastic samples or history difference.
    var_t = compute_variance(o_t, h_prev)
    # [G] Sigmoid gate scaled by gamma, clamped to [min_scale, 1.0]
    g_t = min(max(1.0 / (1.0 + math.exp(-params.gamma * (var_t - params.tau_d))), params.min_scale), 1.0)
    
    # 6. Composition
    I_tilde_t = g_t * D_curr + (1.0 - g_t) * S_curr
    
    # 7. State Update
    h_curr = {
        'S': S_curr, 'D': D_curr,
        'n_s': n_s, 'n_h': n_h, 'var': var_t
    }
    return I_tilde_t, h_curr

def reprojection_operator(o_t, h_prev):
    # [G] Inverse depth warping using motion vectors; returns consistency features.
    pass

def trust_network(c_t, theta):
    # [G] Convolutional MLP predicting trust maps t_s, t_h.
    pass

def anisotropic_filter(o_t, phi):
    # [G] Anisotropic convolution with footprint parameters phi.
    pass

def compute_variance(o_t, h_prev):
    # [G] Per-pixel variance of stochastic samples or history difference.
    pass
```

## Subtopics

### ST-TAA
A baseline denoising method that adapts the stochastic rasterization pipeline from StochasticSplats to render per-pixel 2DGS scenes, using temporal accumulation without learned trust or spatial filtering [S1, unofficial]. It renders per-pixel 2DGS scenes with the same stochastic rasterizer that feeds the denoiser, reimplements temporal anti-aliasing (TAA) accumulation described in StochasticSplats on the stochastic rasterizer output, and reduces to equal-weight frame accumulation on static cameras [S1, unofficial]. It serves as a baseline to isolate the denoiser's contribution, as both baseline and denoiser consume the identical 1 spp stream of the identical scene representation [S1, unofficial].

## Operating characteristics
*   **Performance:** The denoiser’s overhead stays below the time saved by removing sorting and blending, retaining sort-free, blend-free rasterization performance [S1, unofficial].
*   **Quality:** The combined pipeline retains a PSNR gap to sorted alpha-blending renderers but achieves temporally stable, visually compelling outputs during free camera navigation [S1, unofficial].
*   **Metrics:** Evaluated using PSNR, SSIM, LPIPS(VGG), and ColorVideoVDP (JOD units) for navigation video quality [S1, unofficial].
*   **Measured Performance:** Average PSNR of 29.80 for the per-scene fine-tuned configuration and 29.34 for the zero-shot variant on per-track breakdowns [S1, unofficial].
*   **Scaling:** The method operates per-pixel with fixed kernel sizes and constant-time EMA updates, scaling linearly with resolution [S1, unofficial].
*   **Strengths and Limitations:** Handles semi-transparent fragment jitter and lacks noise-free G-Buffer guidance requirements, but does not fully close the PSNR gap to sorted alpha-blending renderers [S1, unofficial].
*   **When to use/not:** Use for real-time stochastic 2DGS rendering under free camera navigation where sort-free performance is critical; avoid when noise-free G-buffers are available or when maximum photometric accuracy is required over temporal stability [S1, unofficial].

## Background
The method addresses the limitations of Gaussian Splatting rendering, which eliminates sorting and alpha blending at the cost of introducing spatial noise [S1, unofficial]. It builds on view-consistent stochastic splatting renderers and is validated on stochastic 2D Gaussian Splatting rendering [S1, unofficial]. The work is part of a broader effort to enable real-time neural rendering with stochastic rasterization, leveraging insights from temporal anti-aliasing (TAA) and learning-based super-sampling but adapting them for the specific constraints of stochastic splatting (no G-buffer, jittering fragments) [S1, unofficial].

## Sources
[S1] Ultra-fast Neural Inference for Stochastic Gaussian Splatting Denoising, https://arxiv.org/abs/2609.25604, fetched 2026-10-29 (unofficial)
