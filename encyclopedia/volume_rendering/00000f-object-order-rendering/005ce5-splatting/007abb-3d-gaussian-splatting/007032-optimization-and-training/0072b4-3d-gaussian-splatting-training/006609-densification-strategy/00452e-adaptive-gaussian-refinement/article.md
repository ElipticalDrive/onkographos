# Adaptive Gaussian Refinement

Also called: 7DGS Adaptive Refinement, Residual Gaussian Update

## Overview
Adaptive Gaussian Refinement is a technique that dynamically adjusts Gaussian parameters using neural network-predicted residuals to improve the modeling of complex non-rigid deformations and time-varying appearance in 7D Gaussian Splatting [S1]. It addresses the limitation of static covariance matrices in standard 3D Gaussian Splatting, which cannot adequately represent dynamic shape changes or motion-induced deformations [S1]. By injecting learned residual corrections into the spatial, temporal, directional, and covariance parameters, it enables accurate representation of dynamic scenes while maintaining real-time rendering efficiency [S1].

## How it works
The method operates by constructing a context-aware feature vector for each Gaussian and using lightweight MLPs to predict adjustments (residuals) to the base Gaussian parameters [S1]. These adjustments are applied before the conditional slicing step [S1].

**Inputs and Outputs:**
*   **Inputs:** Base Gaussian parameters: spatial mean $\mu_p$, temporal coordinate $\mu_t$, directional mean $\mu_d$, vectorized lower-triangular elements of the 7D covariance matrix $l$, and base opacity $\alpha$ [S1]. The observed time $t$ and view direction $d$ are also required for the feature construction and subsequent slicing [S1].
*   **Outputs:** Refined parameters: $\hat{\mu}_p$, $\hat{\mu}_t$, $\hat{\mu}_d$, and $\hat{l}$ [S1].

**Data Structures:**
*   **Feature Vector $f$:** A concatenated vector containing $\mu_p$, $\mu_t$, $\mu_d$, and a temporal encoding $\gamma(t)$ [S1].
*   **MLP Residual Networks:** Four separate two-layer MLPs, one for each parameter group ($\phi_p, \phi_t, \phi_d, \phi_l$) [S1]. Each MLP has an input dimension $C_{in}$ (the size of $f$), a hidden dimension of 64, and an output dimension $C_{out}$ (matching the dimension of the respective parameter) [S1].

**Numbered Steps:**
1.  **Construct Feature Vector:** Concatenate the spatial mean $\mu_p$, temporal coordinate $\mu_t$, directional mean $\mu_d$, and the high-frequency temporal encoding $\gamma(t)$ to form the feature vector $f$:
    $$f = \mu_p \oplus \mu_t \oplus \mu_d \oplus \gamma(t)$$
    where $\oplus$ denotes vector concatenation [S1].
2.  **Compute Temporal Encoding:** Calculate $\gamma(t)$ using positional encoding with $K=10$ frequencies:
    $$\gamma(t) = [\sin(2\pi t), \cos(2\pi t), \dots, \sin(2^{K-1}\pi t), \cos(2^{K-1}\pi t)]$$
    This provides a rich representation of time, capturing both low-frequency trends and high-frequency details [S1].
3.  **Predict Residuals:** Pass $f$ through the four MLPs to predict residuals for position, time, direction, and covariance:
    $$r_p = \phi_p(f), \quad r_t = \phi_t(f), \quad r_d = \phi_d(f), \quad r_l = \phi_l(f)$$
    The MLP architecture is $C_{in} \times 64 \times C_{out}$ [S1].
4.  **Apply Residuals:** Add the predicted residuals to the original parameters to obtain the refined estimates:
    $$\hat{\mu}_p = \mu_p + r_p$$
    $$\hat{\mu}_t = \mu_t + r_t$$
    $$\hat{\mu}_d = \mu_d + r_d$$
    $$\hat{l} = l + r_l$$
    Here, $l$ represents the vectorized lower-triangular elements of the 7D covariance matrix [S1].
5.  **Reconstruct Covariance (Implicit):** The refined covariance matrix $\hat{\Sigma}$ is reconstructed from $\hat{l}$ as $\hat{\Sigma} = \hat{L}\hat{L}^\top$, where $\hat{L}$ is the lower-triangular matrix formed from $\hat{l}$ [S1]. This refined covariance is then used in the subsequent conditional slicing step [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def temporal_encoding(t, K=10):
    frequencies = np.power(2, np.arange(K))
    angles = 2 * np.pi * frequencies * t
    return np.concatenate([np.sin(angles), np.cos(angles)])

def adaptive_gaussian_refinement(mu_p, mu_t, mu_d, l, t, mlps):
    gamma_t = temporal_encoding(t)
    f = np.concatenate([mu_p, mu_t, mu_d, gamma_t])
    hat_mu_p = mu_p + mlps['phi_p'](f)
    hat_mu_t = mu_t + mlps['phi_t'](f)
    hat_mu_d = mu_d + mlps['phi_d'](f)
    hat_l = l + mlps['phi_l'](f)
    return hat_mu_p, hat_mu_t, hat_mu_d, hat_l
```

**Parameters:**
*   $K$: Number of frequency bands for temporal encoding. Default value is 10 [S1].
*   MLP Hidden Dimension: Fixed at 64 [S1].
*   MLP Input/Output Dimensions ($C_{in}, C_{out}$): Determined by the dimensions of the concatenated feature vector and the respective Gaussian parameters [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The addition of residuals assumes that the residuals are small enough not to destabilize the Gaussian parameters significantly [G]. In practice, gradient clipping on the MLP outputs or parameters may be necessary to prevent explosion during training [G].
*   **Dimensionality Mismatch:** The dimensions of $f$ and the MLP outputs must match the dimensions of $\mu_p, \mu_t, \mu_d,$ and $l$ exactly [G].

## Operating characteristics
*   **Time Complexity:** The refinement adds a forward pass through four small MLPs per Gaussian per frame [S1].
*   **Memory Complexity:** Requires storing the weights of the four MLPs, which are shared across Gaussians rather than stored per-Gaussian [S1, G]. The feature vector $f$ is computed on the fly [G].
*   **Strengths:** Enables modeling of complex non-rigid deformations and time-varying appearance that static Gaussians cannot capture [S1]. Maintains compatibility with existing real-time rendering pipelines [S1].
*   **Limitations:** Requires training additional neural networks [S1]. Performance depends on the capacity of the MLPs to learn the residuals [G].
*   **When to Use:** When rendering dynamic scenes with complex non-rigid motions or time-varying appearance in a 7D Gaussian Splatting framework [S1].

## Background
Adaptive Gaussian Refinement was introduced in the 7DGS (Unified Spatial-Temporal-Angular Gaussian Splatting) paper [S1]. It was developed to address the limitation of the intrinsic shape of each Gaussian (determined by its covariance) remaining static over time, which hinders representing complex dynamic behaviors such as non-rigid deformations or motion-induced shape changes [S1]. The method was evaluated on synthetic monocular videos (D-NeRF), in-the-wild multi-view videos (Technicolor), and a custom dataset (7DGS-PBR) [S1].

## Sources
[S1] 7DGS: Unified Spatial-Temporal-Angular Gaussian Splatting, https://arxiv.org/abs/2503.07946v1, fetched 2026-10-26
