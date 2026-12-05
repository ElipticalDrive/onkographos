# Unsupervised Decomposition and Enhancement in NeRF

Also called: LLNeRF, Lighting up NeRF

## Overview
This method decomposes the view-dependent color $\mathbf{c}$ in a Neural Radiance Field (NeRF) into a view-dependent lighting component $\mathbf{v}$ and a view-independent reciprocal color basis $\mathbf{r}$, then enhances $\mathbf{v}$ using a neural network without ground truth supervision [S1]. It solves the problem of color distortion and low brightness in low-light novel view synthesis by leveraging 3D geometry and priors to constrain the decomposition, unlike 2D Retinex methods that require ground truth [S1]. It builds on [View-Dependent Appearance and Lighting](18221-view-dependent-appearance-and-lighting.md) by removing the direct view-direction condition from the color prediction branch and instead predicting reciprocal components [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Training images (typically RAW or processed low-light images), camera poses, and intrinsics [S1].
*   **Outputs:** Enhanced novel view images $I_e$, enhanced radiance field parameters [S1].

**Data Structures:**
The model consists of three main neural networks:
1.  **Radiance Field Network:**
    *   **Density MLP:** Takes encoded position $\tau$. Output: 1 channel (density) [S1].
    *   **Feature MLP 1:** Takes encoded position $\tau$. Output: 8x256 channels [S1].
    *   **Direction MLP:** Takes encoded direction $\mathbf{d}$. Output: 1x128 channels [S1].
    *   **Feature MLP 2:** Takes output of Feature MLP 1. Output: 1x256 channels [S1].
    *   **Color MLP:** Takes concatenated output of Feature MLP 2 and Direction MLP. Output: 3 channels (RGB) [S1].
2.  **Enhancement Model $\phi$:**
    *   **Coeff MLP:** Takes output of Feature MLP 2. Output: 4 channels (1 scalar $\alpha$, 3D vector $\gamma$) [S1].
    *   **Color MLP:** Takes output of Feature MLP 2. Output: 3 channels [S1].

**Numbered Steps:**

1.  **Encoding:** Encode spatial coordinate $\tau$ and view direction $\mathbf{d}$ using hierarchical positional encoding [S1, 18457].
2.  **Feature Extraction:**
    *   Compute density $\sigma$ from $\tau$ via Density MLP [S1].
    *   Compute base feature $\mathbf{f}$ from $\tau$ via Feature MLP 1 [S1].
    *   Compute direction feature $\mathbf{d}_{feat}$ from $\mathbf{d}$ via Direction MLP [S1].
    *   Compute refined feature $\mathbf{f}_{ref}$ from $\mathbf{f}$ via Feature MLP 2 [S1].
3.  **Decomposition:**
    *   Compute view-dependent lighting component $v$ using MLP $F_1$ with inputs $\tau, \mathbf{d}$ and parameters $\Theta_{F1}$:
        $$ v = F_1(\tau, \mathbf{d}; \Theta_{F1}) $$
        [S1]
    *   Compute view-independent reciprocal color basis $r$ using MLP $F_2$ with input $\tau$ and parameters $\Theta_{F2}$:
        $$ r = F_2(\tau; \Theta_{F2}) $$
        [S1]
    *   The unenhanced view-dependent color is $c = v \circ r$ [S1].
4.  **Enhancement Function:**
    *   Apply enhancement function $\phi$ to $v$ to produce enhanced lighting $\hat{v}$:
        $$ \hat{v} = \phi(v) = \left( \frac{v}{v_0} \right)^{\frac{\alpha}{1+\gamma_0}} \cdot \gamma $$
        [S1]
        *   $\alpha$: Scalar output from Coeff MLP, adjusts global lighting gain [S1].
        *   $\gamma$: 3D vector output from Coeff MLP, applies color distortion correction (permutation) [S1].
        *   $\gamma_0$: Fixed value to initialize the non-linear transform [S1].
        *   $v_0$: Fixed value used to initialize the non-linear transform [S1].
5.  **Rendering:**
    *   Compute enhanced color $\hat{c}$ for a sample:
        $$ \hat{c} = \hat{v} \circ r $$
        [S1]
    *   Accumulate along ray to get enhanced pixel color $\hat{c}_r$:
        $$ \hat{c}_r = \sum_i w_i \hat{v}_i \circ r_i $$
        [S1]
    *   Enhanced image $I_e$ is the collection of $\hat{c}_r$ for all pixels [S1].

**Loss Functions:**

1.  **Gray-world Prior-based Colorimetric Supervision ($L_c$):**
    $$ L_c = \mathbb{E}[(\hat{c}_r - e)^2] + \lambda_1 \mathbb{E}\left[ \frac{\text{var}_c(\hat{c}_r)}{\beta_1 + \text{var}_c(r_r)} \right] + \lambda_2 \|\gamma\|^2 $$
    [S1]
    *   $e$: Target brightness, set to 0.55 [S1].
    *   $\text{var}_c$: Channel-wise variance [S1].
    *   $r_r$: Integrated reciprocal component $r$ along the ray [S1].
    *   $\lambda_1, \lambda_2, \beta_1$: Hyper-parameters [S1].
    *   Purpose: Improve brightness, correct color distortion via gray-world prior, and regularize $\gamma$ [S1].

2.  **Smoothness Prior-based Supervision ($L_s$):**
    $$ L_s = L_{sa} + L_{sg} $$
    [S1]
    $$ L_{sa} = \frac{1}{2} \left[ \frac{(\alpha_r - \alpha_{rh})^2}{(v_r - v_{rh})^2 + \epsilon_1} + \frac{(\alpha_r - \alpha_{rv})^2}{(v_r - v_{rv})^2 + \epsilon_1} \right] $$
    [S1]
    *   $L_{sg}$ is computed identically for $\gamma$ [S1].
    *   $\alpha_r, \gamma_r$: Integrated coefficients along the ray [S1].
    *   $v_r$: Integrated view-dependent component along the ray [S1].
    *   $\alpha_{rh}, \alpha_{rv}$: Integrated $\alpha$ of neighboring rays in horizontal and vertical directions [S1].
    *   $v_{rh}, v_{rv}$: Integrated $v$ of neighboring rays in horizontal and vertical directions [S1].
    *   $\epsilon_1$: Small constant to prevent division by zero [S1].
    *   Purpose: Preserve local structure and smoothness of coefficients [S1].

3.  **Data Supervision:**
    $$ L_{data} = \mathbb{E}[\eta(\tilde{c}_r) - \eta(c_r)] $$
    [S1]
    *   $\tilde{c}_r$: Observed RAW pixel value [S1].
    *   $c_r$: Predicted color (unenhanced) [S1].
    *   $\eta(y) = \log(y + \epsilon_2)$: Tone mapping function [S1].
    *   $\epsilon_2$: Small constant [S1].
    *   Purpose: Amplify errors in dark regions to facilitate learning [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class EnhancementModel(nn.Module):
    def __init__(self, feature_dim=256):
        super().__init__()
        # Coeff MLP: outputs 4 channels (1 alpha, 3 gamma)
        self.coeff_mlp = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        )
        # Color MLP: outputs 3 channels
        self.color_mlp = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )
        self.gamma0 = 0.1  # Fixed initialization value [G]

    def forward(self, feature):
        coeffs = self.coeff_mlp(feature)
        alpha = coeffs[:, 0:1]  # Scalar
        gamma = coeffs[:, 1:4]  # 3D vector
        return alpha, gamma

def enhance_lighting(v, alpha, gamma, gamma0=0.1):
    """
    Apply dynamic gamma correction to lighting component v.
    v: (N, 1) view-dependent component
    alpha: (N, 1) scalar gain
    gamma: (N, 3) color distortion vector
    gamma0: fixed initialization value
    """
    v0 = 1.0  # [G] v0 is not explicitly defined in sources; assumed 1.0
    exponent = alpha / (1.0 + gamma0)
    v_hat = (v / v0) ** exponent * gamma
    return v_hat

def compute_gray_world_loss(c_hat, r_integrated, gamma, e=0.55, lambda1=1.0, lambda2=0.1, beta1=1e-3):
    """
    Compute gray-world prior loss Lc.
    c_hat: (N, 3) enhanced pixel color
    r_integrated: (N, 3) integrated reciprocal component
    gamma: (N, 3) color distortion vector
    """
    loss_brightness = torch.mean((c_hat - e) ** 2)
    var_c_hat = torch.var(c_hat, dim=0, unbiased=False)
    var_r = torch.var(r_integrated, dim=0, unbiased=False)
    loss_gray = torch.mean(var_c_hat / (beta1 + var_r))
    loss_reg = lambda2 * torch.mean(gamma ** 2)
    return loss_brightness + loss_gray + loss_reg

def compute_smoothness_loss(alpha_r, gamma_r, v_r, alpha_rh, alpha_rv, gamma_rh, gamma_rv, epsilon1=1e-6):
    """
    Compute smoothness loss Ls.
    alpha_r, gamma_r, v_r: Integrated values for current ray
    alpha_rh, alpha_rv, gamma_rh, gamma_rv: Integrated values for horizontal/vertical neighbors
    """
    denom_a_h = (v_r - v_rh)**2 + epsilon1
    denom_a_v = (v_r - v_rv)**2 + epsilon1
    Lsa = 0.5 * ( (alpha_r - alpha_rh)**2 / denom_a_h + (alpha_r - alpha_rv)**2 / denom_a_v )
    
    denom_g_h = (v_r - v_rh)**2 + epsilon1
    denom_g_v = (v_r - v_rv)**2 + epsilon1
    Lsg = 0.5 * ( (gamma_r - gamma_rh)**2 / denom_g_h + (gamma_r - gamma_rv)**2 / denom_g_v )
    
    return Lsa + Lsg

def compute_data_loss(c_tilde, c_pred, epsilon2=1e-6):
    """
    Compute data loss from RAW images.
    c_tilde: Observed RAW pixel
    c_pred: Predicted color
    """
    eta = lambda y: torch.log(y + epsilon2)
    loss = torch.mean(eta(c_tilde) - eta(c_pred))
    return loss
```

**Parameters:**
*   $\alpha$: Scalar output by Coeff MLP, adjusts global lighting gain [S1].
*   $\gamma$: 3D vector output by Coeff MLP, applies color distortion correction [S1].
*   $\gamma_0$: Fixed value to initialize the non-linear transform [S1].
*   $e$: Hyper-parameter for gray-world prior, set to 0.55 [S1].
*   $\lambda_1, \lambda_2, \beta_1$: Hyper-parameters for $L_c$ [S1].
*   $\epsilon_1$: Small constant in smoothness loss denominator [S1].
*   $\epsilon_2$: Small constant in tone mapping function [S1].

**Edge Cases and Pitfalls:**
*   **RAW Image Noise Bias:** Non-linear ISP processes change noise distribution, causing predicted color $c_r$ to converge to a biased value $\bar{c}_r + b$ instead of true color $\bar{c}_r$, leading to color distortions [S1]. The method addresses this via the enhancement and loss functions [S1].
*   **Division by Zero:** Small constants $\epsilon_1, \epsilon_2$ are used to prevent division by zero in smoothness loss and tone mapping [S1].
*   **Convergence to Gray:** The gray-world prior might push colors to gray; the dynamic weight based on $r$ relaxes this for saturated colors [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Measured Performance:** Not given in the sources. [S1]
*   **Strengths:** Unsupervised, leverages 3D geometry, preserves geometry while enhancing lighting, handles low-light and color distortion [S1].
*   **Limitations:** Requires careful tuning of hyper-parameters ($\lambda_1, \lambda_2, e$), relies on the assumption of zero-mean noise in RAW images [S1].
*   **When to use:** Low-light novel view synthesis where ground truth enhanced images are unavailable [S1].
*   **When not to use:** When ground truth enhanced images are available, or when high dynamic range is not a concern [S1].

## Background
*   **Origin:** Proposed in "Lighting up NeRF via Unsupervised Decomposition and Enhancement" [S1].
*   **History:** Builds on NeRF [18457, unofficial] and RawNeRF [21, unofficial]. Inspired by Retinex theory [S1].
*   **Usage:** Low-light image enhancement, novel view synthesis [S1].

## Sources
[S1] Lighting up NeRF via Unsupervised Decomposition and Enhancement, https://doi.org/10.1109/iccv51070.2023.01161, fetched 2026-10-29
