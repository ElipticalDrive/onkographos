# Factorized Appearance Response

Also called: DC-SH residual factors, Low-rank per-Gaussian factors

## Overview
Factorized Appearance Response maps a transfer function (TF) $T$ to per-Gaussian color and opacity adjustments using low-rank factorizations [S1, unofficial]. It enables appearance changes without retraining by computing residuals relative to a base appearance, conditioned on the TF [S1, unofficial]. It differs from standard Gaussian Splatting by decoupling geometric primitives from appearance logic, allowing multiple TFs to share the same underlying Gaussian proxy [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Base Gaussian parameters (opacity $o_i$, base color $\mathbf{C}_i^{\text{base}}$), TF $T$, region visibility flags $v_T(m)$, and learned factors [S1, unofficial].
*   **Outputs:** Final color $\mathbf{C}_i(T)$ and final opacity $\alpha_i(\pi, T)$ for each Gaussian $i$ [S1, unofficial].

**Data Structures:**
*   **Color Factors:** $\mathbf{A}_c^i \in \mathbb{R}^{3 \times r}$ for each Gaussian $i$ [S1, unofficial].
*   **Opacity Factors:** $\mathbf{a}_\alpha^i \in \mathbb{R}^r$ for each Gaussian $i$ [S1, unofficial].
*   **Stacked Factors:** All color and opacity factors are stacked into a single $4N \times r$ matrix, where $N$ is the number of Gaussians and $r$ is the latent dimension [S1, unofficial].
*   **Global Gains:** $\mathbf{g}^c \in \mathbb{R}^3$ and $g^\alpha \in \mathbb{R}$ [S1, unofficial].
*   **Constants:** $\mathbf{e}_0 = (1, 0, 0, 0)^\top \in \mathbb{R}^{Q_b}$ selects the DC SH row; $C_0 = 1/(2\sqrt{\pi})$ converts RGB offsets to DC-SH coefficients [S1, unofficial].

**Numbered Steps:**
1.  Compute the local code $\mathbf{z}_{i,T}$ for Gaussian $i$ and TF $T$ [S1, unofficial].
2.  Compute the alpha-change indicator to detect TF modifications:
    $$q^\alpha(T) = \mathbf{1} \left[ \left\| \mathbf{R}_T^{(B)}[:,:,\alpha] - \mathbf{R}_{T_0}^{(B)}[:,:,\alpha] \right\|_\infty > 0 \right]$$
    where $\mathbf{R}_T^{(B)}$ is the transfer function response matrix and $\mathbf{1}[\cdot]$ is the indicator function [S1, unofficial].
3.  Compute the color and opacity-logit residuals using the low-rank factors and local code:
    $$\mathbf{r}_i^c(T) = \lambda_c^R \tanh(\mathbf{A}_c^i \mathbf{z}_{i,T})$$
    $$r_i^\alpha(T) = q^\alpha(T) \lambda_\alpha^R (\mathbf{a}_\alpha^i)^\top \mathbf{z}_{i,T}$$
    The $\tanh$ function acts elementwise [S1, unofficial].
4.  Compute the lookup branch responses using global gains and the local code's lookup components $\mathbf{d}_i^c(T)$ and $d_i^\alpha(T)$:
    $$\mathbf{l}_i^c(T) = \mathbf{g}^c \odot \mathbf{d}_i^c(T)$$
    $$l_i^\alpha(T) = g^\alpha d_i^\alpha(T)$$
    where $\odot$ denotes componentwise multiplication [S1, unofficial].
5.  Combine lookup and residual branches to compute the intermediate TF-conditioned opacity:
    $$\bar{\alpha}_i(T) = \sigma\left(o_i + b_L \lambda_\alpha^L l_i^\alpha(T) + b_R r_i^\alpha(T)\right)$$
    where $\sigma$ is the sigmoid function [S1, unofficial].
6.  Compute the final color by adding the DC-SH offset to the base color:
    $$\mathbf{C}_i(T) = \mathbf{C}_i^{\text{base}} + \mathbf{e}_0 \left[ b_L \frac{\lambda_c^L}{C_0} (\mathbf{g}^c \odot \mathbf{d}_i^c(T)) + b_R \mathbf{r}_i^c(T) \right]^\top$$
    where the bracketed term is a row vector and $\mathbf{e}_0$ selects its first component [S1, unofficial].
7.  Apply the analytic visibility gate based on region flags:
    $$r_T(m) = v_{T_0}(m)[1 - v_T(m)]$$
    $$\eta_i(T) = \sum_{m,b} p_i(m,b)r_T(m)$$
    $$\gamma_i(T) = \mathbf{1}[\eta_i(T) < \tau]$$
    where $p_i(m,b)$ is the probability mass of Gaussian $i$ in region $m$ and band $b$, and $\tau$ is a threshold [S1, unofficial].
8.  Compute the final opacity by applying the visibility gate and view-dependent scaling:
    $$\alpha_i(\pi, T) = \gamma_i(T) \bar{\alpha}_i(T) s_i^{\text{view}}(\pi)$$
    where $s_i^{\text{view}}(\pi)$ is the shared N-DGS view gate [S1, unofficial].

**Parameters:**
*   $r$: Latent dimension, shared across primitives and TFs [S1, unofficial]. Typical values: Not given in the sources.
*   $\lambda_c^R, \lambda_\alpha^R > 0$: Fixed positive output scales for residual branches [S1, unofficial].
*   $\lambda_c^L, \lambda_\alpha^L > 0$: Fixed positive channel scales for lookup branches [S1, unofficial].
*   $b_L, b_R \in \{0, 1\}$: Enable lookup (L) and residual (R) branches. FactorSplat uses $(b_L, b_R) = (1, 1)$ [S1, unofficial].
*   $\tau = 1/2$: Threshold for visibility gate [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **RGB-only edits:** If the TF does not change the alpha channel, $q^\alpha(T) = 0$, which forces the opacity residual $r_i^\alpha(T)$ to zero and keeps opacity unchanged [S1, unofficial].
*   **Base Appearance Preservation:** Both lookup and residual offsets vanish at the base TF $T_0$, ensuring the proxy renders identically to the base appearance when $T=T_0$ [S1, unofficial].
*   **Inference Caching:** Conditioned SH coefficients and opacity are cached once per TF switch at inference time to avoid recomputation during camera motion [S1, unofficial].

## Subtopics

### Factorized Appearance Model
The Factorized Appearance Model is the broader framework that combines lookup and residual branches with global gains to compute final color and opacity [S1, unofficial]. It defines three variants based on the branch enable flags $(b_L, b_R)$: lookup $(1, 0)$, residual $(0, 1)$, and hybrid $(1, 1)$ [S1, unofficial]. FactorSplat uses the hybrid variant $(1, 1)$ [S1, unofficial]. The model ensures that both offsets vanish at $T_0$, preserving the shared base appearance [S1, unofficial]. At inference, conditioned SH and opacity are cached once per TF switch, allowing camera motion to use the unchanged N-DGS rasterizer [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Inference time is dominated by the N-DGS rasterizer, which remains unchanged from the base method [S1, unofficial]. The appearance response computation scales as $O(N \cdot r)$ per TF switch [S1, unofficial].
*   **Memory Complexity:** Additional memory per Gaussian is $O(r)$ for the color and opacity factors [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Allows appearance changes without retraining or refitting the Gaussian proxy [S1, unofficial].
*   **Limitations:** The quality of appearance changes is limited by the rank $r$ and the expressiveness of the local codes [S1, unofficial].
*   **When to Use:** When dynamic appearance control is required for a fixed geometric proxy [S1, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
Factorized Appearance Response was introduced in the FactorSplat paper [S1, unofficial]. It builds on the N-DGS framework and aims to provide appearance-controllable Gaussian proxies [S1, unofficial].

## Sources
[S1] FactorSplat: Appearance-Controllable Gaussian Proxies for Medical Volume Rendering, https://doi.org/10.48550/arxiv.2610.02382, fetched 2026-10-26 (unofficial)
