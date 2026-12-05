# FreeFix


## Overview
FreeFix is a fine-tuning-free method to improve the rendering quality of extrapolated views in 3D Gaussian Splatting (3DGS) by leveraging pretrained 2D image diffusion models (IDMs) [S1]. It solves the problem of artifacts in rendered RGBs and inconsistency across frames that arise when using Video Diffusion Models (VDMs) or naive 2D IDMs, avoiding the computational burden of temporal attention and the loss of per-pixel guidance due to 3D VAE down-sampling [S1]. It sets itself apart from siblings like [ViewExtrapolator](11917-mcmc-based-3dgs-sgld-for-3dgs.md) or [Difix3D+](11917-mcmc-based-3dgs-sgld-for-3dgs.md) by using a 2D–3D interleaved refinement strategy with per-pixel confidence masks derived from Fisher information, rather than relying on rendered opacity or warp masks which fail to identify artifact regions [S1].

## How it works
**Inputs and Outputs:**
- **Input:** An initial 3DGS model $G_{init}$ reconstructed from a sparse or partial training set $S_{train} = \{(V^t_j, I^t_j)\}$, and a continuous trajectory of $m$ extrapolated viewpoints $T_{ext} = \{V^e_0, V^e_1, ..., V^e_{m-1}\}$ [S1].
- **Output:** A refined 3DGS model $G_{refined}$ and a set of refined images for the extrapolated views [S1].

**Data Structures:**
- **3DGS Model $G$:** Contains $N$ Gaussians. Each Gaussian $i$ has position $\mu_i$, covariance $\Sigma_i = R_i S_i S_i^T R_i^T$ (where $R_i \in SO(3)$ and $S_i \in \mathbb{R}^{3 \times 3}$), opacity $\eta_i$, and color $c_i$ [S1].
- **Fixed Image Set $F_{i-1}$:** A set of previously refined images $\{(V^e_0, \tilde{I}^e_{0,f}), ..., (V^e_{i-1}, \tilde{I}^e_{i-1,f})\}$ [S1].
- **Affine Matrices:** For each generated view, two optimizable matrices $A_f \in \mathbb{R}^{3 \times 3}$ and $A_b \in \mathbb{R}^{3 \times 1}$ are maintained to correct color bias accumulation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def FreeFix(G_init, S_train, T_ext, gamma_c, beta):
    G = G_init
    F = []  # Fixed image set F_{i-1}
    for i, V_e in enumerate(T_ext):
        # 2D Refinement
        I_tilde = render(G, V_e)
        M_alpha = render_opacity(G, V_e)
        C_bar = compute_uncertainty(G, V_e)
        C_c = exp(-gamma_c * C_bar)
        M_c = render_certainty(G, V_e, C_c) * M_alpha
        M_c = resize_to_latent(M_c)
        x_r0 = encode(I_tilde)
        x_t = add_noise(x_r0)
        for t in range(T, 0, -1):
            x_t0 = x_t - sigma_t * F_theta(x_t, t)
            if is_early_stage(t):
                x_tg0 = M_c * x_r0 + (1 - M_c) * (beta * M_alpha * x_r0 + (1 - beta * M_alpha) * x_t0)
            else:
                x_tg0 = M_c * x_r0 + (1 - M_c) * x_t0
            x_t1 = ((sigma_t1 - sigma_t) / sigma_t) * x_t - (sigma_t1 / sigma_t) * x_tg0
            x_t = x_t1
        I_fixed = decode(x_0)
        F.append((V_e, I_fixed))
        # 3D Refinement
        optimize_G_and_affine(G, S_train, F, (V_e, I_fixed))
    return G
```

**Formulas:**
- **3DGS Rendering:** $\pi(V; G) = \sum_{i=1}^{N} \alpha_i c_i \prod_{j=1}^{i-1} (1 - \alpha_j)$, where $\alpha_i = \eta_i \exp[-\frac{1}{2} (p - \mu_i)^T \Sigma_i^{-1} (p - \mu_i)]$ [S1].
- **Uncertainty:** $\bar{C}_{V;G} = \nabla_G \pi(V; G)^T \nabla_G \pi(V; G)$ [S1].
- **Certainty:** $C^{c}_{V;G} = \exp[-\gamma_c \bar{C}_{V;G}]$ [S1].
- **Confidence Map:** $M^{c}_{V;G} = \pi(V; (G, C^{c}_{V;G})) \odot \pi(V; (G, \alpha))$ [S1].
- **Guided Prediction (Early Stage):** $x^{t,g}_0 = M_c \odot x^r_0 + (1 - M_c) \odot (\beta M_\alpha x^r_0 + (1 - \beta M_\alpha) x^t_0)$ [S1].
- **Guided Prediction (Later Stage):** $x^{t,g}_0 = M_c \odot x^r_0 + (1 - M_c) \odot x^t_0$ [S1].
- **Next Step Input:** $x_{t-1} = \frac{\sigma_{t-1} - \sigma_t}{\sigma_t} x_t - \frac{\sigma_{t-1}}{\sigma_t} x^{t,g}_0$ [S1].

**Parameters:**
- $\gamma_c$: Hyperparameter controlling sensitivity to artifacts in confidence map rendering. Range $[0, 1]$. Typical values: 0.001, 0.01, 0.1 [S1].
- $\beta$: Hyperparameter controlling the strength of overall guidance [S1].

**Pitfalls:**
- Using rendered opacity as guidance is ineffective because high-opacity regions can still contain severe artifacts [S1].
- Using uncertainty maps directly is numerically unstable ($[0, +\infty)$) and can be overwhelmed by low-opacity Gaussians with large uncertainties [S1].
- Direct application of IDMs without interleaved refinement causes blurriness and inconsistency, especially in low-confidence areas like sky/ground [S1].
- Color bias accumulation in generated views can lead to a blurry/over-gray effect if not corrected by affine matrices [S1].

## Operating characteristics
- **Time Complexity:** Quadratic in sequence length if using VDMs, but FreeFix uses IDMs which are linear per frame, though the interleaved 3D refinement adds optimization cost per view [S1].
- **Memory Complexity:** Requires storing the fixed image set $F_{i-1}$ and maintaining affine matrices for each generated view [S1].
- **Strengths:** Fine-tuning-free, preserves generalization, handles extrapolated views better than naive 2D DMs, avoids VDM computational burden [S1].
- **Limitations:** Relies on the quality of the initial 3DGS, iterative refinement is slower than single-pass methods [S1].
- **When to use:** When refining 3DGS from sparse/partial inputs for extrapolated views without access to fine-tuning resources or VDMs [S1].

## Background
FreeFix was introduced by Hongyu Zhou et al. from Zhejiang University, University of Maryland, and Huawei [S1]. It addresses the trade-off between generalization and fidelity in diffusion-based 3DGS refinement [S1]. The method was evaluated on LLFF, Mip-NeRF 360, and Waymo datasets [S1].

## Sources
[S1] FreeFix: Boosting 3D Gaussian Splatting via Fine-Tuning-Free Diffusion Models, https://doi.org/10.1109/3dv69130.2026.00109, fetched 2026-10-30
