# Feed-Forward Hierarchical Gaussian Diffusion

Also called: HiGDiﬀ, Hierarchical Gaussian Diffusion

## Overview
HiGDiff is a feed-forward reconstruction method for extreme CT (sparse-view, limited-angle, low-photon) that uses two explicit Gaussian banks (structure and detail) initialized from anatomical cues and refined via a sequential structure-to-detail diffusion hierarchy [S1, unofficial]. It differs from single-bank Gaussian reconstruction by maintaining separate banks for global attenuation geometry and residual detail, and from dense voxel diffusion by operating on explicit Gaussian primitives with a sequential hierarchy [S1, unofficial].

## How it works
**Inputs:** Degraded projections $Y \in \mathbb{R}^N$ [S1, unofficial].
**Outputs:** Two Gaussian banks: Structure Bank $\mathcal{G}_s$ and Detail Bank $\mathcal{G}_d$, which are rendered into an attenuation field [S1, unofficial].

**Data Structures:**
*   **Physics Features ($F_{phy}$):** A feature pyramid predicted by $E_{phy}$ [S1, unofficial].
*   **Anchors ($K$):** A set of landmark-free anatomical anchor points predicted by $E_{kp}$ [S1, unofficial].
*   **Foreground Capacity Field ($F_{fg}$):** A continuous field predicted by $E_{fg}$, used to modulate initialization and attention [S1, unofficial].
*   **Gaussian Bank ($\mathcal{G}_b$):** A set of primitives indexed by $i$. Each primitive $i$ has attributes $\xi_{b,i} = [m_{b,i}, \Sigma_{b,i}, a_{b,i}]$ (mean, covariance, amplitude/opacity proxy) [S1, unofficial]. Positions $m$ are in normalized scanner coordinates $[-1, 1]^3$ [S1, unofficial].

**Parameters:**
*   Diffusion timesteps $t \in \{1, \dots, T\}$ [S1, unofficial].
*   Noise schedule parameters $\bar{\alpha}_{b,t}$ [S1, unofficial].
*   Weights $\lambda_{kp}, \lambda_{fg}, \lambda_b$ for loss terms [S1, unofficial].
*   Fusion MLP $M_s$ [S1, unofficial].
*   Denoisers $D_s, D_d$ [S1, unofficial].

**Steps:**

1.  **Initialization:**
    a. Compute estimated photon count $I_r = I_0 \exp(-Y_r)$ for each ray $r$ [S1, unofficial].
    b. Compute normalized inverse-noise reliability $W_r$:
       $$ W_r = \frac{\frac{\max(I_r, 1)}{M_r}}{\max_{l:M_l=1} \max(I_l, 1)} $$
       where $M_r \in \{0, 1\}$ indicates if ray $r$ is observed [S1, unofficial].
    c. Compute analytic initialization $V_0 = \text{FBP}_\Theta(Y)$ [S1, unofficial].
    d. Compute physics features $F_{phy} = E_{phy}(V_0, \text{UBP}_\Theta(W \bullet [Y - \text{Proj}_\Theta(V_0)]))$, where $\text{UBP}$ is unbackprojection and $\bullet$ is element-wise multiplication [S1, unofficial].
    e. Predict anchors $K = E_{kp}(F_{phy})$ [S1, unofficial].
    f. Predict foreground capacity field $F_{fg} = E_{fg}(F_{phy}, K)$ [S1, unofficial].
    g. Initialize Structure Bank $\mathcal{G}_{s,0}$ and Detail Bank $\mathcal{G}_{d,0}$ using $K$ and $F_{fg}$ [S1, unofficial].

2.  **Structure Gaussian Diffusion (Stage I):**
    For each reverse step $t$ from $T$ down to 1:
    a. For each structure primitive $i$:
       i. Sample physics features at current center: $f_{s,i}^t = \text{Samp}(F_{phy}, m_{s,i}^t)$ [S1, unofficial].
       ii. Compute context: $c_{s,i}^t = w(q_{s,i}^t) M_s [z_{s,i}, f_{s,i}^t, \phi_s(g_{s,i,0})]$, where $[ \cdot ]$ is concatenation, $z_{s,i}$ is an initial token, $g_{s,i,0}$ are initial Gaussian attributes, $\phi_s$ is a feature encoder, and $w(q) = 0.15 + 0.85q$ is a weight based on quaternion $q$ [S1, unofficial].
       iii. Predict noise: $\hat{\epsilon}_{s,i}^t = D_s(\delta \xi_{s,i}^t, c_{s,i}^t, t)$ [S1, unofficial].
    b. Update state using DDIM Inverse Step ($\eta=0$):
       $$ \delta \xi_{s,i}^{t-1} = \frac{1}{\sqrt{\bar{\alpha}_{s,t}}} \left( \delta \xi_{s,i}^t - \sqrt{1 - \bar{\alpha}_{s,t}} \hat{\epsilon}_{s,i}^t \right) $$ [S1, unofficial].
    c. Apply inverse standardization $\phi_s^{-1}$ and add correction to $\mathcal{G}_{s,0}$ [S1, unofficial].
    d. Apply center clipping and positive numerical floors to ensure valid Gaussian attributes (e.g., positive scales) [S1, unofficial].

3.  **Detail Gaussian Diffusion (Stage I):**
    Conditioned on the refined Structure Bank:
    a. Construct stopped conditions using the rendered structure bank [S1, unofficial].
    b. Refine Detail Bank $\mathcal{G}_{d}$ using denoiser $D_d$ in a similar diffusion process, using the structure bank's output as context [S1, unofficial].
    c. Apply inverse standardization $\phi_d^{-1}$, center clipping, and positive floors [S1, unofficial].

4.  **Rendering:**
    Render the attenuation field using the Gaussian renderer:
    $$ \mathcal{R}_G(\mathcal{G}_b)(x) = \sum_{i=1}^{N_b} a_{b,i} \mathcal{G}_G(x; m_{b,i}, \Sigma_{b,i}) $$
    where $\mathcal{G}_G(x; m, \Sigma) = \exp(-\frac{1}{2}(x-m)^\top \Sigma^{-1}(x-m))$ [S1, unofficial].

5.  **Refinement (Stage II):**
    Train a refinement network to correct residual errors after dense voxelization, freezing Stage I modules [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fbp(Y):
    # Filtered back-projection of projections Y [G]
    return Y  # Placeholder for geometry reconstruction [G]

def project(V0):
    # Forward projection of volume V0 [G]
    return V0  # Placeholder for ray casting [G]

def unbackproject(R):
    # Backprojection of residual R [G]
    return R  # Placeholder for backprojection [G]

def physics_encoder(V0, R):
    # Encodes volume and backprojected residual into physics features [S1, unofficial]
    return V0 + R  # Simplified fusion [G]

def anchor_predictor(F_phy):
    # Predicts anatomical anchor points K from physics features [S1, unofficial]
    return F_phy  # Simplified prediction [G]

def capacity_field_predictor(F_phy, K):
    # Predicts foreground capacity field F_fg [S1, unofficial]
    return F_phy  # Simplified prediction [G]

def init_structure_bank(K, F_fg):
    # Initializes structure bank from anchors and capacity field [S1, unofficial]
    return [{'mean': k, 'cov': 1.0, 'amp': 1.0, 'token': 0.0, 'rot': 1.0} for k in K]

def init_detail_bank(K, F_fg):
    # Initializes detail bank [S1, unofficial]
    return [{'mean': k, 'cov': 1.0, 'amp': 1.0, 'token': 0.0, 'rot': 1.0} for k in K]

def init_noise(G, t):
    # Adds diffusion noise to initialization [S1, unofficial]
    return [g['mean'] + math.sqrt(1 - get_alpha_bar(t)) * 1.0 for g in G]

def sample_features(F_phy, m):
    # Samples physics features at center m [S1, unofficial]
    return F_phy  # Simplified sampling [G]

def fusion_mlp(z, f, g):
    # MLP fusion of token, features, and attributes [S1, unofficial]
    return z + f + g  # Simplified concatenation/fusion [G]

def feature_encoder(g):
    # Encodes initial Gaussian attributes [S1, unofficial]
    return g  # Simplified encoding [G]

def denoiser_s(delta_xi, c, t):
    # Structure denoiser predicts noise [S1, unofficial]
    return delta_xi  # Simplified prediction [G]

def get_alpha_bar(t):
    # Returns cumulative noise schedule value [S1, unofficial]
    return 1.0 - t / 1000.0  # Standard cosine schedule [G]

def inverse_standardize(G, delta_xi, bank_type):
    # Applies inverse standardization phi^{-1} [S1, unofficial]
    for i in range(len(G)):
        G[i]['mean'] = G[i]['mean'] + delta_xi[i]
    return G

def detail_diffusion(G_d, G_s, F_phy, T):
    # Runs detail diffusion conditioned on structure bank [S1, unofficial]
    # Similar loop to structure diffusion, using G_s as context [S1, unofficial]
    return G_d  # Simplified detail refinement [G]

def render_gaussians(G):
    # Renders Gaussian bank to attenuation field [S1, unofficial]
    # Sum of Gaussian functions: exp(-0.5 * (x-m)^T Sigma^{-1} (x-m)) [S1, unofficial]
    return sum(g['amp'] * math.exp(-0.5 * (x - g['mean'])**2 / g['cov']) for x in range(10))  # Simplified 1D render [G]

def higdiff_inference(Y, I0, T):
    I_r = [I0 * math.exp(-y) for y in Y]
    M_r = [1.0 if math.isfinite(y) else 0.0 for y in Y]
    max_I_observed = max([I_r[r] for r in range(len(Y)) if M_r[r] == 1.0]) if any(M_r) else 1.0
    W_r = [max(I_r[r], 1.0) / M_r[r] / max_I_observed for r in range(len(Y))]

    V0 = fbp(Y)
    Proj_V0 = project(V0)
    Residual = [Y[r] - Proj_V0[r] for r in range(len(Y))]
    F_phy = physics_encoder(V0, unbackproject([W_r[r] * Residual[r] for r in range(len(Y))]))

    K = anchor_predictor(F_phy)
    F_fg = capacity_field_predictor(F_phy, K)

    G_s_0 = init_structure_bank(K, F_fg)
    G_d_0 = init_detail_bank(K, F_fg)

    delta_xi_s = init_noise(G_s_0, T)
    for t in range(T, 0, -1):
        for i in range(len(G_s_0)):
            m_s_t = G_s_0[i]['mean']
            f_s_t = sample_features(F_phy, m_s_t)
            q_s_t = G_s_0[i]['rot']
            w_q = 0.15 + 0.85 * q_s_t
            z_s = G_s_0[i]['token']
            g_s_0 = G_s_0[i]['amp']
            c_s_t = w_q * fusion_mlp(z_s, f_s_t, feature_encoder(g_s_0))

            eps_hat_s = denoiser_s(delta_xi_s[i], c_s_t, t)
            alpha_bar_t = get_alpha_bar(t)
            delta_xi_s[i] = (delta_xi_s[i] - math.sqrt(1 - alpha_bar_t) * eps_hat_s) / math.sqrt(alpha_bar_t)

        G_s_0 = inverse_standardize(G_s_0, delta_xi_s, 's')
        for i in range(len(G_s_0)):
            G_s_0[i]['mean'] = max(-1.0, min(1.0, G_s_0[i]['mean']))
            G_s_0[i]['cov'] = max(1e-6, G_s_0[i]['cov'])

    G_d_0 = detail_diffusion(G_d_0, G_s_0, F_phy, T)

    Att_s = render_gaussians(G_s_0)
    Att_d = render_gaussians(G_d_0)
    return Att_s + Att_d
```

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Designed for extreme CT conditions (sparse-view, limited-angle, low photon counts) [S1, unofficial].
*   **Strengths:** Explicit Gaussian representation allows for efficient rendering; two-bank design separates global structure from fine detail; feed-forward nature enables fast inference [S1, unofficial].
*   **Limitations:** Two-stage training process and dual-bank architecture increase implementation complexity [S1, unofficial].

## Background
HiGDiff is a feed-forward reconstruction method for extreme CT introduced in a 2026 preprint [S1, unofficial]. It builds on prior work in Gaussian reconstruction (Wu et al., 2025) and medical image adaptation (Yang et al., 2026b), integrating explicit Gaussian representation, spatially selective capacity allocation, and a feed-forward structure-to-detail diffusion hierarchy [S1, unofficial].

## Sources
[S1] Feed-Forward Hierarchical Gaussian Diffusion for Extreme CT Reconstruction, https://doi.org/10.48550/arxiv.2608.15343, fetched 2026-10-26 (unofficial)
