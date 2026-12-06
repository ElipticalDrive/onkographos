# Feed-Forward Hierarchical Gaussian Diffusion

Also called: HiGDiff, Hierarchical Gaussian Diffusion

## Overview
HiGDiff is a feed-forward reconstruction method for extreme CT (sparse-view, limited-angle, low-photon) that predicts two explicit Gaussian banks (structure and detail) via a sequential diffusion hierarchy, rather than optimizing a single bank per scene [S1, unofficial]. It differs from single-bank Gaussian reconstruction by maintaining separate structure and detail primitives, and from dense voxel diffusion by operating on explicit Gaussian primitives with a structure-to-detail hierarchy [S1, unofficial].

## How it works
**Inputs:** Degraded projection measurements $Y$ [S1, unofficial].
**Outputs:** Two Gaussian banks $\mathcal{G}_s$ (structure) and $\mathcal{G}_d$ (detail), rendered into an attenuation field [S1, unofficial].

**Data Structures:**
*   **Physics Features ($F_{phy}$):** A feature pyramid encoded from $V_0$ and projection residuals [S1, unofficial].
*   **Anchors ($K$):** A set of landmark-free anatomical anchor points [S1, unofficial].
*   **Foreground Capacity Field ($F_{fg}$):** A continuous field predicting foreground density [S1, unofficial].
*   **Structure Bank ($\mathcal{G}_s$):** Set of $N_s$ Gaussians with attributes $\xi_{s,i} = (m_{s,i}, \Sigma_{s,i}, \dots)$ [S1, unofficial].
*   **Detail Bank ($\mathcal{G}_d$):** Set of $N_d$ Gaussians with attributes $\xi_{d,i} = (m_{d,i}, \Sigma_{d,i}, \dots)$ [S1, unofficial].
*   **Gaussian Renderer:** $\mathcal{G}_G(x; m, \Sigma) = \exp(-\frac{1}{2}(x-m)^\top \Sigma^{-1}(x-m))$ [S1, unofficial].
*   **Bank Rendering:** $\mathcal{R}_G(\mathcal{G}_b)(x) = \sum_{i=1}^{N_b} a_{b,i} \mathcal{G}_G(x; m_{b,i}, \Sigma_{b,i})$ [S1, unofficial].

**Parameters:**
*   Diffusion timesteps $t$ [S1, unofficial].
*   Noise schedule $\bar{\alpha}_{b,t}$ [S1, unofficial].
*   Weights $\lambda_{kp}, \lambda_{fg}, \lambda_b$ [S1, unofficial].
*   Scaling function $w(q) = 0.15 + 0.85q$ [S1, unofficial].

**Steps:**

1.  **Initialization:**
    a. Compute estimated photon count $I_r = I_0 \exp(-Y_r)$ for each ray $r$ [S1, unofficial].
    b. Compute normalized inverse-noise reliability $W_r$:
       $$W_r = \frac{\frac{\max(I_r, 1)}{M_r}}{\max_{l:M_l=1} \max(I_l, 1)}$$
       where $M_r \in \{0, 1\}$ indicates if ray $r$ is observed [S1, unofficial].
    c. Compute analytic initialization $V_0 = \text{FBP}_\Theta(Y)$ [S1, unofficial].
    d. Compute physics features $F_{phy} = E_{phy}(V_0, \text{UBP}_\Theta(W \bullet [Y - \text{Proj}_\Theta(V_0)]))$ [S1, unofficial].
    e. Predict anchors $K = E_{kp}(F_{phy})$ and foreground capacity field $F_{fg} = E_{fg}(F_{phy}, K)$ [S1, unofficial].
    f. Initialize structure and detail Gaussian banks $\mathcal{G}_{s,0}$ and $\mathcal{G}_{d,0}$ using $K$ and $F_{fg}$ [S1, unofficial].

2.  **Structure Gaussian Diffusion (Stage I):**
    For each reverse diffusion step $t$ from $T$ to 1:
    a. For each structure primitive $i$:
       i. Sample physics features at current center: $f_{s,i}^t = \text{Samp}(F_{phy}, m_{s,i}^t)$ [S1, unofficial].
       ii. Compute context: $c_{s,i}^t = w(q_{s,i}^t) M_s [z_{s,i}, f_{s,i}^t, \phi_s(g_{s,i,0})]$, where $M_s$ is a fusion MLP and $[\cdot]$ is concatenation [S1, unofficial].
       iii. Predict noise: $\hat{\epsilon}_{s,i}^t = D_s(\delta \xi_{s,i}^t, c_{s,i}^t, t)$, where $D_s$ is a permutation-equivariant set denoiser [S1, unofficial].
       iv. Update state (DDIM Inverse Step, $\eta=0$):
           $$\delta \xi_{s,i}^{t-1} = \frac{1}{\sqrt{\bar{\alpha}_{s,t}}} \left( \delta \xi_{s,i}^t - \sqrt{1 - \bar{\alpha}_{s,t}} \hat{\epsilon}_{s,i}^t \right)$$
           [S1, unofficial].
    b. Apply inverse standardization $\phi_s^{-1}$ and add correction to $\mathcal{G}_{s,0}$ [S1, unofficial].
    c. Apply center clipping and positive numerical floors to ensure valid Gaussian attributes (e.g., positive scales) [S1, unofficial].

3.  **Detail Gaussian Diffusion (Stage I):**
    Conditioned on the refined structure bank:
    a. For each detail primitive $i$:
       i. Compute stopped condition (residual target) based on structure bank rendering [S1, unofficial].
       ii. Predict noise $\hat{\epsilon}_{d,i}^t$ using denoiser $D_d$ [S1, unofficial].
       iii. Update state using similar DDIM inverse step [S1, unofficial].
    b. Apply inverse standardization $\phi_d^{-1}$, center clipping, and positive floors [S1, unofficial].

4.  **Refinement (Stage II):**
    a. Freeze Stage I modules [S1, unofficial].
    b. Train a refinement network to correct residual errors after dense voxelization [S1, unofficial].

5.  **Rendering:**
    Render the final structure and detail banks to form the reconstructed attenuation field [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_reliability(Y, I0, M):
    """Compute normalized inverse-noise reliability W and photon counts I_r."""
    I_r = [I0 * math.exp(-y) for y in Y]
    max_I_obs = max((max(I_l, 1.0) for l, m in enumerate(M) if m == 1), default=1.0)
    W = []
    for r, y in enumerate(Y):
        if M[r] == 0:
            W.append(0.0)
        else:
            W.append(max(I_r[r], 1.0) / (M[r] * max_I_obs))
    return W, I_r

def sample_features(F_phy, center):
    """Trilinear interpolation from 3D feature grid [G]."""
    return [0.0] * 64

def structure_diffusion_step(D_s, F_phy, G_s, t, alpha_bar, phi_s, M_s, w, xi_0):
    """One reverse step of structure Gaussian diffusion."""
    updated_bank = []
    for prim in G_s:
        f_s = sample_features(F_phy, prim.center)
        context = [prim.token, f_s, phi_s(prim.initial_attributes)]
        c_s = w(prim.quality) * M_s(context)
        eps_hat = D_s(prim.diffusion_state, c_s, t)
        sqrt_alpha = math.sqrt(alpha_bar)
        sqrt_one_minus_alpha = math.sqrt(1.0 - alpha_bar)
        delta_xi_next = (1.0 / sqrt_alpha) * (prim.diffusion_state - sqrt_one_minus_alpha * eps_hat)
        corrected = phi_s.inverse(delta_xi_next)
        final_attrs = [a + c for a, c in zip(xi_0, corrected)]
        final_attrs.center = [max(-1.0, min(1.0, v)) for v in final_attrs.center]
        final_attrs.scales = [max(1e-6, s) for s in final_attrs.scales]
        updated_bank.append(Primitive(center=final_attrs.center, attributes=final_attrs))
    return updated_bank

class Primitive:
    def __init__(self, center, attributes, token=None, quality=0.0, diffusion_state=None, initial_attributes=None):
        self.center = center
        self.attributes = attributes
        self.token = token
        self.quality = quality
        self.diffusion_state = diffusion_state
        self.initial_attributes = initial_attributes
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Handles extreme CT degradation (sparse, limited angle, low photon) effectively [S1, unofficial]. Explicit Gaussian representation allows for efficient rendering and manipulation [S1, unofficial]. Two-bank design separates global structure from local detail [S1, unofficial].
*   **Limitations:** Requires careful tuning of diffusion parameters and weights [S1, unofficial]. Initialization from physics features and anchors is critical [S1, unofficial].
*   **When to use:** Extreme CT reconstruction where traditional methods fail [S1, unofficial].
*   **When not to use:** Standard CT with sufficient projections and photon counts, where simpler methods may suffice [S1, unofficial].

## Background
HiGDiff was proposed by Wu et al. in 2025 [S1, unofficial]. It advances previous Gaussian reconstruction methods by introducing a hierarchical diffusion process over two explicit Gaussian banks [S1, unofficial]. It builds on the principles of feed-forward and generalizable prediction [15832-feed-forward-and-generalizable-prediction.md].

## Sources
[S1] Feed-Forward Hierarchical Gaussian Diffusion for Extreme CT Reconstruction, https://doi.org/10.48550/arxiv.2608.15343, fetched 2026-10-26 (unofficial)
