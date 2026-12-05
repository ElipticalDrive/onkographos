# PSCD-GS (Perception-Structure Collaborative Densification)
Also called: Role-Aware Perception-Structure Collaborative Densification

## Overview
PSCD-GS is a densification strategy for 3D Gaussian Splatting that replaces single-score heuristics with a continuous perception–structure role representation to guide candidate selection, operation choice (clone vs. split), and split placement [S1, unofficial]. It augments the baseline 3DGS gradient and scale criteria with complementary perceptual (texture/appearance) and structural (boundary/geometry) evidence, retaining their overlapping responses rather than forcing a binary decision [S1, unofficial].

## How it works
**Inputs:** Training views $\{I_v\}$, current Gaussian set $G_k = \{g_i\}_{i=1}^N$ at densification event $k$, and rendered depth $Z_{kv}$ for each view $v$.
**Outputs:** Updated Gaussian set $G_{k+1}$ with new primitives added via cloning or splitting.

**Data Structures:**
*   **Gaussian $g_i$:** Center $\mu_i$, covariance $\Sigma_i$ (or scale $s_i$, rotation $q_i$), opacity $\alpha_i$, spherical harmonic coefficients.
*   **Evidence Maps:** Perceptual magnitude $A_v$, Structural magnitude $B_{kv}$, Structural tensor $R_{vB,k}$.
*   **Gaussian Scores:** Calibrated perceptual score $P_i$, structural score $Q_i$, role vector $[\rho^P_i, \rho^Q_i, \rho^{PQ}_i, \rho^0_i]$.

**Parameters:**
*   $\tau_g$: Gradient threshold for densification eligibility.
*   $\tau_s$: Scene-scale-dependent threshold for cloning vs. splitting.
*   $\lambda_e, \lambda_d$: Structural mixture weights ($\lambda_e + \lambda_d = 1$).
*   $m_{min}$: Floor value for cross-view reliability ($>0$).
*   $\tau_z$: Max allowable depth discrepancy for valid reprojection.
*   $\sigma_z, \sigma_h$: Dispersion scales for depth and structural difference.
*   $\tau_C$: Visibility weight normalization threshold.
*   $K_{vis}$: View support threshold.
*   $\sigma_X$: Dispersion scale for evidence aggregation.
*   $\beta_q$: EMA decay for quantile updates.
*   $\epsilon_{cal}$: Epsilon for calibration stability.
*   $a^P, a^Q, \tau_P, \tau_Q$: Sigmoid slope and threshold parameters for role mapping.
*   $L$: Set of selected VGG-16 layers.
*   $\beta_l$: Layer weights.

**Steps:**

1.  **Baseline Eligibility Check:**
    Compute average positional gradient magnitude $\bar{g}_i$ and max scale $s_{max,i}$ for each visible Gaussian $g_i$ [S1, unofficial].
    $$ \bar{g}_i = \frac{1}{|T_i| + \epsilon} \sum_{t \in T_i} \left\| \frac{\partial L_t}{\partial \mu_i^{2D}} \right\|^2 $$
    $$ s_{max,i} = \|s_i\|_\infty $$
    where $T_i$ is the set of steps where $g_i$ is visible. If $\bar{g}_i < \tau_g$, skip densification for $g_i$ [S1, unofficial].

2.  **Construct Perceptual Evidence ($A_v$):**
    For each training view $I_v$, extract features from a frozen ImageNet-pretrained VGG-16 network [S1, unofficial]. Compute spatial variation of channel-normalized feature maps $\phi_{l,c}$ for selected layers $l \in L$ [S1, unofficial].
    $$ R_{vA}(u) = RNorm_{\Omega_v} \left( \frac{\sum_{l \in L} \beta_l U_{pl} \left[ \sum_c (\nabla \phi_{l,c}(I_v))^2 \right]}{\sum_{l \in L} \beta_l U_{pl} \left[ \sum_c \nabla \phi_{l,c}(I_v) \nabla \phi_{l,c}(I_v)^T \right]} \right) $$
    $A_v = R_{vA}$ [S1, unofficial]. $RNorm_{\Omega_v}$ clips at fixed lower/upper quantiles and linearly maps to $[0,1]$ [S1, unofficial].

3.  **Construct Structural Evidence ($B_{kv}$):**
    Compute single-view luminance gradient $E_v$ and log-depth gradient $D_{kv}$ [S1, unofficial].
    $$ E_v = RNorm_{\Omega_v}(\|\nabla Y_v\|_2) $$
    $$ D_{kv} = RNorm_{\Omega_v}(\|\nabla \log(Z_{kv} + \epsilon_z)\|_2) $$
    Combine into single-view structural response $H_{kv}$:
    $$ H_{kv} = \lambda_e E_v + \lambda_d D_{kv} $$
    Compute cross-view reliability $M_{kv}$ by back-projecting pixels $u$ from view $v$ using $Z_{kv}$ to neighbor $v'$, yielding $u'$ and transferred depth $z_{v \to v'}$ [S1, unofficial].
    $$ \Delta z_{vv'}(u) = \frac{Z_{kv}(u') - z_{v \to v'}}{\max(Z_{kv}(u'), z_{v \to v'}, \epsilon_z)} $$
    $$ a_{vv'}(u) = \chi_{vv'}(u) \exp\left(-\frac{\Delta z_{vv'}(u)}{\sigma_z}\right) \exp\left(-\frac{\|H_{kv}(u) - H_{kv'}(u')\|}{\sigma_h}\right) $$
    $\chi_{vv'}(u)=1$ if reprojection is inside neighbor image, depths valid, and $\Delta z_{vv'}(u) < \tau_z$; else 0 [S1, unofficial].
    $$ M_{kv}(u) = \frac{\sum_{v' \in N(v)} a_{vv'}(u)}{\sum_{v' \in N(v)} \chi_{vv'}(u) + \epsilon} $$
    If no valid correspondence, $M_{kv}(u)=0$ [S1, unofficial].
    Final structural magnitude:
    $$ B_{kv} = RNorm_{\Omega_v}(H_{kv}[m_{min} + (1 - m_{min})M_{kv}]) $$
    Compute structural tensor $R_{vB,k}$ using normalized gradient vectors $g_{vE}, g_{vD,k}$:
    $$ R_{vB,k}(u) = [m_{min} + (1 - m_{min})M_{kv}(u)] (\lambda_e g_{vE}(u)g_{vE}(u)^T + \lambda_d g_{vD,k}(u)g_{vD,k}(u)^T) $$
    [S1, unofficial].

4.  **Transfer Evidence to Gaussians:**
    For each visible Gaussian $g_i$, aggregate evidence from contributing pixels using alpha-compositing weights $\omega_{iv}$ [S1, unofficial].
    Compute view support $\nu_{iv}$ and dispersion $V_{iv}$:
    $$ \nu_{iv} = \min\left(1, \frac{C_{v,i}}{\tau_C}\right) \nu_{iv} $$
    $$ \omega_{iv} = \frac{\alpha_{iv}}{\sum_{v'} \alpha_{iv'} + \epsilon} $$
    $$ V_{i}^X = \sum_v \omega_{iv} (x_{v,i}^X - \mu_i^X)^2 $$
    $$ \mu_i^X = \sum_v \omega_{iv} x_{v,i}^X $$
    where $X \in \{A, B\}$ [S1, unofficial].
    Compute raw evidence score $I_{ei}^X$:
    $$ I_{ei}^X = \min\left(1, \frac{\sum_v \nu_{iv}}{K_{vis}} \exp\left(-\frac{V_i^X}{2(\sigma_X + \epsilon)}\right)\right) \mu_i^X $$
    If no reliable view, $I_{ei}^X = 0$ [S1, unofficial].

5.  **Calibrate Scores:**
    Update quantiles $q_{p,k}^X$ using EMA:
    $$ q_{p,k}^X = \beta_q q_{p,k-1}^X + (1-\beta_q) \text{Quantile}_p(\{I_{ei}^X\}_{i \in G_k}) $$
    Calibrate to $[0,1]$:
    $$ C_{alk}^X(x) = \text{clip}\left(\frac{x - q_{low,k}^X}{q_{high,k}^X - q_{low,k}^X + \epsilon_{cal}}, 0, 1\right) $$
    $$ P_i = C_{alk}^A(I_{ei}^A), \quad Q_i = C_{alk}^B(I_{ei}^B) $$
    If quantile span collapses, retain previous range; if no valid range, set branch to 0 [S1, unofficial].

6.  **Compute Continuous Roles:**
    Map scores to memberships:
    $$ m_i^P = \sigma[a^P(P_i - \tau_P)], \quad m_i^Q = \sigma[a^Q(Q_i - \tau_Q)] $$
    Role vector:
    $$ \rho_i^{PQ} = m_i^P m_i^Q \quad (\text{co-dominant}) $$
    $$ \rho_i^P = (1-m_i^Q)m_i^P \quad (\text{perception-dominant}) $$
    $$ \rho_i^Q = m_i^Q(1-m_i^P) \quad (\text{structure-dominant}) $$
    $$ \rho_i^0 = (1-m_i^P)(1-m_i^Q) \quad (\text{low-response}) $$
    [S1, unofficial].

7.  **Densification Decision:**
    Use roles to condition candidate selection, operation, and placement [S1, unofficial].
    *   **Candidate Selection:** Gaussians with high $\bar{g}_i$ and non-zero $\rho_i^{PQ}, \rho_i^P, \rho_i^Q$ are candidates.
    *   **Operation Selection:**
        *   If $s_{max,i} < \tau_s$: Clone.
        *   If $s_{max,i} \ge \tau_s$: Split.
        *   Roles influence priority: Co-dominant may prioritize balanced refinement; perception-dominant may favor cloning to capture texture; structure-dominant may favor splitting to resolve boundaries [S1, unofficial].
    *   **Split Placement:**
        *   Clone: Duplicate at $\mu_i$.
        *   Split: Sample children from covariance support. Use direction from $R_{vB,k}$ (for structure) or gradient of $A_v$ (for perception) to orient split axes or displace children [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def pscd_gs_densify(G_k, training_views, Z_kv, params):
    """
    G_k: List of Gaussian objects with attributes: mu, s, alpha, visible_steps
    training_views: List of dicts with 'image', 'depth', 'camera'
    Z_kv: Dict mapping (view_idx, step) to depth map
    params: Dictionary of hyperparameters
    """
    G_new = []
    G_remove = []
    
    # 1. Baseline Eligibility
    eligible_gaussians = []
    for g in G_k:
        if not g.visible_steps:
            continue
        grad_mag = compute_avg_gradient_magnitude(g, training_views, params)
        max_scale = np.max(g.s)
        if grad_mag >= params['tau_g']:
            eligible_gaussians.append((g, grad_mag, max_scale))
            
    if not eligible_gaussians:
        return G_k, []

    # 2. Construct Evidence Maps
    perceptual_maps = {}
    structural_maps = {}
    structural_tensors = {}
    
    for v_idx, view in enumerate(training_views):
        # Perceptual
        A_v = compute_perceptual_evidence(view['image'], params['vgg_layers'], params['beta_l'])
        perceptual_maps[v_idx] = A_v
        
        # Structural
        Z_v = Z_kv[(v_idx, 0)] # Current depth
        E_v = compute_luminance_gradient(view['image'])
        D_v = compute_log_depth_gradient(Z_v)
        H_v = params['lambda_e'] * E_v + params['lambda_d'] * D_v
        
        # Cross-view reliability
        M_v = compute_cross_view_reliability(Z_v, H_v, training_views, params)
        
        B_v = robust_normalize(H_v * (params['m_min'] + (1 - params['m_min']) * M_v))
        structural_maps[v_idx] = B_v
        
        # Tensor
        g_E = normalize_gradient(E_v)
        g_D = normalize_gradient(D_v)
        R_v = (params['m_min'] + (1 - params['m_min']) * M_v) * \
              (params['lambda_e'] * np.outer(g_E, g_E) + params['lambda_d'] * np.outer(g_D, g_D))
        structural_tensors[v_idx] = R_v

    # 3. Transfer to Gaussians & Calibrate
    raw_scores_A = []
    raw_scores_B = []
    
    for g in G_k:
        if not g.visible_steps:
            raw_scores_A.append(0.0)
            raw_scores_B.append(0.0)
            continue
            
        # Aggregate evidence using alpha-compositing weights
        score_A, score_B = 0.0, 0.0
        for v_idx in g.visible_steps:
            # Get projected pixel coordinates and alpha contribution
            pixels, weights = project_gaussian_to_view(g, training_views[v_idx], Z_kv)
            
            # Compute view support and dispersion
            # Simplified: assume we have precomputed nu_iv and V_i
            # In practice, this involves iterating over contributing pixels
            nu_iv = min(1.0, weights.sum() / params['tau_C'])
            V_A = compute_dispersion(pixels, weights, g.mu, 'A')
            V_B = compute_dispersion(pixels, weights, g.mu, 'B')
            
            mu_A = weighted_mean(pixels, weights, 'A')
            mu_B = weighted_mean(pixels, weights, 'B')
            
            # Raw score
            exp_term_A = np.exp(-V_A / (2 * (params['sigma_X'] + 1e-6)))
            exp_term_B = np.exp(-V_B / (2 * (params['sigma_X'] + 1e-6)))
            
            view_support_A = min(1.0, nu_iv / params['K_vis'])
            view_support_B = min(1.0, nu_iv / params['K_vis'])
            
            score_A += view_support_A * exp_term_A * mu_A
            score_B += view_support_B * exp_term_B * mu_B
            
        raw_scores_A.append(score_A)
        raw_scores_B.append(score_B)

    # Calibrate
    q_low_A, q_high_A = compute_quantiles(raw_scores_A, params['beta_q'])
    q_low_B, q_high_B = compute_quantiles(raw_scores_B, params['beta_q'])
    
    P = [calibrate_score(s, q_low_A, q_high_A, params['epsilon_cal']) for s in raw_scores_A]
    Q = [calibrate_score(s, q_low_B, q_high_B, params['epsilon_cal']) for s in raw_scores_B]

    # 4. Compute Roles
    roles = []
    for p, q in zip(P, Q):
        m_P = sigmoid(params['a_P'] * (p - params['tau_P']))
        m_Q = sigmoid(params['a_Q'] * (q - params['tau_Q']))
        rho_PQ = m_P * m_Q
        rho_P = (1 - m_Q) * m_P
        rho_Q = m_Q * (1 - m_P)
        rho_0 = (1 - m_P) * (1 - m_Q)
        roles.append([rho_PQ, rho_P, rho_Q, rho_0])

    # 5. Densification
    for idx, (g, grad_mag, max_scale) in enumerate(eligible_gaussians):
        role = roles[idx]
        
        # Determine operation based on scale and role
        # Note: Specific role-conditioned utilities are not fully detailed in source,
        # so we use baseline scale threshold with role-based priority
        if max_scale < params['tau_s']:
            # Clone
            new_g = clone_gaussian(g, role)
            G_new.append(new_g)
        else:
            # Split
            new_gs = split_gaussian(g, role, structural_tensors)
            G_new.extend(new_gs)
            
        G_remove.append(g)

    # Remove old and add new
    G_final = [g for g in G_k if g not in G_remove]
    G_final.extend(G_new)
    
    return G_final, G_remove

def compute_perceptual_evidence(image, vgg_layers, beta_l):
    # Extract VGG features, compute gradient magnitude, resize, normalize
    pass

def compute_cross_view_reliability(Z_v, H_v, views, params):
    # Back-project, reproject, check depth consistency, compute M_v
    pass

def clone_gaussian(g, role):
    # Duplicate g, maybe adjust opacity/SH based on role
    pass

def split_gaussian(g, role, structural_tensors):
    # Sample children from covariance, orient using structural tensor if structure-dominant
    pass
```

## Operating characteristics
*   **Time Complexity:** Adds overhead per densification event for VGG-16 feature extraction, cross-view reprojection, and evidence aggregation. VGG-16 is frozen and can be batched. Cross-view reliability requires $O(N_v \cdot N_p)$ operations where $N_v$ is views and $N_p$ is pixels.
*   **Memory Complexity:** Stores perceptual and structural maps per view, plus tensors. Increases memory usage compared to baseline 3DGS.
*   **Strengths:** Captures texture-rich regions (perception) and geometric boundaries (structure) separately, avoiding over-densification in smooth textured areas or under-densification in thin structures.
*   **Limitations:** Computationally expensive due to VGG-16 and cross-view processing. Requires careful tuning of calibration parameters ($\beta_q, \epsilon_{cal}$) to avoid instability.
*   **When to use:** Scenes with complex textures and fine geometric details where single-score methods fail.
*   **When not to use:** Real-time applications with strict latency constraints or limited memory.

## Background
PSCD-GS was introduced to address limitations in 3DGS adaptive density control, which relies solely on positional gradients and scale [S1, unofficial]. It extends the method by incorporating perceptual and structural cues, inspired by the observation that these cues describe different scene properties [S1, unofficial]. The method was proposed in "PSCD-GS: Role-Aware Perception-Structure Collaborative Densification for 3D Gaussian Splatting" [S1, unofficial].

## Sources
[S1] PSCD-GS: Role-Aware Perception-Structure Collaborative Densification for 3D Gaussian Splatting, https://doi.org/10.21203/rs.3.rs-10466466/v1, fetched 2026-10-26 (unofficial)
