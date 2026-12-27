# PSCD-GS (Perception-Structure Collaborative Densification)

## Overview
PSCD-GS is a densification strategy for 3D Gaussian Splatting that replaces single-score heuristics with a continuous perception–structure role representation to guide densification, cloning/splitting selection, and split placement [S1, unofficial]. It augments the baseline 3DGS gradient and scale criteria with complementary perceptual (texture/appearance) and structural (boundary/geometry) cues, allowing the method to distinguish between regions that require appearance refinement versus geometric reconstruction [S1, unofficial].

## How it works
**Inputs:** Training views (images $I_v$ and depths $Z_{kv}$), current Gaussian set $G_k$, and camera poses [S1, unofficial].
**Outputs:** Updated Gaussian set $G_{k+1}$ with new primitives created via cloning or splitting [S1, unofficial].

**Data Structures:**
*   **Gaussian Primitive $g_i$:** Contains center $\mu_i$, covariance $\Sigma_i$, opacity $\alpha_i$, spherical harmonic coefficients, and auxiliary fields for evidence scores ($P_i, Q_i$) and role memberships ($\rho^P_i, \rho^Q_i, \rho^{PQ}_i, \rho^{low}_i$) [S1, unofficial].
*   **Evidence Maps:** Perceptual magnitude map $A_v$ and Structural magnitude map $B_{kv}$, aligned to image resolution [S1, unofficial].
*   **Calibration State:** Exponential moving average quantiles $q^P_{k}, q^Q_{k}$ for perceptual and structural scores [S1, unofficial].

**Parameters:**
*   $\tau_g$: Gradient threshold for densification eligibility [S1, unofficial].
*   $\tau_s$: Scene-scale-dependent threshold for cloning vs. splitting [S1, unofficial].
*   $\lambda_e, \lambda_d$: Structural mixture weights ($\lambda_e + \lambda_d = 1$) [S1, unofficial].
*   $\beta_q$: EMA decay factor for quantile updates [S1, unofficial].
*   $\epsilon_{cal}$: Epsilon for calibration stability [S1, unofficial].
*   $\tau_C$: Threshold for visibility weight normalization [S1, unofficial].
*   $K_{vis}$: View support threshold [S1, unofficial].
*   $\sigma_X$: Dispersion scale parameter [S1, unofficial].
*   $m_{min}$: Floor value for cross-view reliability to prevent removal of thin structures [S1, unofficial].
*   $\tau_z$: Depth discrepancy threshold for valid reprojection [S1, unofficial].
*   $\sigma_z, \sigma_h$: Dispersion scales for depth and structural difference in correspondence weighting [S1, unofficial].
*   $L$: Set of selected VGG-16 layers [S1, unofficial].
*   $\beta_l$: Layer weight for perceptual features [S1, unofficial].

**Steps:**

1.  **Construct Perceptual Evidence ($A_v$):**
    For each training view $v$, extract features from a frozen ImageNet-pretrained VGG-16 network [S1, unofficial]. Compute the spatial variation of channel-normalized feature maps $\phi_{l,c}$ for selected layers $l \in L$ [S1, unofficial]. The perceptual response $R^A_v(u)$ is computed as:
    $$ R^A_v(u) = R_{Norm\Omega_v} \left( \frac{\sum_{l \in L} \beta_l U_{pl} \left[ \sum_c (\nabla \phi_{l,c}(I_v))^2 \right]}{\sum_{l \in L} \beta_l U_{pl} \left[ \sum_c \nabla \phi_{l,c}(I_v) \nabla \phi_{l,c}(I_v)^T \right]} \right) $$
    where $U_{pl}$ is spatial resizing to the evidence resolution, and $R_{Norm\Omega_v}$ is robust image-space normalization (clipping at fixed lower/upper quantiles within view $v$ and linearly mapping to $[0, 1]$) [S1, unofficial].

2.  **Construct Structural Evidence ($B_{kv}$):**
    Compute single-view luminance gradient $E_v$ and log-depth gradient $D_{kv}$:
    $$ E_v = R_{Norm\Omega_v}(\|\nabla Y_v\|_2), \quad D_{kv} = R_{Norm\Omega_v}(\|\nabla \log(Z_{kv} + \epsilon_z)\|_2) $$
    Combine them into a raw structural response $H_{kv}$:
    $$ H_{kv} = \lambda_e E_v + \lambda_d D_{kv} $$
    Compute cross-view reliability $M_{kv}(u)$ by back-projecting pixel $u$ from view $v$ using depth $Z_{kv}$ to neighbor $v'$, yielding $u'$ and transferred depth $z_{v \to v'}$ [S1, unofficial]. Calculate depth discrepancy $\Delta z_{v v'}(u)$ and structural difference $\Delta H_{v v'}(u)$ [S1, unofficial]. The weight $a_{v v'}(u)$ is:
    $$ a_{v v'}(u) = \chi_{v v'}(u) \exp\left(-\frac{\Delta z_{v v'}(u)}{\sigma_z}\right) \exp\left(-\frac{\|H_{kv}(u) - H_{kv'}(u')\|}{\sigma_h}\right) $$
    where $\chi_{v v'}(u)$ is 1 if reprojection is inside neighbor image, depths are valid, and $\Delta z < \tau_z$, else 0 [S1, unofficial]. The reliability map is:
    $$ M_{kv}(u) = \frac{\sum_{v' \in N(v)} a_{v v'}(u)}{\sum_{v' \in N(v)} \chi_{v v'}(u) + \epsilon} $$
    If no valid correspondence exists, $M_{kv}(u) = 0$ [S1, unofficial]. The final structural magnitude is:
    $$ B_{kv} = R_{Norm\Omega_v}(H_{kv}[m_{min} + (1 - m_{min})M_{kv}]) $$
    The structural direction tensor $R^B_{v,k}(u)$ is also stored for split placement:
    $$ R^B_{v,k}(u) = [m_{min} + (1 - m_{min})M_{kv}(u)] (\lambda_e g^v_E g^v_E^T + \lambda_d g^v_{D,k} g^v_{D,k}^T) $$
    where $g^v_E, g^v_{D,k}$ are normalized gradient vectors [S1, unofficial].

3.  **Transfer Evidence to Gaussians:**
    For each Gaussian $g_i$ visible in training views, compute raw perceptual evidence $I^A_i$ and structural evidence $I^B_i$ by aggregating the corresponding pixel values in $A_v$ and $B_{kv}$ weighted by the Gaussian's alpha-compositing contribution [S1, unofficial].
    For structural evidence, also compute view support $\nu_i$ and dispersion $V_i$ across views:
    $$ \nu_i = \sum_v \min\left(1, \frac{\omega_{iv}}{\tau_C}\right) \nu_{iv} $$
    $$ \mu^X_i = \frac{\sum_v \omega_{iv} x^X_{i,v}}{\sum_v \omega_{iv}}, \quad V_i = \frac{\sum_v \omega_{iv} (x^X_{i,v} - \mu^X_i)^2}{\sum_v \omega_{iv}} $$
    where $\omega_{iv}$ is the normalized view support weight [S1, unofficial]. The final raw evidence is:
    $$ I^X_i = \min\left(1, \frac{\nu_i}{K_{vis}}\right) \exp\left(-\frac{V_i}{2(\sigma_X + \epsilon)}\right) \mu^X_i $$
    If a Gaussian has no reliable view, its raw evidence is set to zero [S1, unofficial].

4.  **Calibrate Scores:**
    Update exponential moving average quantiles for perceptual ($q^P$) and structural ($q^Q$) scores:
    $$ q^X_{k} = \beta_q q^X_{k-1} + (1 - \beta_q) \text{Quantile}_X \{ I^X_i \}_{i \in G_k} $$
    Calibrate raw scores $I^X_i$ to $[0, 1]$:
    $$ C^X_k(x) = \text{clip}\left(\frac{x - q^X_{low,k}}{q^X_{high,k} - q^X_{low,k} + \epsilon_{cal}}, 0, 1\right) $$
    $$ P_i = C^P_k(I^A_i), \quad Q_i = C^Q_k(I^B_i) $$
    If the quantile span collapses, retain the previous valid range; if no valid range exists, set the branch to zero [S1, unofficial].

5.  **Compute Continuous Roles:**
    Map calibrated scores $P_i, Q_i$ to memberships using sigmoid functions with parameters $a^P, a^Q, \tau^P, \tau^Q$:
    $$ m^P_i = \sigma[a^P(P_i - \tau^P)], \quad m^Q_i = \sigma[a^Q(Q_i - \tau^Q)] $$
    The four continuous roles are:
    $$ \rho^{PQ}_i = m^P_i m^Q_i \quad (\text{Co-dominant}) $$
    $$ \rho^P_i = (1 - m^Q_i) m^P_i \quad (\text{Perception-dominant}) $$
    $$ \rho^Q_i = m^Q_i (1 - m^P_i) \quad (\text{Structure-dominant}) $$
    $$ \rho^{low}_i = (1 - m^P_i)(1 - m^Q_i) \quad (\text{Low-response}) $$

6.  **Densification Decision:**
    Compute average gradient magnitude $\bar{g}_i$ and max scale $s_{max}$ as in baseline 3DGS [S1, unofficial]. A Gaussian is eligible for densification if $\bar{g}_i > \tau_g$ [S1, unofficial].
    The role vector conditions the priority. Co-dominant and perception/structure-dominant Gaussians are prioritized over low-response ones [S1, unofficial].

7.  **Operation Selection (Clone vs. Split):**
    If eligible, use $s_{max}$ and the role vector to decide:
    *   **Cloning:** Used for small Gaussians ($s_{max} < \tau_s$) in regions needing more density (e.g., high perceptual or structural response) [S1, unofficial]. Cloning duplicates the primitive at the same center [S1, unofficial].
    *   **Splitting:** Used for large Gaussians ($s_{max} \ge \tau_s$) to reduce over-reconstruction [S1, unofficial]. Splitting replaces the parent with smaller children [S1, unofficial].

8.  **Split Placement:**
    For splitting, child Gaussians are sampled from the parent's covariance support [S1, unofficial]. The direction of the split is guided by the structural evidence direction tensor $R^B_{v,k}$ associated with the parent Gaussian [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def clip(x, a, b):
    return max(a, min(b, x))

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

class Gaussian:
    def __init__(self, center, covariance, opacity, sh, accumulated_grad=0.0, visible_steps=0, scale_vector=None):
        self.center = center
        self.covariance = covariance
        self.opacity = opacity
        self.sh = sh
        self.accumulated_gradient = accumulated_grad
        self.visible_steps = visible_steps
        self.scale_vector = scale_vector if scale_vector is not None else np.zeros(3)
        self.roles = (0.0, 0.0, 0.0, 0.0)

def image_to_luminance(img):
    return np.mean(img, axis=-1) if img.ndim == 3 else img

def compute_gradient(field):
    return np.gradient(field, axis=(0, 1))

def robust_normalize(response):
    q_low = np.percentile(response, 1)
    q_high = np.percentile(response, 99)
    normalized = (response - q_low) / (q_high - q_low + 1e-6)
    return np.clip(normalized, 0, 1)

def back_project(depth_map, pose, target_pose):
    # Simplified back-projection: returns (u_prime, z_transferred)
    # In practice, this uses camera intrinsics/extrinsics to raycast and reproject
    u_prime = np.zeros_like(depth_map, dtype=int)
    z_transferred = np.zeros_like(depth_map)
    # Placeholder for actual 3D reprojection logic
    return u_prime, z_transferred

def is_inside_image(u, img_shape):
    return (u[:, 0] >= 0) & (u[:, 0] < img_shape[1]) & (u[:, 1] >= 0) & (u[:, 1] < img_shape[0])

def is_valid_depth(depth_val):
    return np.isfinite(depth_val)

def pscd_gs_densification(G_k, training_views, k, beta_q, tau_g, tau_s, m_min, lambda_e, lambda_d, tau_z, sigma_z, sigma_h, tau_C, K_vis, sigma_X, eps_cal, eps_z, a_P, tau_P, a_Q, tau_Q, quantile_state):
    G_next = []
    new_primitives = []
    
    # 1. Construct Evidence Maps
    A_maps = {}
    B_maps = {}
    R_B_maps = {}
    
    for v in training_views:
        # Perceptual: VGG-16 features [G]
        features = np.random.rand(1, 256, v.image.shape[0], v.image.shape[1]) # [G]
        
        # Compute perceptual response R^A_v(u)
        grad_features = compute_gradient(features)
        numerator = np.sum(grad_features**2, axis=0)
        denominator = np.sum(grad_features**2, axis=0) # Scalar division as per evidence intent
        response = numerator / (denominator + 1e-6)
        A_v = robust_normalize(response)
        A_maps[v.id] = A_v
        
        # Structural: Luminance + Depth + Cross-view
        Y_v = image_to_luminance(v.image)
        Z_kv = v.depth
        E_v = robust_normalize(np.linalg.norm(compute_gradient(Y_v), axis=0))
        D_kv = robust_normalize(np.linalg.norm(compute_gradient(np.log(Z_kv + eps_z)), axis=0))
        H_kv = lambda_e * E_v + lambda_d * D_kv
        
        # Cross-view reliability
        M_kv = np.zeros_like(Z_kv)
        valid_count = np.zeros_like(Z_kv)
        for v_prime in training_views:
            if v_prime.id == v.id: continue
            u_prime, z_transferred = back_project(Z_kv, v.pose, v_prime.pose)
            mask = is_inside_image(u_prime, v_prime.image.shape) & is_valid_depth(Z_kv) & is_valid_depth(z_transferred)
            if np.any(mask):
                delta_z = np.abs(Z_kv[mask] - z_transferred[mask]) / (np.maximum(np.maximum(Z_kv[mask], z_transferred[mask]), eps_z) + 1e-6)
                if np.any(delta_z < tau_z):
                    valid_mask = mask & (delta_z < tau_z)
                    delta_H = np.abs(H_kv - H_kv) # Placeholder for cross-view H difference
                    a_vv_prime = np.exp(-delta_z / sigma_z) * np.exp(-delta_H / sigma_h)
                    M_kv[valid_mask] += a_vv_prime
                    valid_count[valid_mask] += 1
        M_kv = np.where(valid_count > 0, M_kv / (valid_count + 1e-6), 0.0)
        
        B_kv = robust_normalize(H_kv * (m_min + (1 - m_min) * M_kv))
        B_maps[v.id] = B_kv
        
        # Structural direction tensor
        g_E = compute_gradient(Y_v)
        g_D = compute_gradient(np.log(Z_kv + eps_z))
        # Simplified tensor construction for pseudocode
        R_B_kv = (m_min + (1 - m_min) * M_kv)[:, :, np.newaxis] * (lambda_e * np.einsum('ij,ik->ijk', g_E, g_E) + lambda_d * np.einsum('ij,ik->ijk', g_D, g_D))
        R_B_maps[v.id] = R_B_kv

    # 2. Transfer to Gaussians & Calibrate
    raw_P = []
    raw_Q = []
    
    for g in G_k:
        if not g.visible_steps > 0:
            raw_P.append(0.0)
            raw_Q.append(0.0)
            continue
            
        # Aggregate perceptual evidence
        I_A = 0.0
        for v in training_views:
            if g.visible_steps > 0:
                omega_iv = g.opacity
                I_A += omega_iv * A_maps[v.id][g.center]
        raw_P.append(I_A)
        
        # Aggregate structural evidence
        I_B = 0.0
        for v in training_views:
            if g.visible_steps > 0:
                omega_iv = g.opacity
                I_B += omega_iv * B_maps[v.id][g.center]
        raw_Q.append(I_B)

    # Update Quantiles
    q_P_low, q_P_high = update_quantile_ema(raw_P, beta_q, k, quantile_state['q_P_low'], quantile_state['q_P_high'])
    q_Q_low, q_Q_high = update_quantile_ema(raw_Q, beta_q, k, quantile_state['q_Q_low'], quantile_state['q_Q_high'])
    
    # Calibrate
    P_scores = []
    Q_scores = []
    for i, g in enumerate(G_k):
        p_val = clip((raw_P[i] - q_P_low) / (q_P_high - q_P_low + eps_cal), 0, 1)
        q_val = clip((raw_Q[i] - q_Q_low) / (q_Q_high - q_Q_low + eps_cal), 0, 1)
        
        # Handle collapsed quantiles
        if q_P_high == q_P_low: p_val = 0.0
        if q_Q_high == q_Q_low: q_val = 0.0
        
        P_scores.append(p_val)
        Q_scores.append(q_val)

    # 3. Compute Roles
    roles = []
    for p, q in zip(P_scores, Q_scores):
        m_P = sigmoid(a_P * (p - tau_P))
        m_Q = sigmoid(a_Q * (q - tau_Q))
        rho_PQ = m_P * m_Q
        rho_P = (1 - m_Q) * m_P
        rho_Q = m_Q * (1 - m_P)
        rho_low = (1 - m_P) * (1 - m_Q)
        roles.append((rho_PQ, rho_P, rho_Q, rho_low))

    # 4. Densification & Splitting
    for i, g in enumerate(G_k):
        g_bar = g.accumulated_gradient / (g.visible_steps + 1e-6)
        s_max = np.max(g.scale_vector)
        
        # Eligibility
        if g_bar > tau_g:
            rho_PQ, rho_P, rho_Q, rho_low = roles[i]
            
            # Role-conditioned priority
            priority = rho_PQ + rho_P + rho_Q 
            
            if priority > 0: 
                if s_max < tau_s:
                    # Clone
                    new_g = Gaussian(center=g.center, covariance=g.covariance, opacity=g.opacity, sh=g.sh, scale_vector=g.scale_vector)
                    new_primitives.append(new_g)
                else:
                    # Split
                    dominant_view = max(training_views, key=lambda v: g.opacity)
                    R_B = R_B_maps[dominant_view.id]
                    eigenvalues, eigenvectors = np.linalg.eigh(R_B)
                    split_direction = eigenvectors[:, -1]
                    child1 = Gaussian(center=g.center + split_direction * 0.5, covariance=g.covariance * 0.5, opacity=g.opacity * 0.5, sh=g.sh, scale_vector=g.scale_vector * 0.5)
                    child2 = Gaussian(center=g.center - split_direction * 0.5, covariance=g.covariance * 0.5, opacity=g.opacity * 0.5, sh=g.sh, scale_vector=g.scale_vector * 0.5)
                    new_primitives.extend([child1, child2])
            else:
                G_next.append(g)
        else:
            G_next.append(g)
            
    G_next.extend(new_primitives)
    
    # Update state for next call
    quantile_state['q_P_low'] = q_P_low
    quantile_state['q_P_high'] = q_P_high
    quantile_state['q_Q_low'] = q_Q_low
    quantile_state['q_Q_high'] = q_Q_high
    
    return G_next, quantile_state

def update_quantile_ema(raw_scores, beta_q, k, prev_low, prev_high):
    if k == 0:
        return np.percentile(raw_scores, 10), np.percentile(raw_scores, 90)
    q_low_new = np.percentile(raw_scores, 10)
    q_high_new = np.percentile(raw_scores, 90)
    q_low = beta_q * prev_low + (1 - beta_q) * q_low_new
    q_high = beta_q * prev_high + (1 - beta_q) * q_high_new
    return q_low, q_high
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Requires storing evidence maps $A_v, B_{kv}$ and direction tensors $R^B_{v,k}$ for all training views during densification events [S1, unofficial].
*   **Performance:** Improves reconstruction quality in texture-rich and geometrically complex regions compared to baseline 3DGS by providing more targeted densification signals [S1, unofficial].
*   **Strengths:** Distinguishes between texture and geometry needs; prevents over-densification in smooth but textured areas; handles thin structures better via cross-view reliability [S1, unofficial].
*   **Limitations:** Increased computational cost during training; requires depth maps for structural cues; sensitive to hyperparameters ($\lambda_e, \lambda_d, m_{min}$) [S1, unofficial].

## Background
PSCD-GS was introduced as an extension to 3D Gaussian Splatting's adaptive density control [S1, unofficial]. It addresses the limitation of using a single metric (gradient magnitude) for densification, which fails to distinguish between different types of reconstruction errors [S1, unofficial]. By incorporating perceptual (appearance) and structural (geometry) cues, it provides a more nuanced guide for adding and refining Gaussian primitives [S1, unofficial]. The method was proposed in "PSCD-GS: Role-Aware Perception-Structure Collaborative Densification for 3D Gaussian Splatting" [S1, unofficial].

## Sources
[S1] PSCD-GS: Role-Aware Perception-Structure Collaborative Densification for 3D Gaussian Splatting, https://doi.org/10.21203/rs.3.rs-10466466/v1, fetched 2026-10-26 (unofficial)
