# Composite Error Map and Densification/Pruning Scoring

Also called: EffGS density control, Frequency-aware mask scoring

## Overview
A density control mechanism that uses a frequency-aware mask and photometric loss to compute densification and pruning scores for Gaussian primitives, reducing redundancy and improving fidelity compared to vanilla 3DGS [S1, unofficial]. It sets itself apart from alternatives like Speedy-Splat and FastGS by integrating a frequency-aware mask into the error computation to filter noise, and by weighting pruning scores with image-level photometric loss rather than raw pixel counts [S1, unofficial].

## How it works
**Inputs:**
- Set of Gaussian primitives $\mathcal{G}_t$ at update step $t$ [S1, unofficial].
- $K$ distinct training views sampled uniformly without replacement [S1, unofficial].
- Rendered images $I_{\text{rend}}^j$ and ground-truth images $I_{\text{gt}}^j$ for each sampled view $j$ [S1, unofficial].
- Frequency-aware mask $M_{\text{freq}}^j$ for each view $j$ [S1, unofficial].
- Parameters: $\tau \in (0, 1)$ (error threshold), $\tau_p \in [0, 1)$ (pruning score threshold), $\tau_d \ge 0$ (densification score threshold), $\tau_s > 0$ (scale threshold), $\rho \in [0, 1]$ (pruning sampling ratio), $\lambda_{\text{dssim}}$ (SSIM weight) [S1, unofficial].

**Outputs:**
- Updated set of Gaussian primitives $\mathcal{G}_{t+1}$ [S1, unofficial].

**Data Structures:**
- $\mathcal{V}_i$: Set of view indices where Gaussian $i$ has a valid projected footprint [S1, unofficial].
- $\mathcal{A}_t$: Set of active primitives $\{i \in \mathcal{G}_t : |\mathcal{V}_i| > 0\}$ [S1, unofficial].
- $\Omega_i^j$: Set of pixels where Gaussian $i$ contributes during compositing in view $j$ [S1, unofficial].
- $M_{\text{err}}^j$: Composite error mask for view $j$ [S1, unofficial].

**Steps:**

1. **Identify Active Primitives:**
   For each Gaussian $i \in \mathcal{G}_t$ and each sampled view $j \in \{1, \dots, K\}$:
   - Get projected radius $r_i^j$ from the rasterizer [S1, unofficial].
   - Determine visibility: $\mathcal{V}_i = \{j : r_i^j > 0\}$ [S1, unofficial].
   - Count visible views: $|\mathcal{V}_i| = \sum_{j=1}^K \mathbb{I}[r_i^j > 0]$ [S1, unofficial].
   - Define active set: $\mathcal{A}_t = \{i \in \mathcal{G}_t : |\mathcal{V}_i| > 0\}$ [S1, unofficial].
   - If $\mathcal{A}_t = \emptyset$, skip density control [S1, unofficial].

2. **Compute Composite Error Map:**
   For each sampled view $j$:
   - Compute raw per-pixel RGB reconstruction error:
     $$e^j(\mathbf{u}) = \frac{1}{3} \sum_{c=1}^3 \left| I_{\text{rend},c}^j(\mathbf{u}) - I_{\text{gt},c}^j(\mathbf{u}) \right|$$ [S1, unofficial].
   - Normalize error over pixel grid $\mathcal{P}_j$:
     $$\bar{e}^j(\mathbf{u}) = \mathcal{N}_{\mathcal{P}_j}[e^j](\mathbf{u})$$
     where $\mathcal{N}_{\mathcal{P}_j}$ is min-max normalization [S1, unofficial]. If $e^j$ is constant, map to zero [S1, unofficial].
   - Compute composite error mask $M_{\text{err}}^j(\mathbf{u})$:
     $$M_{\text{err}}^j(\mathbf{u}) = \mathbb{I} \left[ \bar{e}^j(\mathbf{u}) > \tau \vee \left( M_{\text{freq}}^j(\mathbf{u}) = 1 \wedge \bar{e}^j(\mathbf{u}) > 0.5\tau \right) \right]$$ [S1, unofficial].
     Note: The source text contains a typo $M_{\text{reeq}}$ which is corrected to $M_{\text{freq}}$ based on context [S1, unofficial].

3. **Compute Densification Scores:**
   For each $i \in \mathcal{A}_t$:
   - Compute weighted pixel count per view:
     $$n_i^j = \sum_{\mathbf{u} \in \Omega_i^j} M_{\text{err}}^j(\mathbf{u})$$ [S1, unofficial].
   - Compute valid-view average count:
     $$C_i = \frac{1}{|\mathcal{V}_i|} \sum_{j \in \mathcal{V}_i} n_i^j$$ [S1, unofficial].
   - Compute densification score:
     $$s_d^i(t) = \omega(t)C_i$$ [S1, unofficial].
     where $\omega(t)$ is a positive, nondecreasing clipped-linear schedule over the densification interval [S1, unofficial].

4. **Compute Pruning Scores:**
   For each $i \in \mathcal{A}_t$:
   - Compute image-level photometric loss for view $j$:
     $$E_{\text{photo}}^j = (1 - \lambda_{\text{dssim}}) \mathcal{L}_1^j + \lambda_{\text{dssim}} \left( 1 - \text{SSIM}(I_{\text{rend}}^j, I_{\text{gt}}^j) \right)$$ [S1, unofficial].
     where $\mathcal{L}_1^j = \frac{1}{|\mathcal{P}_j|} \sum_{\mathbf{u} \in \mathcal{P}_j} e^j(\mathbf{u})$ [S1, unofficial].
   - Compute summed, loss-weighted count:
     $$Q_i = \sum_{j \in \mathcal{V}_i} n_i^j E_{\text{photo}}^j$$ [S1, unofficial].
   - Normalize pruning score over active set:
     $$s_p^i = \mathcal{N}_{\mathcal{A}_t}[Q](i)$$ [S1, unofficial].

5. **Execute Pruning:**
   - Identify mandatory removals:
     $$\mathcal{H}_t = \{i \in \mathcal{A}_t : o_i < 0.1 \vee \gamma_i < 0.01\}$$ [S1, unofficial].
     where $o_i$ is opacity and $\gamma_i$ is the learnable scale-modulation factor [S1, unofficial].
   - Identify candidates:
     $$\mathcal{P}_t = \{i \in \mathcal{A}_t \setminus \mathcal{H}_t : s_p^i > \tau_p\}$$ [S1, unofficial].
   - Sample $b_t = \lfloor \rho |\mathcal{P}_t| \rfloor$ candidates without replacement using weights proportional to $s_p^i$ [S1, unofficial].
   - Removal set: $\mathcal{R}_t = \mathcal{H}_t \cup \text{sampled candidates}$ [S1, unofficial].
   - Remove $\mathcal{R}_t$ from $\mathcal{G}_t$ [S1, unofficial].

6. **Execute Densification:**
   - Select surviving active primitives with $s_d^i(t) > \tau_d$ [S1, unofficial].
   - For each selected primitive $i$:
     - If largest base-scale component $< \tau_s$: Clone and shift along positional gradient [S1, unofficial].
     - Otherwise: Replace with two smaller Gaussians [S1, unofficial].
     - New primitives inherit parent's unconstrained modulation parameter $\beta_i \in \mathbb{R}$, with $\gamma_i = 2 \text{sigmoid}(\beta_i) \in (0, 2)$ [S1, unofficial].
     - Remaining attributes follow clone/split updates [S1, unofficial].
   - Primitives outside $\mathcal{A}_t$ are unaffected [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def composite_error_map_and_density_control(G_t, K, views, M_freq, params):
    tau, tau_p, tau_d, tau_s, rho, lambda_dssim = params
    A_t = set()
    V_i = {}
    
    # 1. Identify Active Primitives
    for i in G_t:
        visible_views = [j for j in views if rasterizer.get_projected_radius(i, j) > 0]
        V_i[i] = visible_views
        if len(visible_views) > 0:
            A_t.add(i)
    if not A_t:
        return G_t  # Skip density control
        
    # 2. Compute Composite Error Map
    M_err = {}
    for j in views:
        e_raw = compute_l1_error(views[j].rend, views[j].gt)
        e_norm = min_max_normalize(e_raw, views[j].pixels)
        M_err[j] = indicator(e_norm > tau | (M_freq[j] == 1 & e_norm > 0.5 * tau))
        
    # 3. Compute Densification Scores
    s_d = {}
    for i in A_t:
        n_i = {j: sum(M_err[j][u] for u in get_compositing_pixels(i, j)) for j in V_i[i]}
        C_i = sum(n_i[j] for j in V_i[i]) / len(V_i[i])
        s_d[i] = omega_schedule(t) * C_i
        
    # 4. Compute Pruning Scores
    s_p = {}
    Q = {}
    for i in A_t:
        E_photo = {j: compute_photometric_loss(views[j], lambda_dssim) for j in V_i[i]}
        Q[i] = sum(n_i[j] * E_photo[j] for j in V_i[i])
    s_p = normalize_over_set(Q, A_t)
    
    # 5. Execute Pruning
    H_t = {i for i in A_t if i.opacity < 0.1 or i.gamma < 0.01}
    P_t = {i for i in A_t - H_t if s_p[i] > tau_p}
    b_t = floor(rho * len(P_t))
    sampled = sample_without_replacement(P_t, b_t, weights=[s_p[i] for i in P_t])
    R_t = H_t | sampled
    G_t = G_t - R_t
    
    # 6. Execute Densification
    candidates = {i for i in A_t if s_d[i] > tau_d}
    for i in candidates:
        if max(i.base_scales) < tau_s:
            clone_and_shift(i)
        else:
            split_into_two(i)
        # New primitives inherit beta, gamma = 2 * sigmoid(beta)
    return G_t
```

**Edge Cases and Pitfalls:**
- When pruning and densification coincide, pruning must be applied first [S1, unofficial].
- New primitives are scored only at the next density update to avoid using post-update scores for pre-update decisions [S1, unofficial].
- Density control is skipped if $\mathcal{A}_t = \emptyset$ [S1, unofficial].

## Subtopics

### [Efficient Pruning Score](3598-efficient-pruning-score.md)
A sensitivity-based metric that reparameterizes the Hessian approximation to reduce storage requirements by 36×, enabling soft pruning during training. It sets itself apart from the Composite Error Map by focusing on second-order sensitivity to spatial parameters rather than frequency-aware photometric error [G].

### [Fisher Sensitivity Score](9664-fisher-sensitivity-score.md)
A pruning metric that estimates the impact of each Gaussian on the L2 reconstruction loss using a block-diagonal Hessian approximation. It sets itself apart by evaluating geometric sensitivity through the log-determinant of parameter gradients, avoiding bias toward larger Gaussians [G].

### [Multi-view Alpha-Weighted Error Accumulation](15393-multi-view-alpha-weighted-error-accumulation.md)
A technique for mapping 2D imagespace photometric errors back to 3D Gaussian primitives by aggregating alpha-weighted error metrics across multiple sampled views. It sets itself apart by ensuring only Gaussians with high visibility and significant contribution to reconstruction error are modified, avoiding overfitting to single-view occlusions [G].

## Operating characteristics
Not given in the sources.

## Background
Introduced in [S1, unofficial] as a density control mechanism for Gaussian splatting. It builds on [Gaussian Data Structure](2273-gaussian-data-structure.md) and integrates frequency-aware masking to improve density control [S1, unofficial].

## Sources
[S1] EffGS: Efficient and High-Fidelity Gaussian Splatting, https://arxiv.org/abs/2609.39553, fetched 2026-10-29 (unofficial)
