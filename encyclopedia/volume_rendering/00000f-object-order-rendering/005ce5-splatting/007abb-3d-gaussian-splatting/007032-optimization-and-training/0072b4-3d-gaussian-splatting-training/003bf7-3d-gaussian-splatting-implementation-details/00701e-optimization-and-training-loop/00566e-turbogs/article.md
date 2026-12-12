# TurboGS

Also called: Error-guided training framework for 3DGS

## Overview
TurboGS is an error-guided training framework for 3D Gaussian Splatting (3DGS) that accelerates optimization by dynamically focusing computation on perceptually informative pixels, addressing redundant computation in well-reconstructed regions and loss of fine details [S1, unofficial]. It sets itself apart from standard 3DGS by replacing dense rasterization with tile-wise sparse pixel sampling guided by persistent error and age maps, while introducing a tile-level structure-aware loss and a moment-damped Levenberg-Marquardt solver to stabilize convergence under sparse supervision [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Calibrated multi-view images $\{I_v\}$, camera poses $\{C_v\}$, initial Gaussian primitives $G_0$ derived from Structure-from-Motion (SfM), total training iterations $T$, view budget range $[K_{min}, K_{max}]$, and hyperparameters $\Theta$ [S1, unofficial].
*   **Outputs:** Optimized Gaussian primitives $G$ [S1, unofficial].

**Data Structures:**
*   **Error Map ($E_v$):** Per-pixel reconstruction error for view $v$ [S1, unofficial]. Stored in contiguous GPU memory with half precision (float16) [S1, unofficial].
*   **Age Map ($A_v$):** Tracks how long it has been since a pixel was last sampled [S1, unofficial]. Stored in contiguous GPU memory with uint16 precision [S1, unofficial].
*   **View Stack:** A shuffled list of candidate view indices used for geometry-aware sampling [S1, unofficial].

**Parameters:**
*   **Tile Size ($S$):** Typically $16 \times 16$ pixels [S1, unofficial].
*   **Pixel Sampling Rate ($r_t$):** Controls the number of pixels sampled per tile at iteration $t$ [S1, unofficial].
*   **Number of Pixels per Tile ($N_{pix}$):** $N_{pix} = \max(1, \lfloor r_t \cdot S^2 \rfloor)$ [S1, unofficial].
*   **Hard Pixel Fraction ($r_{hard}$):** Fraction of $N_{pix}$ allocated to high-error pixels [S1, unofficial].
*   **Stable Pixel Fraction ($r_{stable}$):** Fraction of $N_{pix}$ allocated to age-prioritized pixels [S1, unofficial].
*   **EMA Decay ($\beta$):** Decay factor for the error map exponential moving average [S1, unofficial].
*   **Geometry Weights ($\lambda_d, \lambda_\theta$):** Weights for camera position and viewing direction in neighbor view sampling [S1, unofficial].
*   **Effective LR Scaling ($\lambda_{base}$):** Base scaling factor for the effective learning rate [S1, unofficial].
*   **Progress Coefficient ($\rho$):** $\rho = \min(1, t/\tau_{until})$, where $\tau_{until}$ is a warm-up iteration count [S1, unofficial].

**Numbered Steps:**

1.  **Initialization:** Initialize error maps $E$ by densely evaluating the initial error $e_{0,v}(p) = \| \hat{I}_{0,v}(p) - I_v(p) \|_1$ for all pixels using $G_0$, cameras $C$, and images $I$ [S1, unofficial]. Initialize age maps $A$ to zero. Create a shuffled view stack containing all training views [S1, unofficial].
2.  **Iteration Loop ($t = 0$ to $T-1$):**
    a.  **Compute Progress:** Calculate $\rho = \min(1, t/\tau_{until})$ [S1, unofficial].
    b.  **Query Sampling Schedule:** Determine the view budget $K_t$ and pixel sampling rate $r_t$ based on $K_{max}$, $K_{min}$, initial error $E_{init}$, hyperparameters $\Theta$, and iteration $t$ [S1, unofficial].
    c.  **Geometry-Aware View Selection ($V_t$):**
        i.  Select an anchor view $v^*$ with the highest average error: $v^* = \arg \max_v \bar{E}_v$, where $\bar{E}_v = \frac{1}{|\Omega|} \sum_{p \in \Omega} E_v(p)$ [S1, unofficial].
        ii. Sample $K-1$ remaining views from the candidate stack without replacement using the geometry-aware distribution:
        $$ \pi(u | v^*) \propto \exp(-\lambda_d \|c_u - c_{v^*}\|^2 - \lambda_\theta (1 - \langle d_u, d_{v^*} \rangle)) $$
        where $c_u, d_u$ are the camera center and unit viewing direction of view $u$ [S1, unofficial].
        iii. Pop sampled indices from the stack. Refill and reshuffle the stack if fewer than $K$ views remain [S1, unofficial].
    d.  **Tile-Wise Sparse Pixel Sampling ($P_{t,v}$):**
        i.  For each view $v \in V_t$, partition the image into tiles of size $S \times S$ [S1, unofficial].
        ii. For each tile $\tau$, calculate $N_{pix} = \max(1, \lfloor r_t \cdot S^2 \rfloor)$ [S1, unofficial].
        iii. Split $N_{pix}$ into hard pixels $N_{hard} = \lceil r_{hard} \cdot N_{pix} \rceil$ and stable pixels $N_{stable} = \lfloor r_{stable} \cdot N_{pix} \rfloor$, such that $N_{hard} + N_{stable} \le N_{pix}$ [S1, unofficial].
        iv. **Hard Pixels ($H_{t,v}(\tau)$):** Select pixels with the largest errors in tile $\tau$ using the distribution:
        $$ \pi_E(p | \tau, v) = \frac{E_v(p)}{\sum_{q \in \tau} E_v(q) + \epsilon} $$
        Specifically, select $N_{hard}$ pixels with the largest errors [S1, unofficial].
        v.  **Stable Pixels ($S_{t,v}(\tau)$):** From the remaining pixels $\tau \setminus H_{t,v}(\tau)$, select $N_{stable}$ pixels with the largest ages using $TopK(A_v(p), N_{stable})$ [S1, unofficial].
        vi. Combine: $P_{t,v}(\tau) = H_{t,v}(\tau) \cup S_{t,v}(\tau)$. The full set is $P_{t,v} = \bigcup_\tau P_{t,v}(\tau)$ [S1, unofficial].
    e.  **Sparse Forward Rasterization:**
        i.  Output sampled pixels in tile order. Compute tile-wise pixel offsets via prefix-sum to allow each CUDA block (tile) to access sparse pixels efficiently [S1, unofficial].
        ii. Render colors $\hat{I}_{t,v}(p)$ and depth $d$ for $p \in P_{t,v}$ [S1, unofficial].
    f.  **Sparse Loss Evaluation:**
        i.  Compute per-pixel L1 error: $e_{t,v}(p) = \| \hat{I}_{t,v}(p) - I_v(p) \|_1$ [S1, unofficial].
        ii. Compute tile-level Normalized Cross-Correlation (NCC) loss for structure preservation:
        $$ L_{\tau}^{S-NCC} = 1 - NCC(\hat{I}_{t,v}(P_{t,v}(\tau)), I_v(P_{t,v}(\tau))) $$
        [S1, unofficial].
        iii. Compute gradient-balanced weighting for the NCC term within each tile $\tau$:
        $$ \lambda_{\tau}^{ncc} = \text{clip}\left( \frac{\bar{g}_{\ell_1}^\tau}{\bar{g}_{S-NCC}^\tau + \epsilon}, 0, 1 \right) $$
        where $\bar{g}_k^\tau = E_{p \in P_{t,v}(\tau)} [\| \nabla_{\hat{I}}(p) L_k^\tau(p) \|_1]$ for $k \in \{\ell_1, S-NCC\}$ [S1, unofficial].
        iv. Calculate total pixel loss $L_{pix}$ and gradients $\nabla_c, \nabla_d$ [S1, unofficial].
    g.  **EMA Error-Map Update:**
        i.  Update error map only at sampled locations: $E_v(p) \leftarrow (1-\beta)E_v(p) + \beta e_{t,v}(p)$ for $p \in P_{t,v}$ [S1, unofficial].
        ii. Update age map: $A_v(p) \leftarrow 0$ if $p \in P_{t,v}$, else $A_v(p) \leftarrow A_v(p) + 1$ [S1, unofficial].
    h.  **Gaussian Backward Pass:**
        i.  Retrieve sparse pixels within each tile through tile-pixel indexing [S1, unofficial].
        ii. Propagate gradients via warp shuffle only over sampled pixels to avoid dense rasterization replay [S1, unofficial].
        iii. Compute Gaussian gradients $\nabla_G$ and screen radii $r$ [S1, unofficial].
    i.  **Moment-Damped LM Solver:**
        i.  For each Gaussian $g$, form the local equation:
        $$ (J_g^T J_g + \text{diag}(\sqrt{v_g} + \epsilon)) \Delta g = -m_g $$
        where $m_g, v_g$ are Adam first and second moments, and $J_g$ is the local Jacobian estimated from accumulated gradients [S1, unofficial].
        ii. Solve for update deltas $\Delta G$ [S1, unofficial].
    j.  **Apply Gaussian Updates:** Update $G \leftarrow G + \Delta G$ [S1, unofficial].
    k.  **Error-Driven Density Control (EDC):**
        i.  Back-project pixel properties to Gaussians to get per-Gaussian error $e_G$, distance $D_G$, and alpha $\alpha_G$ [S1, unofficial].
        ii. Normalize statistics by visibility $W_i = \sum_{v,p} w_{t,i}(p)$:
        $$ e_i(t) = E_i(t) / (W_i(t) + \epsilon), \quad d_i(t) = D_i(t) / (W_i(t) + \epsilon) $$
        where $E_i(t)$ accumulates $e_{t,v}(p) w_{t,i}(p)$ and $D_i(t)$ accumulates pixel-splat distance terms [S1, unofficial].
        iii. Compute difficulty score: $s_i = e_i(t) + \lambda_{eff} d_i(t)$, where $\lambda_{eff} = \lambda_{base}(1 - \rho_t)$ [S1, unofficial].
        iv. Perform densification and pruning on $G$ using screen radii, back-projected properties, $t$, and $\Theta$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def turbogs_train(Images I, Cameras C, Gaussians G, Iterations T, 
                  K_min, K_max, Theta, tau_until):
    H, W = I[0].shape[:2]
    num_pixels = H * W
    
    # Initialization: dense L1 error evaluation for G0, C, I
    E = [[0.0] * num_pixels for _ in range(len(I))]
    for v in range(len(I)):
        for p in range(num_pixels):
            E[v][p] = abs(render(G, C[v], p) - I[v][p])
    A = [[0] * num_pixels for _ in range(len(I))] # uint16 age maps
    ViewStack = list(range(len(I)))
    shuffle(ViewStack)

    for t in range(T):
        rho = min(1.0, t / tau_until)

        # 1. Query Sampling Schedule: determine K_t and r_t based on K_max, K_min, E, Theta, t
        # Sources do not specify the exact schedule function; typically a linear or cosine decay from K_max/K_min and r_max to r_min.
        K_t, r_t = query_sampling_schedule(K_max, K_min, E, Theta, t)

        # 2. View Selection: anchor by error, neighbors by geometry-aware distribution
        avg_errors = [sum(E[v]) / num_pixels for v in range(len(I))]
        v_star = argmax(avg_errors)
        V_t = [v_star]
        candidates = [v for v in ViewStack if v != v_star]

        sampled_views = []
        for _ in range(K_t - 1):
            if len(ViewStack) > 0:
                u = ViewStack.pop()
            else:
                # Sample from candidates using pi(u|v*) proportional to exp(-lambda_d * ||c_u - c_v*||^2 - lambda_theta * (1 - <d_u, d_v*>))
                # Sources do not specify the exact sampling implementation; standard categorical sampling is used.
                u = sample_from_distribution(candidates, v_star, Theta.lambda_d, Theta.lambda_theta)
            sampled_views.append(u)
            candidates.remove(u)
        V_t.extend(sampled_views)

        if len(ViewStack) < K_t:
            ViewStack = list(range(len(I)))
            shuffle(ViewStack)

        # 3. Pixel Sampling: tile-wise hard and stable pixels
        P_t = {}
        for v in V_t:
            P_t[v] = []
            tiles = partition_image_into_tiles(I[v], S=16)
            for tau in tiles:
                N_pix = max(1, floor(r_t * S * S))
                N_hard = ceil(Theta.r_hard * N_pix)
                N_stable = floor(Theta.r_stable * N_pix)

                errors_in_tile = [E[v][p] for p in tau.pixels]
                H = top_k_indices(errors_in_tile, N_hard)

                remaining = [p for p in tau.pixels if p not in H]
                ages_in_remaining = [A[v][p] for p in remaining]
                S_indices = top_k_indices(ages_in_remaining, N_stable)
                S = [remaining[i] for i in S_indices]

                P_t[v].extend(H + S)

        # 4. Sparse Forward Rendering: tile-parallel execution with prefix-sum offsets
        # Sources do not specify the exact CUDA kernel implementation; tile-parallel rasterization with prefix-sum offsets is used.
        RenderedColors, RenderedDepth = sparse_rasterize_forward(G, V_t, P_t)

        # 5. Sparse Loss & Gradients: L1, tile-level NCC, gradient-balanced weighting
        L_pix = 0.0
        Gradients = {}
        for v in V_t:
            for p in P_t[v]:
                err_p = abs(RenderedColors[v][p] - I[v][p])
                L_pix += err_p
            # Compute tile-level NCC loss and gradient norms to set lambda_ncc_tau
            # lambda_ncc_tau = clip(g_l1_tau / (g_ncc_tau + eps), 0, 1)
            # Sources do not specify the exact backward kernel; warp-shuffle gradient propagation over sampled pixels is used.
            Grads_G = sparse_rasterize_backward(Gradients, G, V_t, P_t)

        # 6. EMA Update: error and age maps
        for v in V_t:
            for p in P_t[v]:
                err_p = abs(RenderedColors[v][p] - I[v][p])
                E[v][p] = (1 - Theta.beta) * E[v][p] + Theta.beta * err_p
                A[v][p] = 0
        for v in range(len(I)):
            if v not in V_t: continue
            for p in range(num_pixels):
                if p not in P_t[v]:
                    A[v][p] += 1

        # 7. Solve Gaussian Updates: moment-damped LM solver
        # Sources do not specify the exact solver implementation; per-Gaussian local equation solving is used.
        Deltas_G = solve_moment_damped_lm(Grads_G, G, t, rho, Theta)

        # 8. Apply Updates
        G = G + Deltas_G

        # 9. Error-Driven Density Control: back-project, normalize, difficulty score, densify/prune
        # Sources do not specify the exact back-projection implementation; per-Gaussian accumulation of error, distance, and alpha is used.
        e_G, D_G, alpha_G = back_project_properties(G, V_t, P_t, RenderedColors, I)
        W_G = compute_visibility(G, V_t, P_t)
        e_norm = e_G / (W_G + eps)
        d_norm = D_G / (W_G + eps)
        lambda_eff = Theta.lambda_base * (1 - rho)
        s_G = e_norm + lambda_eff * d_norm
        # Sources do not specify the exact densification/pruning thresholds; standard 3DGS criteria are applied.
        G = error_driven_density_control(G, s_G, W_G, t, Theta)

    return G
```

## Operating characteristics
*   **Time Complexity:** Significantly reduced compared to dense 3DGS due to sparse rasterization [S1, unofficial]. TurboGS completes training in approximately 80 seconds on the Mip-NeRF 360 Bicycle scene, compared to 891 seconds for vanilla 3DGS [S1, unofficial].
*   **Memory Complexity:** Reduced memory usage for rasterization buffers as only sparse pixels are processed per tile [S1, unofficial]. Error and age maps add $O(N_{pixels})$ memory overhead, stored in float16 and uint16 respectively [S1, unofficial].
*   **Measured Performance:** On Mip-NeRF 360 Bicycle, TurboGS achieves 27.57 PSNR in ~80s, matching vanilla 3DGS (27.57 PSNR in 891s) and approaching Taming-3DGS (27.99 PSNR in 148s) [S1, unofficial].
*   **Strengths:** Accelerates training by up to 10x while maintaining competitive quality [S1, unofficial]. Adaptive sampling prevents redundant computation in well-reconstructed areas [S1, unofficial].
*   **Limitations:** Sparse supervision may introduce subtle rippling artifacts in low-frequency regions with weak texture variations (e.g., walls or ceilings) [S1, unofficial].
*   **When to use:** When training time is a critical constraint and the scene has sufficient texture for error-guided sampling to be effective [S1, unofficial].
*   **When not to use:** For scenes with large uniform regions where error maps may not provide sufficient gradient signal, or when maximum possible PSNR is required over speed [S1, unofficial].

## Background
TurboGS was introduced in the paper "TurboGS: Accelerating 3D Gaussian Splatting via Error-Guided Sparse Pixel Sampling and Optimization" [S1, unofficial]. It addresses the high computational cost of 3DGS training by identifying that most pixels become well-reconstructed early in training, yielding marginal gradients [S1, unofficial]. The method builds on the 3DGS framework [S1, unofficial] and incorporates techniques from Taming-3DGS for sparse backward passes [S1, unofficial].

## Sources
[S1] TurboGS: Accelerating 3D Gaussian Splatting via Error-Guided Sparse Pixel Sampling and Optimization, https://doi.org/10.48550/arXiv.2606.15924, fetched 2026-10-29 (unofficial)
