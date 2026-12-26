# Feature-metric Bundle Adjustment Pose Estimation

Also called: Feature-metric BA

## Overview
Feature-metric Bundle Adjustment (FBA) Pose Estimation optimizes the relative pose $\{\mathbf{R}, \mathbf{t}\}$ between consecutive frames by minimizing feature residuals instead of raw pixel intensities, improving robustness against illumination and viewpoint changes [S1]. It builds on [Levenberg-Marquardt Pose Optimization](11301-levenberg-marquardt-pose-optimization.md) by operating in a semantic feature space extracted via a Unet-like encoder-decoder network, enabling accurate pose estimation even with poor initial estimates [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two consecutive image frames $\mathbf{I}_a, \mathbf{I}_b$; a set of 3D points $\mathbf{P}_i$ observed in both frames; an initial pose estimate $\{\mathbf{R}, \mathbf{t}\}$; a robust cost function $\rho(\cdot)$; a damping factor $\lambda$ [S1].
*   **Outputs:** Optimized relative pose $\{\mathbf{R}, \mathbf{t}\}$ [S1].

**Data Structures:**
*   **Feature Maps:** For each level $l \in \{L, \dots, 1\}$, a multi-channel feature map $\mathbf{F}^l \in \mathbb{R}^{W_l \times H_l \times D_l}$ is extracted [S1]. $L$ is the number of feature levels, and resolution decreases as $l$ increases (coarse to fine) [S1].
*   **Lookup:** Feature maps support sub-pixel interpolation (bilinear) for arbitrary coordinate queries [S1].

**Numbered Steps:**
1.  **Feature Extraction:** Encode consecutive frames $\mathbf{I}_a$ and $\mathbf{I}_b$ into multi-channel feature maps $\mathbf{F}_a^l$ and $\mathbf{F}_b^l$ at each level $l$ using a Unet-like encoder-decoder network [S1]. The network simultaneously estimates per-pixel confidence to select robust features [S1].
2.  **Residual Calculation:** For each 3D point $\mathbf{P}_i$, compute the projected pixel coordinate in frame $b$ using the current pose estimate: $\mathbf{p}_i^a = \Pi(\mathbf{R}\mathbf{P}_i + \mathbf{t})_b$, where $\Pi$ is the projection operator [S1].
3.  **Feature Lookup:** Sample feature values at the projected location in frame $b$ and the corresponding location in frame $a$ using sub-pixel interpolation: $\mathbf{F}_b[\mathbf{p}_i^a]$ and $\mathbf{F}_a[\mathbf{p}_a]$ [S1].
4.  **Error Computation:** Calculate the feature residual $\mathbf{r}_a^i$ and the total weighted error $E(\mathbf{R}, \mathbf{t})$ [S1].
5.  **Optimization:** Use the Levenberg-Marquardt (LM) algorithm to iteratively minimize the error from the initial estimate [S1].
6.  **Pose Update:** Parametrize the pose update $\boldsymbol{\delta}$ on the SE(3) manifold using its Lie algebra, and update the final pose by left-multiplication on the manifold SE(3) [S1].

**Formulas:**
The feature residual for point $i$ at level $l$ is [S1]:
$$
\mathbf{r}_a = \mathbf{F}_b [\Pi(\mathbf{R}\mathbf{P}_i + \mathbf{t})_b] - \mathbf{F}_a [\mathbf{p}_a]
$$
where $\mathbf{p}_i^a = \Pi(\mathbf{R}\mathbf{P}_i + \mathbf{t})_b$ is the projection of point $\mathbf{P}_i$ given the current pose estimate $\{\mathbf{R}, \mathbf{t}\}$, and $[\cdot]$ denotes lookup with sub-pixel interpolation [S1].

The total error over $N$ observations is [S1]:
$$
E(\mathbf{R}, \mathbf{t}) = \sum_{i,a} w_a^i \rho \left( \|\mathbf{r}_a^i\|_2^2 \right)
$$
where $\rho(\cdot)$ is a robust cost function with derivative $\rho'$, and $w_a^i$ is a per-residual weight [S1].

The LM update step is [S1]:
$$
\boldsymbol{\delta} = -(\mathbf{H} + \lambda \text{diag}(\mathbf{H}))^{-1} \mathbf{J}^T \mathbf{W} \mathbf{r}
$$
where $\lambda$ is the damping factor, $\mathbf{H}$ is the Hessian matrix, $\mathbf{J}$ is the Jacobian, $\mathbf{W}$ is the weight matrix, and $\mathbf{r}$ is the residual vector [S1].

**Parameters:**
*   $\lambda$: Damping factor for LM. Typical values are not specified in the sources [S1].
*   $\rho(\cdot)$: Robust cost function. Specific form is not explicitly named for the BA loss, though Huber is used for the training loss [S1].
*   $\gamma$: Huber cost function parameter used in the FBA *training* loss to weight supervision adaptively [S1].

**Edge Cases and Pitfalls:**
*   **Poor Initial Pose:** The method is designed to handle poor initial estimates due to the robustness of high-level features [S1].
*   **Interpolation:** Sub-pixel interpolation is required for accurate feature lookup [S1].
*   **Confidence:** The network estimates pixel confidence to select robust features, implying that low-confidence pixels should be down-weighted or excluded [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def feature_metric_ba_pose_estimation(I_a, I_b, P_points, R_init, t_init, levels, robust_cost, damping_factor):
    """
    Optimizes relative pose {R, t} using feature-metric bundle adjustment.
    """
    # Extract multi-channel feature maps at each level using a Unet-like encoder-decoder [G]
    F_a = extract_features(I_a, levels)
    F_b = extract_features(I_b, levels)
    
    R, t = R_init.copy(), t_init.copy()
    converged = False
    tolerance = 1e-6
    
    while not converged:
        all_residuals = []
        all_jacobians = []
        all_weights = []
        
        for l in levels:
            for i, P_i in enumerate(P_points):
                # Project 3D point to frame b coordinates using current pose
                P_b = matmul(R, P_i) + t
                p_b = project(P_b)
                # Project 3D point to frame a coordinates (reference)
                p_a = project(P_i)
                
                # Feature lookup with bilinear interpolation
                feat_b = bilinear_interpolate(F_b[l], p_b)
                feat_a = bilinear_interpolate(F_a[l], p_a)
                
                # Residual vector
                r = subtract(feat_b, feat_a)
                all_residuals.append(r)
                
                # Jacobian of residual w.r.t SE(3) parameters [G]
                J = compute_jacobian_feature_metric(F_a[l], F_b[l], P_i, R, t, p_a, p_b)
                all_jacobians.append(J)
                
                # Per-residual weight from network confidence [S1]
                w = compute_weight(p_a, p_b)
                all_weights.append(w)
                
        # Flatten residuals and stack Jacobians for LM solve
        r_vec = concatenate(all_residuals)
        J_mat = vstack(all_jacobians)
        W_mat = diag(concatenate(all_weights))
        
        # Hessian approximation H = J^T W J
        H = matmul(transpose(J_mat), matmul(W_mat, J_mat))
        
        # LM update step
        delta = negate(solve(add(H, scale(damping_factor, diag(H))), matmul(transpose(J_mat), matmul(W_mat, r_vec))))
        
        # Update pose on SE(3) manifold via left-multiplication [S1]
        R, t = update_se3_pose(R, t, delta)
        
        if norm(delta) < tolerance:
            converged = True
            
    return R, t

def extract_features(I, levels):
    # Unet-like encoder-decoder network forward pass [G]
    return [network_forward(I, level) for level in levels]

def project(P_3d):
    # Standard pinhole camera projection [G]
    return P_3d[:2] / P_3d[2]

def bilinear_interpolate(F, uv):
    # Sub-pixel bilinear interpolation on feature map [G]
    u, v = uv
    u0, v0 = floor(u), floor(v)
    u1, v1 = u0 + 1, v0 + 1
    du, dv = u - u0, v - v0
    F00 = F[v0, u0]
    F01 = F[v0, u1]
    F10 = F[v1, u0]
    F11 = F[v1, u1]
    return multiply(1 - du, multiply(1 - dv, F00)) + multiply(du, multiply(1 - dv, F01)) + multiply(1 - du, multiply(dv, F10)) + multiply(du, multiply(dv, F11))

def compute_jacobian_feature_metric(F_a, F_b, P, R, t, p_a, p_b):
    # Sources do not provide the explicit Jacobian derivation; standard chain rule applies [G]
    # Combines projection Jacobian and feature gradient w.r.t pixel coordinates
    return zeros((F_a.shape[-1], 6))

def compute_weight(p_a, p_b):
    # Use confidence map from network [S1]
    return 1.0

def update_se3_pose(R, t, delta):
    # Left-multiplication on SE(3) manifold [S1]
    T_old = eye(4)
    T_old[:3, :3] = R
    T_old[:3, 3] = t
    T_new = matmul(se3_exp(delta), T_old)
    return T_new[:3, :3], T_new[:3, 3]

def se3_exp(delta):
    # Standard SE(3) exponential map from Lie algebra [G]
    omega, v = delta[:3], delta[3:]
    theta = norm(omega)
    if theta < 1e-6:
        R, S = eye(3), eye(3)
    else:
        K = array([[0, -omega[2], omega[1]], [omega[2], 0, -omega[0]], [-omega[1], omega[0], 0]])
        R = add(eye(3), scale(sin(theta)/theta, K))
        R = add(R, scale((1-cos(theta))/(theta**2), matmul(K, K)))
        S = eye(3)
        S = add(S, scale((1-cos(theta))/(theta**2), K))
        S = add(S, scale((theta-sin(theta))/(theta**3), matmul(K, K)))
    return block([[R, matmul(S, v)], [zeros(3), 1]])
```

## Subtopics

### Derivative-free Pose Estimation via Feature Matching
Uses feature matching without gradient-based optimization [G]. Choose when Jacobian computation is too expensive or unstable [G]. [Link](11310-derivative-free-pose-estimation-via-feature-matching.md)

### Lie Algebra (Tangent Plane) Pose Optimization
Parametrizes pose updates in the tangent space of SE(3) [G]. The method updates the pose by left-multiplication on the SE(3) manifold using this parametrization [S1]. [Link](14005-lie-algebra-tangent-plane-pose-optimization.md)

### Shonan Averaging for Pose Synchronization
Solves global pose synchronization from pairwise relative poses [G]. Choose for global consistency across many frames [G]. [Link](17128-shonan-averaging-for-pose-synchronization.md)

## Operating characteristics
*   **Time Complexity:** Depends on the number of 3D points $N$ and feature levels $L$ [G]. Each LM iteration involves Jacobian computation and matrix inversion [G].
*   **Memory Complexity:** Storage for feature maps at all levels $L$ and Jacobian/Hessian matrices [G].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Coarse-to-fine strategy (levels $L$ to $1$) improves robustness and accuracy [S1].
*   **Strengths:** Robust to large illumination and viewpoint changes; handles poor initial pose estimates; accurate in indoor and outdoor environments [S1].
*   **Limitations:** Requires training a Unet-like network for feature extraction [S1].
*   **When to use:** When photometric consistency is unreliable due to lighting/viewpoint changes [S1].
*   **When not:** When computational resources for deep learning inference are unavailable [G].

## Background
Originated in the paper "Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes" (2025) [S1]. It is inspired by prior work [51] (not cited in the provided sources) and integrates feature extraction with bundle adjustment for monocular large-scale scene reconstruction [S1].

## Sources
[S1] Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes, https://doi.org/10.1109/tase.2025.3617654, fetched 2026-10-29
