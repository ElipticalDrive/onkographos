# PDDF Shape-Fitting Loss

Also called: PDDF loss

## Overview
The PDDF Shape-Fitting Loss ($\mathcal{L}_S$) is the training objective for Probabilistic Directed Distance Fields (PDDF), a method that represents 3D shapes using a probabilistic distribution over directed distance components [S1]. It solves the problem of training neural networks to predict depth, visibility, and surface normals from oriented point data by combining a minimum distance loss, visibility and normal matching, Directed Eikonal regularization, and weight field regularizations [S1]. It sets itself apart from standard SDF training by explicitly modeling the uncertainty and switching between multiple delta components via a probabilistic weight field, rather than predicting a single deterministic distance value [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Oriented points $(p, v)$ where $p$ is position and $v$ is view direction [S1]. Ground truth data includes visibility $\xi$, surface normal $n$, and depth $d$ [S1]. Predictions from the network are visibility $\hat{\xi}$, depth components $\hat{d}_i$, and weights $w_i$ for $i \in \{1, \dots, K\}$ [S1].
*   **Outputs:** A scalar loss value $\mathcal{L}_S$.

**Data Structures:**
*   $K$: Number of delta components. Sources specify $K=2$ [S1].
*   $i^*$: The maximum likelihood index, defined as $i^* = \arg \max_j w_j$ [S1].
*   $\hat{d}_{b_{i^*}}$: The depth component corresponding to the maximum likelihood index [S1].
*   $n_{b_{i^*}}(p, v)$: The surface normal derived from the gradient of the predicted depth at the maximum likelihood index, $\nabla_p \hat{d}_{b_{i^*}}$ [S1].

**Formulas:**
The total loss is a weighted sum of five components [S1]:

$$
\mathcal{L}_S = \gamma_d \mathcal{L}_d + \gamma_\xi \mathcal{L}_\xi + \gamma_n \mathcal{L}_n + \mathcal{L}_{\text{DE}} + \mathcal{L}_W \quad (2)
$$

1.  **Minimum Distance Loss ($\mathcal{L}_d$):** Trains the highest probability depth component to match the ground truth depth [S1].
    $$
    \mathcal{L}_d = \xi | \hat{d}_{b_{i^*}} - d |
    $$
    where $\xi$ is the ground truth visibility [S1].

2.  **Visibility Objective ($\mathcal{L}_\xi$):** Binary cross-entropy between the visibility prediction and the ground truth [S1].
    $$
    \mathcal{L}_\xi = \text{BCE}(\hat{\xi}, \xi_b)
    $$

3.  **Normals Loss ($\mathcal{L}_n$):** Matches the predicted surface normal (derived from $\nabla_p \hat{d}_{b_{i^*}}$) to the ground truth normal $n$ [S1].
    $$
    \mathcal{L}_n = -\xi | n^T n_{b_{i^*}}(p, v) |
    $$

4.  **Directed Eikonal Regularization ($\mathcal{L}_{\text{DE}}$):** Applied to the visibility and each delta component of depth, analogous to SDF work [S1].
    $$
    \mathcal{L}_{\text{DE}} = \gamma_{\text{E},d} \sum_i \xi \left[ \nabla_i \hat{d}_i \cdot v + 1 \right]^2 + \gamma_{\text{E},\xi} \left[ \nabla_\xi \hat{\xi} \cdot v \right]^2
    $$
    where $\nabla_i$ denotes the gradient with respect to the $i$-th component [S1].

5.  **Weight Field Regularization ($\mathcal{L}_W$):** Encourages low entropy outputs and controlled transitions [S1].
    $$
    \mathcal{L}_W = \gamma_V \mathcal{L}_V + \gamma_T \mathcal{L}_T
    $$
    *   **Weight Variance Loss ($\mathcal{L}_V$):** Encourages low entropy PDDF outputs to prevent $i^*$ from switching unnecessarily [S1].
        $$
        \mathcal{L}_V = \sum_i w_i
        $$
    *   **Weight Transition Loss ($\mathcal{L}_T$):** Encourages the maximum likelihood delta component to change $i^*$ when a discontinuity is required [S1].
        $$
        \mathcal{L}_T = \max(0, \varepsilon_T - |\nabla_p w_1|)^2
        $$
        where $\varepsilon_T$ is a hyper-parameter controlling the desired transition speed [S1].

**Parameters:**
*   $\gamma_d, \gamma_\xi, \gamma_n, \gamma_V, \gamma_T, \gamma_{\text{E},d}, \gamma_{\text{E},\xi}$: Weighting hyper-parameters for each loss term [S1].
*   $\varepsilon_T$: Hyper-parameter for transition speed [S1].
*   $K=2$: The number of delta components [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return dot(a, a) ** 0.5

def bce(pred, target):
    return -(target * math.log(pred) + (1 - target) * math.log(1 - pred))

def gradient(field_val, pos):
    # Returns the spatial gradient ∇_pos field_val, computed via automatic differentiation [G]
    return autograd_grad(field_val, pos)

def pddf_shape_fitting_loss(p, v, d_gt, n_gt, xi_gt, xi_b_gt,
                            d_pred, xi_pred, w_pred,
                            gamma_d, gamma_xi, gamma_n, gamma_V, gamma_T,
                            gamma_E_d, gamma_E_xi, epsilon_T):
    # p, v: list of 3D vectors (positions, view directions)
    # d_gt, n_gt, xi_gt: list of scalars (ground truth depth, normal, visibility)
    # xi_b_gt: list of scalars (ground truth visibility for BCE)
    # d_pred: list of lists [K][N] (predicted depth components)
    # xi_pred: list of scalars (predicted visibility)
    # w_pred: list of lists [K][N] (predicted weights)
    K = 2  # Number of delta components [S1]
    N = len(p)

    # 1. Find maximum likelihood index i* = argmax_j w_j
    i_star = [max(range(K), key=lambda k: w_pred[k][n]) for n in range(N)]

    # 2. Gather predicted depth and normal for i*
    d_b_i_star = [d_pred[i_star[n]][n] for n in range(N)]
    n_b_i_star = [gradient(d_b_i_star[n], p[n]) for n in range(N)]

    # 3. Minimum Distance Loss L_d = ξ |d_b_i* - d|
    L_d = [xi_gt[n] * abs(d_b_i_star[n] - d_gt[n]) for n in range(N)]

    # 4. Visibility Objective L_ξ = BCE(ξ, ξ_b)
    L_xi = [bce(xi_pred[n], xi_b_gt[n]) for n in range(N)]

    # 5. Normals Loss L_n = -ξ |n^T n_b_i*|
    L_n = [-xi_gt[n] * abs(dot(n_gt[n], n_b_i_star[n])) for n in range(N)]

    # 6. Directed Eikonal Regularization L_DE
    # L_DE = γ_E,d Σ_i ξ [∇_i d̂_i · v + 1]^2 + γ_E,ξ [∇_ξ ξ̂ · v]^2
    L_DE_d = [0.0] * N
    for i in range(K):
        grad_d_i = [gradient(d_pred[i][n], p[n]) for n in range(N)]
        for n in range(N):
            L_DE_d[n] += xi_gt[n] * (dot(grad_d_i[n], v[n]) + 1) ** 2
    L_DE_d = [gamma_E_d * x for x in L_DE_d]

    grad_xi = [gradient(xi_pred[n], p[n]) for n in range(N)]
    L_DE_xi = [gamma_E_xi * (dot(grad_xi[n], v[n])) ** 2 for n in range(N)]
    L_DE = [x + y for x, y in zip(L_DE_d, L_DE_xi)]

    # 7. Weight Field Regularization L_W
    # L_V = Σ_i w_i
    L_V = [sum(w_pred[i][n] for i in range(K)) for n in range(N)]

    # L_T = max(0, ε_T - |∇_p w_1|)^2 (using w_1 alone is sufficient for K=2) [S1]
    grad_w1 = [gradient(w_pred[0][n], p[n]) for n in range(N)]
    L_T = [max(0, epsilon_T - norm(grad_w1[n])) ** 2 for n in range(N)]

    L_W = [gamma_V * L_V[n] + gamma_T * L_T[n] for n in range(N)]

    # 8. Total Loss L_S = γ_d L_d + γ_ξ L_ξ + γ_n L_n + L_DE + L_W
    L_S = [gamma_d * L_d[n] + gamma_xi * L_xi[n] + gamma_n * L_n[n] + L_DE[n] + L_W[n]
           for n in range(N)]

    return sum(L_S) / N
```

**Edge Cases and Pitfalls:**
*   $\mathcal{L}_T$ is only applied to oriented points that are surface (S) and tangent (T) data, where a discontinuity is desired [S1]. Applying it to other data types (e.g., occluded points) is incorrect [S1].
*   The index $i^*$ is determined by the maximum weight $w_j$ [S1]. If weights are equal, the behavior is not specified [S1].
*   Precision issues may arise in gradient computation for $\mathcal{L}_{\text{DE}}$ and $\mathcal{L}_T$ if the network outputs are not smooth [S1].

## Subtopics

### [Conditional Probabilistic Directed Distance Field (CPDDF)](17904-conditional-probabilistic-directed-distance-field-cpddf.md)
The Conditional Probabilistic Directed Distance Field (CPDDF) is a generative method that encodes 3D shapes into a latent vector and decodes it into a depth field for efficient rendering. It builds on [PDDF Shape-Fitting Loss](9353-pddf-shape-fitting-loss.md) by conditioning the probabilistic distance field on a learned latent representation $z_s$ rather than a fixed parameterization. This allows for the generation of diverse shapes from a Gaussian prior while maintaining the rendering efficiency of directed distance fields.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Strengths:** Encourages low entropy outputs to prevent unnecessary switching of the maximum likelihood component, while allowing transitions at discontinuities [S1]. Uses directed Eikonal regularization for better surface alignment [S1].
*   **Limitations:** Requires careful tuning of hyper-parameters ($\gamma$ values, $\varepsilon_T$) [S1]. The transition loss $\mathcal{L}_T$ is only applicable to specific data types (S and T) [S1].
*   **When to use:** When training PDDF models for ray-based shape representations where probabilistic depth prediction is beneficial [S1].

## Background
The PDDF Shape-Fitting Loss was introduced in the paper "Probabilistic Directed Distance Fields for Ray-Based Shape Representations" [S1]. It is part of the broader development of Probabilistic Directed Distance Fields (PDDF) for representing 3D shapes [S1]. The method builds on prior work in SDF training and directed distance fields [S1].

## Sources
[S1] Probabilistic Directed Distance Fields for Ray-Based Shape Representations, https://doi.org/10.1109/tpami.2025.3594225, fetched 2026-10-29
