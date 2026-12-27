# SHINE-Mapping Loss Function

Also called: Incremental Mapping Loss, Projected Signed Distance BCE Loss

## Overview
The SHINE-Mapping Loss Function is a composite regularization and supervision scheme designed for training neural Signed Distance Field (SDF) representations using direct range sensor data [S1]. It addresses the specific challenge of incremental mapping by combining a Binary Cross Entropy (BCE) loss on sigmoid-mapped projected signed distances with Eikonal regularization and a parameter-sensitivity-based forgetting prevention term [S1]. Unlike vision-based methods that rely on volume-rendered depth, this method uses direct geometric projections for more accurate supervision [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A neural network $f_\theta(\mathbf{x})$ predicting an SDF value $s \in \mathbb{R}$ for a query point $\mathbf{x} \in \mathbb{R}^3$ [S1]; a batch of sampled 3D points $\{\mathbf{x}_i\}$ [S1]; the corresponding projected signed distances to the surface $d_i$ derived from range sensor readings [S1]; and hyperparameters $\sigma, \lambda_e, \lambda_r$ [S1].
*   **Output:** A scalar loss value $\mathcal{L}_{incr}$ used for gradient-based optimization of $\theta$ [S1].

**Data Structures**
*   $\theta$: Network parameters (weights and biases) [S1].
*   $\mathbf{x}_i$: Query point coordinates [S1].
*   $d_i$: Ground truth projected signed distance for $\mathbf{x}_i$ [S1].
*   $\theta^*$: Snapshot of network parameters from a previous training step or initialization, used for historical reference [S1].
*   $\Omega_i$: Importance weight for parameter $\theta_i$, derived from the sensitivity of the loss on historical data to changes in $\theta_i$ [S1].

**Formulas**
1.  **Sigmoid Mapping:** The projected signed distance $d$ is mapped to $[0, 1]$ using a sigmoid function controlled by noise magnitude $\sigma$ [S1]:
    $$ S(x) = \frac{1}{1 + e^{x/\sigma}} $$
2.  **Supervision Label:** The target label $l_i$ for point $\mathbf{x}_i$ is:
    $$ l_i = S(d_i) $$
3.  **Network Output:** The predicted occupancy indicator $o_i$ is the sigmoid of the raw SDF output:
    $$ o_i = S(f_\theta(\mathbf{x}_i)) $$
4.  **Binary Cross Entropy (BCE) Loss:** Measures the discrepancy between predicted and target occupancy probabilities [S1]:
    $$ \mathcal{L}_{bce} = l_i \cdot \log(o_i) + (1 - l_i) \cdot \log(1 - o_i) $$
5.  **Eikonal Loss:** Enforces the unit gradient magnitude property of SDFs via automatic differentiation [S1]:
    $$ \mathcal{L}_{eikonal} = \left( \|\nabla f_\theta(\mathbf{x}_i)\|_2 - 1 \right)^2 $$
6.  **Forgetting Prevention Regularization ($\mathcal{L}_r$):** Limits updates to parameters that are critical for previous data. It penalizes deviations from previous parameters $\theta^*$ weighted by importance $\Omega_i$ [S1]:
    $$ \mathcal{L}_r = \sum_{i \in A} \Omega_i (\theta_i - \theta_i^*)^2 $$
    Where $A$ is the set of parameters.
7.  **Total Incremental Loss:**
    $$ \mathcal{L}_{incr} = \mathcal{L}_{bce} + \lambda_e \mathcal{L}_{eikonal} + \lambda_r \mathcal{L}_r $$

**Parameters**
*   $\sigma$: Controls the flatness of the sigmoid and indicates measurement noise magnitude [S1]. Not given in the sources.
*   $\lambda_e$: Weight for the Eikonal loss [S1]. Not given in the sources.
*   $\lambda_r$: Weight for the forgetting prevention term, adjusting the degree of keeping historical knowledge [S1]. Not given in the sources.

**Numbered Steps**
1.  Sample a point $\mathbf{x}_i$ along a sensor ray [S1].
2.  Calculate the projected signed distance $d_i$ from $\mathbf{x}_i$ to the beam endpoint (surface intersection) [S1].
3.  Compute the supervision label $l_i = S(d_i)$ [S1].
4.  Compute the network output $s_i = f_\theta(\mathbf{x}_i)$ [S1].
5.  Compute the predicted occupancy $o_i = S(s_i)$ [S1].
6.  Compute $\mathcal{L}_{bce}$ using $l_i$ and $o_i$ [S1].
7.  Compute the gradient $\nabla f_\theta(\mathbf{x}_i)$ via automatic differentiation [S1].
8.  Compute $\mathcal{L}_{eikonal}$ using the gradient norm [S1].
9.  Compute $\mathcal{L}_r$ using current parameters $\theta$, previous parameters $\theta^*$, and importance weights $\Omega$ [S1].
10. Combine terms to form $\mathcal{L}_{incr}$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def shine_mapping_loss(f_theta, x_batch, d_batch, theta_star, omega, sigma, lambda_e, lambda_r):
    # Sigmoid mapping: S(x) = 1 / (1 + exp(x / σ))
    def sigmoid(x, s):
        return 1.0 / (1.0 + math.exp(x / s))

    # 1. Supervision labels: l_i = S(d_i)
    l_batch = [sigmoid(d, sigma) for d in d_batch]

    # 2. Network outputs: s_i = f_theta(x_i)
    s_batch = [f_theta(x) for x in x_batch]

    # 3. Predicted occupancy: o_i = S(s_i)
    o_batch = [sigmoid(s, sigma) for s in s_batch]

    # 4. BCE Loss: L_bce = mean(l_i * log(o_i) + (1 - l_i) * log(1 - o_i))
    eps = 1e-7
    l_bce = sum(
        l * math.log(max(eps, min(1 - eps, o))) +
        (1 - l) * math.log(max(eps, min(1 - eps, 1 - o)))
        for l, o in zip(l_batch, o_batch)
    ) / len(l_batch)

    # 5. Eikonal Loss: L_eikonal = mean((||∇f_theta(x_i)||_2 - 1)^2)
    # compute_gradient is a standard automatic differentiation routine
    grad_norms = [math.sqrt(sum(g**2 for g in compute_gradient(f_theta, x))) for x in x_batch]
    l_eikonal = sum((n - 1.0)**2 for n in grad_norms) / len(grad_norms)

    # 6. Forgetting Prevention Loss: L_r = sum(Ω_i * (θ_i - θ*_i)^2)
    l_r = sum(w * (t - ts)**2 for w, t, ts in zip(omega, f_theta.parameters(), theta_star))

    # 7. Total Loss: L_incr = L_bce + λ_e * L_eikonal + λ_r * L_r
    return l_bce + lambda_e * l_eikonal + lambda_r * l_r
```

**Edge Cases and Pitfalls**
*   **Catastrophic Forgetting:** In incremental mapping, updating features with new data focuses only on reducing current loss, ignoring previous areas [S1]. The term $\mathcal{L}_r$ mitigates this by limiting update direction based on parameter sensitivity to previous data [S1].
*   **Precision:** The sigmoid mapping soft-truncates signed distance values, making precise SDF values far from the surface less impactful [S1].
*   **Importance Weights:** The exact computation of $\Omega_i$ is not detailed in the source, but it represents parameter importance for historical data [S1]. [G] In practice, this is often approximated using diagonal Fisher Information or gradient norms on a replay buffer.

## Operating characteristics
*   **Time Complexity:** Dominated by the forward pass of $f_\theta$ and the backward pass for automatic differentiation of the gradient $\nabla f_\theta$ [G]. The Eikonal term adds a gradient-of-gradient computation cost [G].
*   **Memory Complexity:** Requires storing the previous parameter snapshot $\theta^*$ and importance weights $\Omega$, increasing memory overhead compared to standard SDF training [G].
*   **Strengths:** Provides accurate supervision using direct range readings (LiDAR) rather than inferred depth [S1]. Effectively handles incremental mapping by preventing catastrophic forgetting [S1].
*   **Limitations:** Relies on the availability of projected signed distances (requires ray-surface intersection or similar geometric processing) [G]. Performance may degrade if $\sigma$ is not tuned to the specific noise level of the sensor [S1].
*   **When to use:** Large-scale 3D mapping using sparse hierarchical implicit neural representations with LiDAR data, specifically in incremental/online settings [S1].

## Background
The SHINE-Mapping Loss Function was introduced in the SHINE-Mapping paper, which proposes a large-scale 3D mapping system using sparse hierarchical implicit neural representations [S1]. It was developed to address the limitations of replay-based methods in large-scale implicit incremental mapping, where storing all previous data is infeasible [S1]. The method builds on the principle that range sensors provide accurate range measurements, allowing for direct supervision signals [S1].

## Sources
[S1] SHINE-Mapping: Large-Scale 3D Mapping Using Sparse Hierarchical Implicit Neural Representations, https://doi.org/10.1109/icra48891.2023.10160907, fetched 2026-10-26
