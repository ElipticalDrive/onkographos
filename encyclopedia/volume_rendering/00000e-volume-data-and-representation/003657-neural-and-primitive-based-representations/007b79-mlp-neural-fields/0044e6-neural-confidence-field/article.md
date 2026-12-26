# Neural Confidence Field

Also called: Confidence Measurement and Loss

## Overview
The Neural Confidence Field is a confidence prediction module constructed on top of a NeRF that outputs a scalar confidence score $\zeta(\mathbf{x}, \mathbf{d})$ for a 3D location $\mathbf{x}$ and viewing direction $\mathbf{d}$ [S1]. It addresses pose optimization in incremental settings by weighting the NeRF loss by pose confidence and per-ray loss by ray confidence, leveraging the intuition that camera motions in videos are smooth [S1]. Unlike standard NeRF which assumes known poses, this method builds on [MLP Neural Fields](3854-mlp-neural-fields.md) by adding a confidence head that is trained to match the exponential of the photometric error, allowing the system to distinguish between reliable and unreliable observations [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D spatial coordinate $\mathbf{x}$ and viewing direction $\mathbf{d}$ [S1].
*   **Output:** Scalar confidence $\zeta(\mathbf{x}, \mathbf{d}) \in [0, 1]$ [S1].

**Data Structures:**
*   **Neural Confidence Field:** An extension of the base NeRF MLP that shares the same feature encoding and hidden layers [S1].
*   **Confidence Head:** One fully-connected layer appended to the feature vector, followed by a sigmoid activation $\sigma_{sig}(z) = \frac{1}{1+e^{-z}}$ [S1].
*   **Pose Confidence Buffer:** A scalar $\zeta_{\mathbf{P}_i}$ per pose $\mathbf{P}_i$, initialized to 1 for $\mathbf{P}_1$ and 0 for all others [S1].

**Parameters:**
*   $\tau$: Temperature parameter for the confidence loss calculation [S1].
*   $\beta$: Momentum parameter for pose confidence update. Value: 0.9 [S1].

**Numbered Steps:**

1.  **Feature Extraction:** Given a point $\mathbf{x}$ and direction $\mathbf{d}$, pass through the base NeRF network to obtain the feature vector $\mathbf{h}$ [S1].
2.  **Confidence Prediction:** Compute the raw confidence logit $z = W_c \mathbf{h} + b_c$ using the confidence head weights $W_c, b_c$ [S1]. Apply sigmoid to get $\zeta(\mathbf{x}, \mathbf{d}) = \sigma_{sig}(z)$ [S1].
3.  **Ray Confidence Aggregation:** Compute the confidence for a ray $r$ parameterized by $z \in [z_{near}, z_{far}]$ as:
    $$
    \zeta_r = \frac{\left(\int_{z_{near}}^{z_{far}} P(z) dz\right) \left(\int_{z_{near}}^{z_{far}} P(z) \zeta(\mathbf{r}(z), \mathbf{d}) dz\right)}{\int_{z_{near}}^{z_{far}} P(z) dz} + \left(1 - \int_{z_{near}}^{z_{far}} P(z) dz\right) \frac{\int_{z_{near}}^{z_{far}} \zeta(\mathbf{r}(z), \mathbf{d}) dz}{\int_{z_{near}}^{z_{far}} P(z) dz}
    $$
    where $P(z) = T(z)\sigma(\mathbf{r}(z))$ is the probability of the ray terminating at depth $z$, and $T(z)$ is the accumulated transmittance [S1]. The first term dominates for opaque pixels; the second for transparent pixels [S1].
4.  **Confidence Loss Calculation:** Compute the photometric error $E$ between the rendered color and the ground truth image [S1]. Calculate the confidence loss:
    $$
    L_{conf} = \| e^{-E/\tau} - \zeta_r \|^2
    $$
    Gradients for $L_{conf}$ are stopped before the NeRF parameters $\Theta$ and poses $\mathbf{P}$; only the confidence head is updated [S1].
5.  **Pose Confidence Update:** For each pose $\mathbf{P}_i$, sample $B$ rays $\{\mathbf{r}^j_i\}_{j=1}^B$ [S1]. Update the pose confidence $\zeta^t_{\mathbf{P}_i}$ using exponential moving average:
    $$
    \zeta^t_{\mathbf{P}_i} = \beta \zeta^{t-1}_{\mathbf{P}_i} + (1 - \beta) \frac{1}{B} \sum_{j=1}^B \zeta^{\mathbf{r}^j_i}
    $$
    Initialization: $\zeta^0_{\mathbf{P}_1} = 1$, $\zeta^0_{\mathbf{P}_i} = 0$ for $i > 1$ [S1].
6.  **Joint Optimization:** Compute the total loss $L_{all} = L_{NeRF} + L_{Pose} + L_{conf}$ [S1].
    *   $L_{NeRF}$ (gradient w.r.t $\Theta$): Weighted by pose confidence $\zeta_{\mathbf{P}_i}$ [S1].
    *   $L_{Pose}$ (gradient w.r.t $\mathbf{P}_i$): Per-ray loss weighted by ray confidence $\zeta_r$ [S1].
    *   $L_{conf}$: Trains the confidence head only [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def confidence_head_forward(features, weights, bias):
    """Step 2: Confidence Prediction."""
    z = sum(w * f for w, f in zip(weights, features)) + bias
    return 1.0 / (1.0 + math.exp(-z))

def aggregate_ray_confidence(z_vals, sigma, transmittance, conf_per_sample):
    """Step 3: Ray Confidence Aggregation."""
    dists = [z_vals[i+1] - z_vals[i] for i in range(len(z_vals)-1)]
    P = [t * s * d for t, s, d in zip(transmittance, sigma, dists)]
    sum_P = sum(P)
    sum_P_conf = sum(p * c for p, c in zip(P, conf_per_sample))
    sum_conf = sum(conf_per_sample)
    sum_P = max(sum_P, 1e-6)
    term1 = sum_P_conf / sum_P
    term2 = (1.0 - sum(P)) * (sum_conf / sum_P)
    return term1 + term2

def update_pose_confidence(pose_confidence, beta, ray_confs_for_pose):
    """Step 5: Pose Confidence Update."""
    mean_conf = sum(ray_confs_for_pose) / len(ray_confs_for_pose)
    return beta * pose_confidence + (1.0 - beta) * mean_conf

def neural_confidence_field_step(base_nerf_forward, conf_weights, conf_bias,
                                 rays, gt_images, tau, beta, pose_confidence, pose_indices):
    """Steps 1, 4, 6: Feature extraction, Loss calculation, Joint optimization."""
    # [G] base_nerf_forward returns (color, sigma, transmittance, z_vals, features)
    color, sigma, transmittance, z_vals, features = base_nerf_forward(rays)
    
    conf_per_sample = [confidence_head_forward(f, conf_weights, conf_bias) for f in features]
    ray_conf = aggregate_ray_confidence(z_vals, sigma, transmittance, conf_per_sample)
    
    error = sum((c - g)**2 for c, g in zip(color, gt_images)) / len(color)
    target_conf = math.exp(-error / tau)
    l_conf = (target_conf - ray_conf)**2
    
    # Aggregate ray confidence per pose for update
    pose_ray_confs = [[] for _ in pose_confidence]
    for i, p_idx in enumerate(pose_indices):
        pose_ray_confs[p_idx].append(ray_conf[i])
        
    new_pose_confidence = []
    for i, p_conf in enumerate(pose_confidence):
        if pose_ray_confs[i]:
            new_pose_confidence.append(update_pose_confidence(p_conf, beta, pose_ray_confs[i]))
        else:
            new_pose_confidence.append(p_conf)
            
    # [G] Optimizer updates only conf_weights and conf_bias; gradients to NeRF parameters and poses are explicitly blocked
    return l_conf, color, ray_conf, new_pose_confidence
```

**Edge Cases and Pitfalls:**
*   **Initialization:** Pose confidence must be initialized with the first pose at 1 and others at 0 to bootstrap the incremental optimization [S1].
*   **Gradient Stopping:** The confidence loss $L_{conf}$ must not backpropagate to NeRF parameters $\Theta$ or poses $\mathbf{P}$, otherwise it interferes with the primary rendering and pose optimization objectives [S1].
*   **Transparent Pixels:** The aggregation formula handles transparent pixels differently than opaque ones; ignoring the second term leads to incorrect confidence for semi-transparent regions [S1].

## Operating characteristics
*   **Time Complexity:** Adds minimal overhead to standard NeRF training, requiring only one additional forward pass for the confidence head and an aggregation step per ray [S1].
*   **Memory Complexity:** Constant overhead for the confidence head weights and the pose confidence buffer (size $N$ for $N$ poses) [S1].
*   **Strengths:** Enables joint optimization of poses and radiance fields from unstructured video without initial pose estimates, mitigating fragmentation issues common in incremental SfM [S1].

## Background
The Neural Confidence Field was introduced in the ICON (Incremental CONfidence) paper by Wang et al. (2021b) [S1]. It addresses the "fragmentation" problem in incremental NeRF optimization, where incorrect pose initialization leads to disjointed 3D representations [S1]. The method draws inspiration from trial-and-error registration mechanisms in incremental Structure-from-Motion (SfM) [S1]. It builds on the principles of [MLP Neural Fields](3854-mlp-neural-fields.md) by extending the output space to include confidence metrics [S1].

## Sources
[S1] ICON: Incremental CONfidence for Joint Pose and Radiance Field Optimization, https://doi.org/10.1109/cvpr52733.2024.00517, fetched 2026-10-26
