# Hybrid 2D/3D Registration Optimization Pipeline

Also called: Net+GradNCC, Two-Stage Similarity Optimization

## Overview
This method is a two-stage optimization pipeline for 2D/3D registration that first minimizes a differentiable network similarity loss ($L_N$) for global convergence, then switches to a traditional Gradient-based Normalized Cross-Correlation (Grad-NCC) loss ($L_{GNNC}$) for local refinement [S1]. It addresses the trade-off where network-based losses are less sensitive to local textures than traditional image-based methods like Grad-NCC [S1]. By combining these, it leverages the global search capability of the network and the local precision of Grad-NCC [S1].

## How it works
**Inputs:**
*   Ground-truth 3D volume $V_{CT}$ and its segmentation $V_{Seg}$ [S1].
*   Target 2D image (e.g., X-ray or Digitally Reconstructed Radiograph, DRR) [S1].
*   Initial pose parameters $\theta$ (rotation and translation components) [S1].

**Outputs:**
*   Optimized pose parameters $\theta$ [S1].

**Data Structures:**
*   Pose parameters $\theta$: Represented as rotation and translation components [S1].
*   Loss values: $L_N$ (network similarity loss) and $L_{GNNC}$ (Grad-NCC loss) [S1].
*   Convergence metrics: Standard deviation of the loss over the last 10 iterations, denoted $std_{L_N}$ and $std_{L_{GNNC}}$ [S1].

**Steps:**
1.  **Stage 1: Network Loss Optimization**
    *   Initialize pose parameters $\theta$ [S1].
    *   Optimize $\theta$ by minimizing $L_N$ using Stochastic Gradient Descent (SGD) [S1].
    *   Use a cyclic learning rate between $1e-6$ and $1e-4$ every 100 steps with momentum 0.9 [S1].
    *   Monitor convergence by calculating $std_{L_N}$ over the last 10 iterations [S1].
    *   If $std_{L_N} < 3 \times 10^{-3}$, switch to Stage 2 [S1].
2.  **Stage 2: Grad-NCC Optimization**
    *   Optimize $\theta$ by minimizing $L_{GNNC}$ using SGD [S1].
    *   Use a cyclic learning rate between $1e-3$ and $3e-3$ with momentum 0.9 [S1].
    *   Monitor convergence by calculating $std_{L_{GNNC}}$ over the last 10 iterations [S1].
    *   Stop when $std_{L_{GNNC}} < 1 \times 10^{-5}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def standard_deviation(values):
    if len(values) < 2: return 0.0
    mean = sum(values) / len(values)
    return (sum((x - mean) ** 2 for x in values) / len(values)) ** 0.5

def compute_network_loss(V_Seg, target_image, theta):
    # Computes differentiable network similarity loss L_N via DRR generation [G]
    pass

def compute_grad_ncc_loss(V_CT, target_image, theta):
    # Computes differentiable Grad-NCC loss L_GNNC via DRR generation [G]
    pass

def hybrid_registration(V_CT, V_Seg, target_image, initial_theta):
    theta = initial_theta.clone()
    # Stage 1: Network Loss Optimization
    lr_min, lr_max, lr_period = 1e-6, 1e-4, 100
    momentum = 0.9
    velocity = 0.0
    L_N_history = []
    for step in range(100000):
        lr = lr_min + (lr_max - lr_min) * (0.5 * (1 + abs((step % lr_period) / (lr_period / 2) - 1)))
        L_N = compute_network_loss(V_Seg, target_image, theta)
        grad = torch.autograd.grad(L_N, theta, retain_graph=True)[0]
        velocity = momentum * velocity + grad
        theta.data -= lr * velocity
        L_N_history.append(L_N.item())
        if len(L_N_history) >= 10:
            if standard_deviation(L_N_history[-10:]) < 3e-3:
                break

    # Stage 2: Grad-NCC Optimization
    lr_min, lr_max = 1e-3, 3e-3
    velocity = 0.0
    L_GNNC_history = []
    for step in range(10000):
        lr = lr_min + (lr_max - lr_min) * (0.5 * (1 + abs((step % lr_period) / (lr_period / 2) - 1)))
        L_GNNC = compute_grad_ncc_loss(V_CT, target_image, theta)
        grad = torch.autograd.grad(L_GNNC, theta, retain_graph=True)[0]
        velocity = momentum * velocity + grad
        theta.data -= lr * velocity
        L_GNNC_history.append(L_GNNC.item())
        if len(L_GNNC_history) >= 10:
            if standard_deviation(L_GNNC_history[-10:]) < 1e-5:
                break
    return theta
```

**Parameters:**
*   **Stage 1 Learning Rate:** Cyclic between $1e-6$ and $1e-4$ every 100 steps [S1].
*   **Stage 1 Momentum:** 0.9 [S1].
*   **Stage 1 Convergence Threshold:** $std_{L_N} < 3 \times 10^{-3}$ [S1].
*   **Stage 2 Learning Rate:** Cyclic between $1e-3$ and $3e-3$ [S1].
*   **Stage 2 Momentum:** 0.9 [S1].
*   **Stage 2 Convergence Threshold:** $std_{L_{GNNC}} < 1 \times 10^{-5}$ [S1].

**Edge Cases and Pitfalls:**
*   The switch criterion relies on the standard deviation of the loss over the last 10 iterations [S1].
*   If the loss oscillates significantly, the switch may not trigger correctly [S1].
*   The method assumes the network loss $L_N$ is differentiable with respect to the pose parameters [S1].

## Subtopics

### [Gradient Descent Registration via ZNCC](9913-gradient-descent-registration-via-zncc.md)
This method performs 6 Degrees of Freedom (DoF) slice-to-volume registration by minimizing the negative Zero-Normalized Cross-Correlation (ZNCC) between a fixed Digitally Reconstructed Radiograph (DRR) and a moving DRR using gradient descent. It serves as the local refinement stage of the Hybrid 2D/3D Registration Optimization Pipeline, leveraging the locally convex loss landscape of ZNCC to converge quickly from random initializations. Unlike the global network-based loss ($L_N$) in its parent pipeline, this method relies on traditional gradient descent with momentum, requiring differentiable DRR generation to compute gradients with respect to pose parameters.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Tested on 150 simulation studies using 17 full-body CT scans from the NIH Cancer dataset [S1]. Also tested on 100 registrations from 10 real X-ray images from a cadaver specimen [S1].
*   **Hardware:** Not given in the sources [S1].
*   **Strengths:** Combines the global convergence of network-based methods with the local precision of Grad-NCC [S1].
*   **Limitations:** Requires differentiable DRR generation for the Grad-NCC stage [S1].

## Background
The method was introduced in "Generalizing Spatial Transformers to Projective Geometry with Applications to 2D/3D Registration" [S1]. It builds on the idea that network-based losses are less sensitive to local textures compared to traditional image-based methods like Grad-NCC [S1]. The pipeline was implemented using PyTorch [S1].

## Sources
[S1] Generalizing Spatial Transformers to Projective Geometry with Applications to 2D/3D Registration, https://arxiv.org/abs/2003.10987v1, fetched 2026-10-26
