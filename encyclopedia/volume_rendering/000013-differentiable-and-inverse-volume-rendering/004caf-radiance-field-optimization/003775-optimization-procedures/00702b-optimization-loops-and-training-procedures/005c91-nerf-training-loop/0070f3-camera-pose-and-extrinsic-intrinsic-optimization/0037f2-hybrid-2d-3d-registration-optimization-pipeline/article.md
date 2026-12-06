# Hybrid 2D/3D Registration Optimization Pipeline

Also called: Net+GradNCC, Two-Stage Similarity Optimization

## Overview
This method is a two-stage optimization pipeline for 2D/3D registration that minimizes a differentiable network similarity loss ($L_N$) for global convergence, then switches to a traditional Gradient-based Normalized Cross-Correlation (Grad-NCC) loss ($L_{GNNC}$) for local refinement [S1]. It addresses the trade-off where network-based losses are less sensitive to local textures than traditional methods but may lack fine-grained convergence [S1]. By combining these, it leverages the global search capability of the network and the local precision of Grad-NCC.

## How it works
**Inputs:**
*   Ground-truth 3D volume $V_{CT}$ and its segmentation $V_{Seg}$ [S1].
*   Target 2D image (e.g., X-ray or Digitally Reconstructed Radiograph, DRR) [S1].
*   Initial pose parameters $\theta$ (rotation and translation) [S1].

**Outputs:**
*   Optimized pose parameters $\theta$ [S1].

**Data Structures:**
*   Pose parameters $\theta$: Represented as rotation and translation components. In the simulation study, rotation is sampled from $N(0, 15)$ degrees and translation from $N(0, 30)$ mm [S1].
*   Loss values: $L_N$ (network loss) and $L_{GNNC}$ (Grad-NCC loss) [S1].
*   Convergence metrics: Standard deviation of loss over the last 10 iterations, denoted $std_{L_N}$ and $std_{L_{GNNC}}$ [S1].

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
def hybrid_registration(V_CT, V_Seg, target_image, initial_theta):
    # Stage 1: Network Loss Optimization
    theta = initial_theta
    optimizer = SGD(params=[theta], lr=1e-4, momentum=0.9) # Cyclic LR handled by scheduler
    
    for step in range(100000): # Up to 100k iterations as per training
        # Compute network loss L_N
        L_N = compute_network_loss(V_Seg, target_image, theta)
        
        # Backpropagate and update
        optimizer.zero_grad()
        L_N.backward()
        optimizer.step()
        
        # Check convergence for Stage 1
        if step >= 10:
            std_L_N = standard_deviation(L_N_history[-10:])
            if std_L_N < 3e-3:
                break
    
    # Stage 2: Grad-NCC Optimization
    optimizer = SGD(params=[theta], lr=3e-3, momentum=0.9) # Cyclic LR handled by scheduler
    
    for step in range(10000): # Sufficient iterations for local refinement
        # Compute Grad-NCC loss L_GNNC
        L_GNNC = compute_grad_ncc_loss(V_CT, target_image, theta)
        
        # Backpropagate and update
        optimizer.zero_grad()
        L_GNNC.backward()
        optimizer.step()
        
        # Check convergence for Stage 2
        if step >= 10:
            std_L_GNNC = standard_deviation(L_GNNC_history[-10:])
            if std_L_GNNC < 1e-5:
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
*   The switch criterion relies on the standard deviation of the loss over the last 10 iterations. If the loss oscillates significantly, the switch may not trigger correctly [S1].
*   The method assumes the network loss $L_N$ is differentiable with respect to the pose parameters [S1].

## Subtopics

### [Gradient Descent Registration via ZNCC](9913-gradient-descent-registration-via-zncc.md)
This method performs 6 Degrees of Freedom (DoF) slice-to-volume registration by minimizing the negative Zero-Normalized Cross-Correlation (ZNCC) between a fixed Digitally Reconstructed Radiograph (DRR) and a moving DRR using gradient descent. It serves as the local refinement stage of the Hybrid 2D/3D Registration Optimization Pipeline, leveraging the locally convex loss landscape of ZNCC to converge quickly from random initializations. Unlike the global network-based loss ($L_N$) in its parent pipeline, this method relies on traditional gradient descent with momentum, requiring differentiable DRR generation to compute gradients with respect to pose parameters.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Tested on 150 simulation studies using 17 full-body CT scans from the NIH Cancer dataset [S1]. Also tested on 100 registrations from 10 real X-ray images from a cadaver specimen [S1].
*   **Hardware:** Not given in the sources.
*   **Strengths:** Combines the global convergence of network-based methods with the local precision of Grad-NCC [S1].
*   **Limitations:** Requires differentiable DRR generation for the Grad-NCC stage [S1].

## Background
The method was introduced in "Generalizing Spatial Transformers to Projective Geometry with Applications to 2D/3D Registration" [S1]. It builds on the idea that network-based losses are less sensitive to local textures compared to traditional image-based methods like Grad-NCC [S1]. The pipeline was implemented using PyTorch [S1].

## Sources
[S1] Generalizing Spatial Transformers to Projective Geometry with Applications to 2D/3D Registration, https://arxiv.org/abs/2003.10987v1, fetched 2026-10-26
