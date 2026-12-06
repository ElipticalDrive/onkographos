# Multi-view Consistency and Scoring

Also called: Multi-view Densification, Multi-view Scoring

## Overview
Multi-view Consistency and Scoring is a family of training strategies for 3D Gaussian Splatting that uses photometric discrepancies across multiple camera viewpoints to guide densification [S1]. Unlike standard single-view gradient criteria, these methods accumulate loss or alpha-weighted errors across sampled views to adjust densification thresholds or identify high-error regions [S1]. This approach helps 3D Gaussians fit each view better and capture finer scene details by selectively increasing density in multi-view overlapped regions [S1].

## Shared principles
Builds on [Densification Strategy](6234-densification-strategy.md), which evaluates per-Gaussian metrics to trigger splitting, cloning, or pruning based on accumulated gradients and scale thresholds.

## Subtopics

### [Multi-view Alpha-based Densification and Pruning](15406-multi-view-alpha-based-densification-and-pruning.md)
Replaces single-view gradient criteria with multi-view consistency metrics to guide densification and pruning by accumulating alpha-weighted reconstruction errors across sampled viewpoints.

### [Multi-View Consistency Scoring for Densification](15464-multi-view-consistency-scoring-for-densification.md)
Computes per-Gaussian scores based on multi-view photometric consistency to guide densification and pruning by aggregating loss information across multiple camera views to identify persistent reconstruction errors.

### Multi-view augmented densification
#### definition
A densification module that adjusts the densification threshold based on multi-view discrepancies to help 3D Gaussians fit each view better and capture finer scene details [S1].
#### step
When the measured discrepancies between views become large, increase the densification effect by adding half of the original densification threshold ($\beta/2$) to the active threshold [S1].
#### parameter
$\tau$ (tau): A predefined hyperparameter that adjusts the extent of the discrepancy measured between each camera view [S1].
$\beta$ (beta): The original baseline threshold used for standard Gaussian densification [S1].
#### pitfall
The method relies on a Heaviside step function to gate the discrepancy calculation, returning 1 if the input is $\ge 0$, which prevents negative discrepancy values from triggering densification [S1].

## Background
The concept was introduced in MVGS (Multi-view-regulated Gaussian Splatting for Novel View Synthesis) [S1]. It proposes a multi-view augmented densification module and a cross-ray densification strategy to help 3D Gaussians fit each view better and capture finer scene details by increasing density in multi-view overlapped regions [S1].

## Sources
[S1] MVGS: Multi-view-regulated Gaussian Splatting for Novel View Synthesis, https://doi.org/10.48550/arXiv.2410.02103, fetched 2026-11-03

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def multi_view_alpha_densification_pruning(gaussians, cameras, gt_images, 
                                          N_cam=6, tau_plus=0.1, tau_minus=0.01,
                                          q_tau_plus=0.6, q_tau_minus=0.1, 
                                          o_min=0.01, lambda_loss=0.2, tau_grad=0.0002, scale_threshold=0.01):
    """
    Performs multi-view alpha-based densification and pruning.
    
    Args:
        gaussians: List of Gaussian objects with attributes:
                   - mu: position (3,)
                   - Sigma: covariance matrix (3,3)
                   - o: opacity (scalar)
                   - SH: spherical harmonics coefficients
                   - grad_norm: accumulated positional gradient norm (scalar)
                   - scale: scale magnitude (scalar)
        cameras: List of camera objects with attributes:
                 - t: position (3,)
                 - v: viewing direction (3,)
                 - image: ground truth image (H, W, 3)
        gt_images: List of ground truth images corresponding to cameras.
        N_cam: Number of cameras to sample.
        tau_plus: Threshold for poor reconstruction.
        tau_minus: Threshold for good reconstruction.
        q_tau_plus: Quantile for importance score (densification).
        q_tau_minus: Quantile for pruning score.
        o_min: Minimum opacity threshold.
        lambda_loss: Weight for DSSIM in loss.
        tau_grad: Gradient threshold for base masks.
        scale_threshold: Scale threshold for split mask.
        
    Returns:
        updated_gaussians: List of Gaussian objects after modification.
    """
    
    # Step 1: Stratified Camera Sampling
    # Estimate scene center x*
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for cam in cameras:
        v = np.array(cam.v)
        P = np.eye(3) - np.outer(v, v)
        A += P
        b += P @ np.array(cam.t)
    x_star = np.linalg.solve(A, b)
    
    # Transform to spherical coordinates
    spherical_data = []
    for cam in cameras:
        r = np.array(cam.t) - x_star
        theta = math.atan2(r[1], r[0])
        phi = math.asin(r[2] / np.linalg.norm(r))
        rho = np.linalg.norm(r)
        spherical_data.append({'cam': cam, 'theta': theta, 'phi': phi, 'rho': rho})
        
    # Discretize angular space and sample
    M_theta, M_phi = 10, 10
    bins = {}
    for item in spherical_data:
        bin_idx = (int((item['theta'] + math.pi) / (2 * math.pi) * M_theta),
                   int((item['phi'] + math.pi / 2) / math.pi * M_phi))
        bins.setdefault(bin_idx, []).append(item)
        
    sampled_cameras = []
    for group in bins.values():
        sampled_cameras.append(np.random.choice(group))
    np.random.shuffle(sampled_cameras)
    sampled_cameras = sampled_cameras[:N_cam]
    
    # Step 2 & 3: Render, Compute Loss, and Generate Metric Maps
    importance_scores = np.zeros(len(gaussians))
    pruning_scores = np.zeros(len(gaussians))
    
    for cam in sampled_cameras:
        # Render image C from current gaussians using cam [G]
        # Sources do not provide rasterization details; standard 3DGS forward pass is used [G]
        C = render_gaussians(gaussians, cam)
        
        # Compute photometric loss
        L1_loss = np.abs(C - np.array(cam.image))
        DSSIM_loss = compute_dssim(C, np.array(cam.image))
        L = (1 - lambda_loss) * L1_loss + lambda_loss * DSSIM_loss
        
        # Generate metric maps
        M_plus = (L > tau_plus).astype(float)
        M_minus = (L < tau_minus).astype(float)
        
        # Step 4: Multi-view Alpha-Weighted Error Accumulation
        for i, g in enumerate(gaussians):
            # Compute alpha map for Gaussian i
            alpha_map = compute_gaussian_alpha_map(g, cam)
            
            # Accumulate importance score for poor reconstruction regions
            importance_scores[i] += np.sum(alpha_map * M_plus)
            
            # Accumulate pruning score for well-reconstructed regions weighted by loss
            pruning_scores[i] += np.sum(L * alpha_map * M_minus)
            
    # Step 5: Compute Densification Masks
    M_clone_base = [g.grad_norm > tau_grad for g in gaussians]
    M_split_base = [g.grad_norm > tau_grad and g.scale > scale_threshold for g in gaussians]
    q_plus_val = np.quantile(importance_scores, q_tau_plus)
    
    M_clone = [M_clone_base[i] and importance_scores[i] > q_plus_val for i in range(len(gaussians))]
    M_split = [M_split_base[i] and importance_scores[i] > q_plus_val for i in range(len(gaussians))]
    
    # Step 6: Compute Pruning Mask
    q_minus_val = np.quantile(pruning_scores, q_tau_minus)
    M_prune = [(gaussians[i].o < o_min) and (pruning_scores[i] > q_minus_val) for i in range(len(gaussians))]
    
    # Step 7: Execute Modifications
    updated_gaussians = []
    for i, g in enumerate(gaussians):
        if M_prune[i]:
            continue
        elif M_clone[i]:
            g_clone = clone_gaussian(g)
            updated_gaussians.append(g)
            updated_gaussians.append(g_clone)
        elif M_split[i]:
            g1, g2 = split_gaussian(g)
            updated_gaussians.append(g1)
            updated_gaussians.append(g2)
        else:
            updated_gaussians.append(g)
            
    return updated_gaussians

def compute_gaussian_alpha_map(g, cam):
    # Sources do not provide rasterization details; standard 3DGS forward pass is used [G]
    pass

def compute_dssim(C, C_gt):
    # Structural Similarity Index computation [G]
    pass

def render_gaussians(gaussians, cam):
    # Standard 3DGS rasterization [G]
    pass

def clone_gaussian(g):
    # Clones Gaussian g with perturbation [G]
    pass

def split_gaussian(g):
    # Splits Gaussian g into two smaller Gaussians [G]
    pass
```
