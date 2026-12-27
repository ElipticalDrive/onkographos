# Two-Stage Training for Learnable Proposer


## Overview
This method solves the chicken-and-egg problem in differentiable volume rendering where training a learnable proposer requires a high-quality fine network to provide useful gradients, but the fine network requires informative samples from a good proposer to converge [S1, unofficial]. It sets itself apart from joint training approaches by decoupling the proposer's initialization from the fine network's optimization, ensuring the proposer learns to mimic a robust heuristic baseline before end-to-end refinement [S1, unofficial].

## How it works
**Inputs:**
- Training images and camera poses [S1, unofficial].
- A scene representation parameterized by three networks: Coarse network ($N_c$), Fine network ($N_f$), and Proposer ($P$) [S1, unofficial].
- A heuristic proposer ($P_h$) that generates samples using a fixed strategy (e.g., uniform or stratified sampling) [S1, unofficial].

**Outputs:**
- Optimized parameters for $N_c$, $N_f$, and $P$ [S1, unofficial].
- Rendered images with reduced variance and improved quality compared to joint training [S1, unofficial].

**Data Structures:**
- **Proposals:** Sets of 1D coordinates along rays. Let $S_h$ be the set of samples from the heuristic proposer and $S_p$ be the set of samples from the learnable proposer [S1, unofficial].
- **Losses:**
  - Reconstruction loss $\mathcal{L}_{\text{rec}}$ (e.g., MSE between rendered and ground truth colors) [S1, unofficial].
  - Proposal matching loss $\mathcal{L}_{\text{match}}$ (sum of L2 distances between matched proposals) [S1, unofficial].

**Numbered Steps:**

1. **Stage 1: Heuristic Supervision**
   1. Train $N_c$ and $N_f$ using the heuristic proposer $P_h$ to generate samples. This is identical to vanilla NeRF training [S1, unofficial].
   2. Simultaneously train the learnable proposer $P$ [S1, unofficial].
   3. For each ray, obtain the set of heuristic samples $S_h$ and the set of learned samples $S_p$ [S1, unofficial].
   4. Match $S_p$ to $S_h$ in a greedy fashion to minimize computational cost [S1, unofficial].
   5. Compute $\mathcal{L}_{\text{match}} = \sum \|s_h - s_p\|^2$ for matched pairs [S1, unofficial].
   6. Update $P$ to minimize $\mathcal{L}_{\text{match}}$, effectively making $P$ mimic $P_h$ [S1, unofficial].
   7. At the end of Stage 1, $N_c$ and $N_f$ are equivalent to those trained in vanilla NeRF, and $P$ has learned to predict similar proposal distributions [S1, unofficial].

2. **Stage 2: End-to-End Refinement**
   1. Swap $P_h$ with the learned proposer $P$. The fine network $N_f$ now receives samples from $P$ [S1, unofficial].
   2. Train the entire system ($N_c, N_f, P$) end-to-end [S1, unofficial].
   3. Compute the total loss:
      $$ \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rec}}(N_f) + \lambda \mathcal{L}_{\text{rec}}(N_c) $$
      where $\mathcal{L}_{\text{rec}}(N_f)$ is the reconstruction loss of the fine network and $\mathcal{L}_{\text{rec}}(N_c)$ is the reconstruction loss of the coarse network [S1, unofficial].
   4. The coarse network $N_c$ is optimized to minimize its own reconstruction loss while also producing features that enable $P$ to provide informative samples to $N_f$ [S1, unofficial].
   5. The fine network $N_f$ is optimized to minimize its reconstruction loss based on the samples provided by $P$ [S1, unofficial].

**Parameters:**
- **Training Duration:** The number of SGD steps in Stage 1 equals the number of steps in Stage 2. The total training time is kept constant for fair comparison with vanilla NeRF [S1, unofficial].
- **$\lambda$:** Weight for the coarse network reconstruction loss. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Joint Training Failure:** Training $N_c$, $P$, and $N_f$ jointly from scratch can fail to reach good performance or fail badly (e.g., -5 PSNR on Blender: Ship) due to weak supervision (only final ray color) [S1, unofficial].
- **Greedy Matching:** The greedy matching in Stage 1 is used for speed but may not be globally optimal; however, it is sufficient for mimicking the heuristic proposer [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

def sample_rays(images, poses, batch_size):
    """Selects a random batch of rays from the training dataset."""
    # Implementation depends on dataset loader; returns rays with .gt_color
    pass

def compute_reconstruction_loss(rendered_color, gt_color):
    """Computes MSE between rendered and ground truth colors."""
    return torch.mean((rendered_color - gt_color) ** 2)

def greedy_match_1d(samples_p, samples_h):
    """Greedy 1D matching: sorts both sets along the ray and matches i-th to i-th."""
    sorted_p, _ = torch.sort(samples_p)
    sorted_h, _ = torch.sort(samples_h)
    return sorted_p, sorted_h

def train_two_stage_neRF(images, poses, N_c, N_f, P, P_h, num_steps_per_stage, lr=1e-4):
    optimizer_P = optim.Adam(P.parameters(), lr=lr)
    optimizer_Nc = optim.Adam(N_c.parameters(), lr=lr)
    optimizer_Nf = optim.Adam(N_f.parameters(), lr=lr)

    # Stage 1: Heuristic Supervision
    for step in range(num_steps_per_stage):
        rays = sample_rays(images, poses, batch_size=32)
        
        # Train Nc and Nf with heuristic proposer (vanilla NeRF update)
        samples_h = P_h(rays)
        color_h = N_f(samples_h)
        loss_rec_f = compute_reconstruction_loss(color_h, rays.gt_color)
        loss_rec_f.backward()
        optimizer_Nc.step()
        optimizer_Nf.step()
        optimizer_Nc.zero_grad()
        optimizer_Nf.zero_grad()
        
        # Train P to mimic P_h
        samples_p = P(rays)
        aligned_p, aligned_h = greedy_match_1d(samples_p, samples_h)
        loss_match = compute_reconstruction_loss(aligned_p, aligned_h)
        loss_match.backward()
        optimizer_P.step()
        optimizer_P.zero_grad()

    # Stage 2: End-to-End Refinement
    for step in range(num_steps_per_stage):
        rays = sample_rays(images, poses, batch_size=32)
        
        # Fine network receives samples from learned proposer P
        samples_p = P(rays)
        color_f = N_f(samples_p)
        loss_rec_f = compute_reconstruction_loss(color_f, rays.gt_color)
        
        # Coarse network optimization
        # Source does not specify if coarse uses P or P_h in Stage 2.
        # We assume P replaces the sampler for consistency, or P_h is kept.
        # Standard practice uses P for both; we follow P for both here.
        samples_c = P(rays)
        color_c = N_c(samples_c)
        loss_rec_c = compute_reconstruction_loss(color_c, rays.gt_color)
        
        # Total loss prevents divergence
        loss_total = loss_rec_f + loss_rec_c
        loss_total.backward()
        
        optimizer_Nc.step()
        optimizer_Nf.step()
        optimizer_P.step()
        optimizer_Nc.zero_grad()
        optimizer_Nf.zero_grad()
        optimizer_P.zero_grad()
```

## Subtopics

### Importance Prediction
The proposer can predict importance scores for samples to reduce computational burden by querying the fine network only on important samples. This is done by regressing an additional set of scalars using the same mechanism as proposal generation [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Total training time is kept constant compared to vanilla NeRF, as the two stages are equal in duration [S1, unofficial].
- **Memory Complexity:** Requires storing parameters for $N_c$, $N_f$, and $P$, plus intermediate gradients. No significant additional memory overhead compared to vanilla NeRF [S1, unofficial].
- **Strengths:** Avoids the failure modes of joint training by providing a stable initialization for the proposer [S1, unofficial].
- **Limitations:** Requires two distinct training phases, which may complicate the training pipeline [S1, unofficial].
- **When to use:** When joint training of a learnable proposer fails to converge or yields poor results [S1, unofficial].
- **When not to use:** When computational resources are extremely limited and the overhead of two stages is prohibitive, or when a heuristic proposer is sufficient [S1, unofficial].

## Background
The method draws inspiration from two-stage object detectors like Faster R-CNN, noting that while object detection typically trains proposal networks with full bounding box supervision, NeRF lacks such annotations [S1, unofficial]. In NeRF, the heuristic proposer serves as a proxy supervisor in Stage 1 to alleviate training difficulties caused by weak supervision [S1, unofficial].

## Sources
[S1] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)
