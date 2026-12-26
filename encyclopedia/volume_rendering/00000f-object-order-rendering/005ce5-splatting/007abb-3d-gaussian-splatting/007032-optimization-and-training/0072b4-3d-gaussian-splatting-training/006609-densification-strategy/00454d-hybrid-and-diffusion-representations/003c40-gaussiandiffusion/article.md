# GaussianDiffusion


## Overview
GaussianDiffusion trains a 3D diffusion model on a GaussianCube representation to generate 3D Gaussian fields from text or images [S1][S2, unofficial]. It builds on [Hybrid and Diffusion Representations](11473-hybrid-and-diffusion-representations.md) [G] and addresses multi-view inconsistency and geometric artifacts common in single-view generation [S1][S2, unofficial].

## How it works
**Inputs:** Text prompts or single/multi-view images [G].
**Outputs:** A set of 3D Gaussians $\{g_k\}$ defined by center $\mathbf{c}_k$, covariance $\mathbf{\Sigma}_k$, opacity $\alpha_k$, and spherical harmonic coefficients $\mathbf{c}_{SH}$ [G].

**Data Structures:**
1. **GaussianCube:** A voxelized representation of a constant number of Gaussians, converted via optimal transport [S1].
2. **Diffusion Model:** A neural network trained to denoise the GaussianCube representation [S1].

**Steps:**
1. **Representation Conversion:** Convert the target 3D Gaussian field into a GaussianCube representation using optimal transport voxelization [S1].
2. **Structured Noise Injection:** Incorporate structured noise from multiple viewpoints into the diffusion process [S1][S2, unofficial]. This enforces multi-view consistency and alleviates the Janus problem [S1][S2, unofficial].
3. **Variational 3DGS Training:** Apply variational 3DGS principles during training [S1][S2, unofficial]. This regularization mitigates the appearance of floaters (unwanted, noisy geometry) [S1][S2, unofficial].
4. **Inference:** Sample from the trained 3D diffusion model to generate the GaussianCube, which is then decoded back into explicit 3D Gaussians [S1].

**Formulas:** Not given in the sources. [G]
**Parameters:** Not given in the sources. [G]

**Edge Cases and Pitfalls:**
* **Janus Problem:** Without structured noise from multiple viewpoints, the generated object may exhibit inconsistent features across different viewing angles [S1][S2, unofficial].
* **Floaters:** Variational 3DGS is required to mitigate floaters in the generated output [S1][S2, unofficial].

## Subtopics

### [Direct 3D Generation](11810-direct-3d-generation.md)
Direct 3D Generation refers to methods that learn a feedforward or diffusion model to output Gaussian fields directly from text or images, without an explicit intermediate image set. It solves the problem of high reconstruction latency and multi-view inconsistency inherent in iterative optimization by amortizing the cost over a trained network. Unlike iterative reconstruction, it naturally promotes multi-view coherence and enables near-real-time sampling at test time.

### Gaussian Masking
Gaussian Masking uses Gaussian masks to prune Gaussians at every densification step and for every 500 iterations after densification stops [S3]. Parameters: $\lambda_m = 0.05$ (loss weight), $\epsilon_m = 0.05$ (threshold), and learning rate $0.5$ for Gaussian masks [S3].

## Operating characteristics
* **Time Complexity:** Not given in the sources. [G]
* **Memory Complexity:** Not given in the sources. [G]
* **Performance:** Not given in the sources. [G]
* **Strengths:** Reduces the Janus problem; mitigates floaters [S1][S2, unofficial].
* **Limitations:** Requires training a diffusion model; relies on the GaussianCube representation [S1][S2, unofficial].

## Background
GaussianDiffusion was proposed in [251] [S1][S2, unofficial]. It is part of the broader effort to improve 3D generation from text or images using 3D Gaussian Splatting (3DGS) representations [S1][S2, unofficial]. It addresses specific failures of standard SDS approaches, such as the Janus problem and floaters, by introducing structured noise and variational constraints [S1][S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S3] Trick-GS: A Balanced Bag of Tricks for Efficient Gaussian Splatting, https://doi.org/10.1109/icassp49660.2025.10889395, fetched 2026-10-30
