# MCMC Densification
Also called: Markov Chain Monte Carlo, SGLD Densification, Stochastic Gradient Langevin Dynamic (SGLD) Densification

## Overview
MCMC Densification is a Bayesian optimization strategy that reformulates Gaussian Splatting densification as a Stochastic Gradient Langevin Dynamic (SGLD) update rule [S2, unofficial]. Unlike standard adaptive density control which clones and splits individual Gaussians based on gradient magnitude, MCMC densification samples a fixed number of Gaussians from a learned probability distribution [S1]. It distinguishes itself by adding a noise term to the position of the Gaussians to incorporate exploration during training, while re-spawning Gaussians that drop below an opacity threshold randomly at Gaussians with high opacity [S1]. This approach reduces reliance on the initial point cloud, allows for specifying the number of Gaussians prior to optimization, and improves rendering quality in regions with few initial primitives [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The current set of 3D Gaussians $\mathcal{G}$, each defined by mean position $\mu$, covariance $\Sigma$, opacity $\alpha$, and spherical harmonics coefficients [G]. The current camera views $\mathcal{I}$ and the reconstruction loss $\mathcal{L}_{\text{total}}$ [S2, unofficial].
*   **Output:** Updated set of Gaussians $\mathcal{G}'$ with modified parameters and potentially re-localized centers [S2, unofficial].

**Data Structures:**
The Gaussian set $\mathcal{G}$ is stored as a list or array of objects [G]. Each Gaussian $g_i \in \mathcal{G}$ contains:
*   $\mu_i \in \mathbb{R}^3$: Center location [S2, unofficial].
*   $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix (often parameterized via rotation $R$ and scale $S$) [G].
*   $\alpha_i \in [0, 1]$: Opacity [S2, unofficial].
*   Other attributes (color, SH coefficients) as required by the renderer [G].

**Parameters:**
*   $\lambda_{\text{lr}}$: Learning rate hyperparameter for the gradient descent step [S2, unofficial].
*   $\lambda_{\text{noise}}$: Noise scale hyperparameter applied to the center locations $\mu$ of Gaussians [S2, unofficial].
*   $\epsilon$: Noise term added to the update [S2, unofficial].
*   Opacity threshold: A value below which a Gaussian is considered for re-spawning [S1].

**Steps:**
1.  **Gradient Computation:** Compute the gradient of the total loss with respect to the Gaussian parameters $\mathcal{G}$ using stochastic gradient descent over a batch of images $\mathcal{I}$ [S2, unofficial].
    $$ \nabla_{\mathcal{G}} \mathbf{E}_{\mathcal{I}} [\mathcal{L}_{\text{total}} (\mathcal{G}; \mathcal{I})] $$
2.  **SGLD Update:** Update the Gaussian parameters by combining the gradient descent step with a noise term [S2, unofficial]:
    $$ \mathcal{G} \leftarrow \mathcal{G} - \lambda_{\text{lr}} \cdot \nabla_{\mathcal{G}} \mathbf{E}_{\mathcal{I}} [\mathcal{L}_{\text{total}} (\mathcal{G}; \mathcal{I})] + \lambda_{\text{noise}} \cdot \epsilon $$
    The noise $\epsilon$ is applied specifically to the center locations $\mu$ of the Gaussians to encourage exploration of the parameter space [S2, unofficial].
3.  **Re-spawning (Pruning and Spawning):** Identify Gaussians whose opacity $\alpha_i$ drops below a predefined threshold [S1]. These Gaussians are removed from the scene [S1]. To maintain the target number of Gaussians or sample from the learned distribution, new Gaussians are spawned randomly at the locations of Gaussians that currently have high opacity [S1]. This re-localization scheme preserves the sample probability [S3, unofficial].
4.  **Iteration:** Repeat steps 1-3 for the training duration [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

class Gaussian:
    def __init__(self, mu, covariance, opacity, color):
        self.mu = mu
        self.covariance = covariance
        self.opacity = opacity
        self.color = color

def mcmc_densification_step(gaussians, images, lambda_lr, lambda_noise, opacity_threshold):
    # 1. Compute gradients of total loss w.r.t. Gaussian parameters over a batch of images I [G]
    # gradients = backpropagate(differentiable_rasterization_loss(gaussians, images), gaussians)
    gradients = {}
    for g in gaussians:
        gradients[g] = {'mu': [0.0]*3, 'covariance': None, 'opacity': 0.0, 'color': None}

    # 2. SGLD Update: G <- G - lambda_lr * grad + lambda_noise * epsilon [S2, unofficial]
    for g in gaussians:
        # Gradient descent step for all parameters
        g.mu = [g.mu[i] - lambda_lr * gradients[g]['mu'][i] for i in range(3)]
        g.covariance = g.covariance - lambda_lr * gradients[g]['covariance']
        g.opacity = g.opacity - lambda_lr * gradients[g]['opacity']
        g.color = g.color - lambda_lr * gradients[g]['color']

        # Add noise epsilon to center locations mu for exploration [S2, unofficial]
        noise = [random.gauss(0, 1) for _ in range(3)]
        g.mu = [g.mu[i] + lambda_noise * noise[i] for i in range(3)]

    # 3. Re-spawning: Identify Gaussians whose opacity drops below threshold [S1]
    pruned = [g for g in gaussians if g.opacity < opacity_threshold]
    high_opacity = [g for g in gaussians if g.opacity >= opacity_threshold]

    # Remove pruned Gaussians
    gaussians = high_opacity

    # Re-spawn new Gaussians randomly at locations of high opacity Gaussians [S1]
    num_to_spawn = len(pruned)
    for _ in range(num_to_spawn):
        parent = random.choice(high_opacity)
        new_g = Gaussian(
            mu=[parent.mu[i] + random.gauss(0, 0.01) for i in range(3)],
            covariance=parent.covariance,
            opacity=parent.opacity,
            color=parent.color
        )
        gaussians.append(new_g)

    return gaussians
```

**Edge Cases and Pitfalls:**
Not given in the sources. [G]

## Subtopics

### [HYDRA Densification](11088-hydra-densification.md)
HYDRA is a densification strategy for 3D Gaussian Splatting that decomposes complex, multi-lobed primitives into simpler constituents within the MCMC framework. It solves the problem of undersampled regions by subdividing primitives with high positional gradients while preserving the target distribution $P(g_{\text{new}}) \approx P(g_{\text{old}})$. It distinguishes itself from standard splitting by using a learned decomposition for large primitives, enabling generalizable planar primitives to operate effectively within MCMC.

### Fast MCMC Densification
An optimized implementation of the MCMC densification approach from 3DGS-MCMC [39], which treats 3D Gaussians as MCMC samples and uses SGLD updates [S3, unofficial]. It fuses the noise injection step into a single CUDA kernel to reduce training time bottleneck [S3, unofficial]. On the Mip-NeRF360 dataset, the optimized version achieves 28.00 PSNR, 6m17s training time, and 7.2GiB VRAM, compared to the original 27.83 PSNR, 27m22s training time, and 8.9GiB VRAM [S3, unofficial]. The target number of Gaussians for the nine Mip-NeRF360 scenes (alphabetical order) are: 6131954, 1244819, 1222956, 3636448, 5834784, 1852335, 1593376, 4961797, 3783761 [S3, unofficial]. The optimized version is significantly faster and uses less VRAM than the original implementation [39], while achieving similar or slightly better quality [S3, unofficial].

### Dynamic LoD Hierarchy Densification
A novel hierarchy densification strategy that allows Gaussian Level-of-Detail (LoD) hierarchies to evolve continuously during optimization, supporting stable refinement and restructuring without post-training hierarchy construction [S4, unofficial]. It maintains the hierarchy throughout training as Gaussian parameters and spatial distribution evolve dynamically [S4, unofficial]. Unlike methods that construct the hierarchy post-training, this method evolves the hierarchy continuously during optimization [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** On Mip-NeRF360, Fast MCMC Densification achieves 28.00 PSNR in 6m17s with 7.2GiB VRAM, outperforming the original 3DGS-MCMC (27.83 PSNR, 27m22s, 8.9GiB VRAM) [S3, unofficial].
*   **Strengths:** Reduces reliance on initial point cloud quality; allows pre-specifying the number of Gaussians; improves quality in undersampled regions [S1].
*   **Limitations:** Not given in the sources. [G]
*   **When to use:** Not given in the sources. [G]
*   **When not to use:** Not given in the sources. [G]

## Background
MCMC Densification was introduced by Kheradmand et al. (2024) as an alternative Bayesian perspective to the densification strategy in Gaussian Splatting [S2, unofficial]. It reformulates the densification process as a Stochastic Gradient Langevin Dynamic (SGLD) update rule [S2, unofficial]. This approach was motivated by the advantages of reducing reliance on the initial point cloud, allowing specification of the number of Gaussians prior to optimization, and leading to improved rendering quality [S3, unofficial]. Inspired by MCMC-style spawning, a dynamic LoD hierarchy densification strategy allows Gaussian hierarchies to evolve continuously during optimization [S4, unofficial].

## Sources
[S1] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S2] gsplat: An Open-Source Library for Gaussian Splatting, https://doi.org/10.48550/arXiv.2409.06765, fetched 2026-10-29 (unofficial)
[S3] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26 (unofficial)
[S4] A LoD of Gaussians: Unified Training and Rendering for Ultra-Large Scale Reconstruction with External Memory, https://doi.org/10.48550/arXiv.2507.01110, fetched 2026-10-28 (unofficial)
