# Voxel Generation with Diffusion Models

Also called: DDPM-based Voxel Generation

## Overview
Voxel Generation with Diffusion Models uses Denoising Diffusion Probabilistic Models (DDPM) to synthesize novel 3D shapes represented as discrete voxel grids [S1, unofficial]. It solves the challenge of generating highly structured volumetric data with realistic outlines and interior details, which is difficult for standard generative models due to the discrete and high-dimensional nature of voxel tensors [S1, unofficial]. Unlike sibling methods that rely on geometric primitives or deterministic rasterization, this approach learns a parameterized Markov chain to iteratively denoise random Gaussian noise into a coherent binary occupancy field [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A training dataset of voxelized shapes, typically derived from discretized 3D meshes. During inference, the input is a sample from a standard Gaussian distribution $\mathcal{N}(0, I)$ [S1, unofficial].
*   **Output:** A generated voxel tensor $\hat{x}_0$ representing a novel 3D shape [S1, unofficial].

**Data Structures**
*   **Voxel Representation:** A binary tensor $V \in \{0, 1\}^{r \times r \times r}$ [S1, unofficial].
    *   $V(x, y, z) = 0$ indicates an unfilled voxel [S1, unofficial].
    *   $V(x, y, z) = 1$ indicates a filled voxel [S1, unofficial].
*   **Normalization:** All shapes in the training and generation process are normalized to fit within a unit cube [S1, unofficial].
*   **Network Parameterization:** A 3D convolutional neural network (CNN) is used to parameterize the noise prediction function $\epsilon_\phi$ [S1, unofficial]. The architecture is similar to that used in prior voxel generation works (e.g., Zhou et al., 2021), with modifications for this specific task [S1, unofficial].

**Parameters**
*   **Resolution:** $r \times r \times r$ voxels. The specific value of $r$ depends on the training configuration [S1, unofficial].
*   **Time Steps:** $T$, the total number of diffusion steps [S1, unofficial].
*   **Noise Schedule:** $\beta_t$, a sequence of variance values that gradually decreases to 0 as $t$ approaches 0 [S1, unofficial].
*   **Derived Parameters:**
    *   $\alpha_t = 1 - \beta_t$ [S1, unofficial].
    *   $\bar{\alpha}_t = \prod_{i=1}^t \alpha_i$ [S1, unofficial].

**Algorithm Steps**

1.  **Forward Process (Training Definition):**
    The forward process $q(x_{0:T})$ gradually diffuses a real data sample $x_0$ into Gaussian noise $x_T$ over $T$ steps [S1, unofficial].
    $$ q(x_{0:T}) = q(x_0) \prod_{t=1}^T q(x_t | x_{t-1}) $$
    The transition probability at each step is a Gaussian distribution:
    $$ q(x_t | x_{t-1}) = \mathcal{N}(x_t ; \sqrt{1 - \beta_t} x_{t-1}, \beta_t I) $$
    Using the reparameterization trick, $x_t$ can be expressed directly from $x_0$ and noise $\epsilon$:
    $$ x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon, \quad \epsilon \sim \mathcal{N}(0, I) $$

2.  **Reverse Process (Training Objective):**
    The model learns to reverse the diffusion by predicting the noise $\epsilon$ added at step $t$ [S1, unofficial]. The training objective minimizes the Evidence Lower Bound (ELBO), which simplifies to a mean squared error loss between the true noise and the predicted noise [S1, unofficial]:
    $$ L_{ddpm} = \mathbb{E}_{x_0, t, \epsilon} \left[ || \epsilon - \epsilon_\phi(\sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon, t) ||^2 \right] $$
    where $x_0 \sim D_{train}$, $t$ is sampled uniformly from $[1, T]$, and $\epsilon \sim \mathcal{N}(0, I)$ [S1, unofficial].

3.  **Sampling (Inference):**
    To generate a new shape, the model starts from pure noise and iteratively denoises it [S1, unofficial].
    *   Initialize $\hat{x}_T \sim \mathcal{N}(0, I)$ [S1, unofficial].
    *   For $t = T$ down to $1$:
        *   Sample noise $\epsilon \sim \mathcal{N}(0, I)$ [S1, unofficial].
        *   Compute the predicted mean $\mu_\phi(\hat{x}_t, t)$ using the trained network $\epsilon_\phi$:
            $$ \mu_\phi(x_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \sqrt{1 - \bar{\alpha}_t} \epsilon_\phi(x_t, t) \right) $$
        *   Sample the previous step $\hat{x}_{t-1}$ from the reverse transition distribution:
            $$ p_\phi(x_{t-1} | x_t) = \mathcal{N}(x_{t-1} ; \mu_\phi(x_t, t), \beta_t I) $$
            $$ \hat{x}_{t-1} = \mu_\phi(\hat{x}_t, t) + \sigma_t z, \quad z \sim \mathcal{N}(0, I) $$
            (where $\sigma_t^2 = \beta_t$) [S1, unofficial].
    *   Return $\hat{x}_0$ as the generated voxel grid [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class VoxelDiffusionModel:
    def __init__(self, network: nn.Module, T: int, beta_schedule: list, resolution: int):
        self.network = network
        self.T = T
        self.resolution = resolution
        self.beta = torch.tensor(beta_schedule, dtype=torch.float32)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)
        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alpha_bar)
        self.sqrt_alpha = torch.sqrt(self.alpha)
        self.one_over_sqrt_alpha = 1.0 / self.sqrt_alpha

    def forward_diffusion(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha_bar_t = self.sqrt_alpha_bar[t].view(-1, 1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1, 1, 1)
        return sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise

    def compute_loss(self, x0: torch.Tensor) -> torch.Tensor:
        B = x0.shape[0]
        t = torch.randint(1, self.T + 1, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.forward_diffusion(x0, t, noise)
        predicted_noise = self.network(xt, t)
        return nn.functional.mse_loss(predicted_noise, noise)

    def sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        x = torch.randn((batch_size, 1, self.resolution, self.resolution, self.resolution), device=device)
        for t in reversed(range(1, self.T + 1)):
            t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
            predicted_noise = self.network(x, t_tensor)
            sqrt_alpha_bar_t = self.sqrt_alpha_bar[t-1].view(-1, 1, 1, 1, 1)
            sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bar[t-1].view(-1, 1, 1, 1, 1)
            one_over_sqrt_alpha_t = self.one_over_sqrt_alpha[t-1].view(-1, 1, 1, 1, 1)
            mean = one_over_sqrt_alpha_t * (x - sqrt_one_minus_alpha_bar_t * predicted_noise)
            if t > 1:
                variance = self.beta[t-1]
                z = torch.randn_like(x)
                x = mean + torch.sqrt(variance) * z
            else:
                x = mean
        return x

    def post_process(self, voxel_grid: torch.Tensor) -> torch.Tensor:
        return (voxel_grid > 0.5).float()
```

**Edge Cases and Pitfalls**
*   **Precision:** The output of the diffusion model is continuous. A thresholding step (e.g., at 0.5) is required to obtain the binary $\{0, 1\}$ representation [S1, unofficial].
*   **Boundaries:** Shapes must be normalized to the unit cube during training to ensure consistent generation scale [S1, unofficial].
*   **Degenerate Input:** The method assumes the training data consists of valid voxelized meshes [S1, unofficial].

## Subtopics

### [DDPM Sampling at Inference](18300-ddpm-sampling-at-inference.md)
DDPM Sampling at Inference generates voxelized 3D shapes by reversing a learned Markov chain on latent representations. It differs from [Sharf](18611-sharf.md) by iteratively denoising triplane features to produce occupancy fields, which are subsequently decoded into meshes. Choose this when a direct voxel-to-mesh pipeline is required without an intermediate NeRF conditioning step. Link: [DDPM Sampling at Inference](18300-ddpm-sampling-at-inference.md).

### [Sharf](18611-sharf.md)
Sharf (Shape-aware Radiance Fields) generates novel 3D shapes and high-fidelity novel views by combining a generative model of voxelized shapes with a conditional neural radiance field (NeRF). It addresses the limitation of standard NeRFs, which represent a single static scene, by enabling the synthesis of diverse object instances within a category. Unlike sibling methods that may use continuous latent deformations or template-based approaches, Sharf explicitly discretizes shape generation into a voxel grid, which then conditions the radiance field for rendering. Choose this when novel view synthesis of generated shapes is required. Link: [Sharf](18611-sharf.md).

### Unconditional Sampling with TPDM
Unconditional Sampling with TPDM generates 3D volumes unconditionally using Tri-Plane Diffusion Models (TPDM) by alternating between primary and auxiliary 2D models based on the step index modulo $K$ [S2]. It initializes a noisy volume $X_N \sim \mathcal{N}(0, \sigma_1^2 I)$ of shape $N^{d_1 \times d_2 \times d_3}$ and iterates backwards from $i = N-1$ to $0$ [S2]. At each step, it creates an empty tensor $X_i$ [S2]. If $i \pmod K \neq 0$, it uses the primary model $s_{\theta^*}$ to denoise slices along the $d_3$ axis (extracting $x = X_{i+1}[:, :, j]$ for $j \in 1..d_3$) [S2]. If $i \pmod K = 0$, it uses the auxiliary model $s_{\phi^*}$ to denoise slices along the $d_1$ axis (extracting $x = X_{i+1}[j, :, :]$ for $j \in 1..d_1$) [S2]. This method is chosen when computational efficiency via 2D models is prioritized over full 3D convolution, particularly for large volumetric datasets like medical imaging [S2].

## Operating characteristics
*   **Time Complexity:** Inference requires $T$ iterations of the reverse process, where each iteration involves a forward pass through the 3D CNN [S1, unofficial].
*   **Memory Complexity:** The model must store the voxel grid of size $r^3$ and the parameters of the 3D CNN [S1, unofficial].
*   **Measured Performance:** The method generates shapes with "close-to-reality outlines" and provides an initial tetrahedral mesh structure [S1, unofficial]. Specific quantitative metrics (e.g., FID, Chamfer Distance) are not provided in the source notes, but the method is noted for its "simplicity and generalization behavior" [S1, unofficial].
*   **Strengths:** Simple training objective (MSE loss), good generalization to global shape, and produces ready-to-use volumetric meshes [S1, unofficial].
*   **Limitations:** The resolution is fixed by the training grid size $r \times r \times r$. Generating high-resolution details may require significant computational resources due to 3D convolutions [S1, unofficial].
*   **When to Use:** When a discrete, volumetric representation is required for downstream tasks like tetrahedral mesh generation or physical simulation [S1, unofficial].

## Background
The method originates from the work on the Neural Volumetric Mesh Generator (NVMG) by Yan Zheng, Lemeng Wu, et al. from the University of Texas at Austin [S1, unofficial]. It was published on arXiv in October 2022 [S1, unofficial]. The approach leverages Denoising Diffusion Probabilistic Models (DDPM), originally proposed by Ho et al. in 2020, adapting them for the specific task of 3D voxel generation [S1, unofficial]. The goal was to create a generative model that produces volumetric meshes with details on both the surface and interior, which are valuable for industrial applications [S1, unofficial].

## Sources
[S1] Neural Volumetric Mesh Generator, https://arxiv.org/abs/2210.03158v1, fetched 2026-10-27 (unofficial)
[S2] Improving 3D Imaging with Pre-Trained Perpendicular 2D Diffusion Models, https://doi.org/10.1109/ICCV51070.2023.00983, fetched 2026-10-27
