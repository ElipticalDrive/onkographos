# DiffusioNeRF


## Overview
DiffusioNeRF integrates a denoising diffusion model (DDM) as an initial learning factor to standardize Neural Radiance Fields (NeRF) [S1, S2]. It addresses high-quality geometry and color reconstruction from sparse input views by using a diffusion model trained on synthetic RGBD data to provide gradient-based priors [S2]. Unlike standard NeRF training that relies solely on photometric loss from input views, DiffusioNeRF backpropagates the estimated gradients of the log-likelihood of rendered RGBD patches to the density and color fields, effectively normalizing the scene representation [S2]. It outperforms state-of-the-art methods in novel view synthesis, particularly in sparse-view scenarios (e.g., 3, 6, and 9 views) on datasets like LLFF and DTU [S1, S2].

## How it works
**Inputs and Outputs:**
- **Inputs:** Sparse set of input views (images and camera poses); a pre-trained denoising diffusion model trained on synthetic RGBD patches (e.g., from Hypersim) [S2].
- **Outputs:** Optimized NeRF parameters (density $\sigma$ and color $\mathbf{c}$) that yield high-fidelity novel views [S1, S2].

**Data Structures:**
- **NeRF:** Standard MLP architecture mapping 6D coordinates $(\mathbf{x}, \mathbf{d})$ to $\sigma$ and $\mathbf{c}$ [G].
- **Diffusion Model:** A denoising diffusion model trained on synthetic RGBD patches [S2]. It outputs a gradient estimate of the log-likelihood of the joint probability distribution of color and depth [S2].

**Algorithm Steps:**
1. **Pre-train Diffusion Model:** Train a denoising diffusion model on a large synthetic dataset of RGBD patches (e.g., Hypersim) to learn priors for scene geometry and color [S2]. The model learns to predict the logarithmic gradient of the joint probability distribution of color and depth patches [S2].
2. **Initialize NeRF:** Initialize a standard NeRF with random weights [G].
3. **Ray Sampling and Rendering:** For each training iteration, sample rays from the input views. Sample points $\mathbf{x}_i$ along each ray. Render the NeRF to obtain predicted density $\sigma_i$ and color $\mathbf{c}_i$ [G].
4. **Random RGBD Patch Rendering:** Render random RGBD patches from the current NeRF state [S2].
5. **Gradient Estimation:** Pass the rendered RGBD patches through the pre-trained diffusion model. The diffusion model estimates the gradients of the log-likelihood of the joint probability distribution of color and depth [S2]. Let this gradient be $\nabla_{\text{RGBD}} \log p(\text{RGBD})$ [S2].
6. **Backpropagation:** Backpropagate the estimated gradients to the NeRF's density and color fields [S2].
7. **Optimization Update:** Update NeRF parameters using the backpropagated diffusion gradients to steer the NeRF in aligning more closely with the scene’s geometry and color fields throughout the training phase [S1].

**Formulas:**
- **Volumetric Rendering:**
  $$
  C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
  $$
  where $\delta_i$ is the distance between samples [G].
- **Diffusion Prior Gradient:**
  The gradient $\nabla_{\text{RGBD}} \log p(\text{RGBD})$ is obtained from the diffusion model and applied to the NeRF parameters $\theta$ via backpropagation [S2].

**Parameters:**
- **Diffusion Model:** Trained on Hypersim synthetic data [S2].
- **Input Views:** Tested with 3, 6, and 9 input views [S2].

**Edge Cases and Pitfalls:**
- **Sparse Views:** The method is specifically designed for sparse views [S2].
- **Synthetic-to-Real Gap:** The diffusion model is trained on synthetic data (Hypersim) [S2].
- **Gradient Stability:** Backpropagating gradients from a diffusion model requires careful handling to ensure stable training [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_diffusion_nerf(input_views, diffusion_model, nerf, num_iterations):
    # Initialize NeRF parameters with random values [G]
    nerf_params = [random_tensor(shape=p.shape) for p in nerf.parameters]
    # Pre-train diffusion model on synthetic RGBD patches (e.g., Hypersim) [S2]
    diffusion_model = train_diffusion_model(synthetic_rgb_dataset)
    for iteration in range(num_iterations):
        # Sample rays from input views [G]
        rays = sample_rays_from_views(input_views)
        # Forward pass through NeRF to get density and color [G]
        sigma, color = nerf_forward_pass(rays, nerf_params)
        # Render random RGBD patches from current NeRF state [S2]
        rgbd_patches = render_rgb_depth_patches(rays, sigma, color)
        # Compute gradients of log-likelihood of joint probability distribution of color and depth [S2]
        diffusion_grad = diffusion_model.compute_log_likelihood_gradient(rgbd_patches)
        # Backpropagate estimated gradients to NeRF density and color fields [S2]
        nerf_grad = compute_backpropagation(nerf_params, diffusion_grad)
        # Update NeRF parameters using gradients [S1]
        nerf_params = update_parameters(nerf_params, nerf_grad)
    return nerf_params

def train_diffusion_model(dataset):
    # Train DDM on synthetic RGBD patches to predict log-likelihood gradients [S2]
    ...

def sample_rays_from_views(views):
    # Generate rays from camera poses and image grids [G]
    ...

def nerf_forward_pass(rays, params):
    # Forward pass through NeRF MLPs to get sigma and color [G]
    ...

def render_rgb_depth_patches(rays, sigma, color):
    # Render RGBD patches along sampled rays [S2]
    ...

def compute_backpropagation(params, grad):
    # Compute gradients of loss w.r.t. parameters [G]
    ...

def update_parameters(params, grad):
    # Apply gradient descent step [G]
    ...
```

## Subtopics

### [SSDNeRF](11954-ssdnerf.md)
SSDNeRF is a unified framework that jointly optimizes a NeRF auto-decoder and a latent diffusion model in a single training stage to learn generalizable 3D priors from multi-view images. Unlike two-stage approaches that pretrain auto-decoders without diffusion models, SSDNeRF blends generative and rendering biases coherently, enabling robust training on sparse-view data (as few as three views) and avoiding the noisy latent manifolds induced by inverse rendering uncertainty. It supports flexible test-time sampling for both unconditional 3D generation and reconstruction from arbitrary view counts.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** On the LLFF dataset, DiffusioNeRF achieves 1-2 points higher PSNR than SOTA methods for 3, 6, and 9 input views [S2]. For 3 input views, it is nearly 1 point higher than ViP-NeRF [S2]. It outperforms SOTA on DTU as well [S1].
- **Strengths:** Improves geometry and color quality in sparse-view settings; reduces artifacts; provides a standardized NeRF training process [S1, S2].
- **Limitations:** Not given in the sources.
- **When to Use:** When training NeRFs with sparse input views and high-quality geometry is critical [S2].
- **When Not to Use:** Not given in the sources.

## Background
DiffusioNeRF was introduced in 2023 [S1]. It was developed to address the limitations of NeRF in sparse-view scenarios by leveraging the powerful generative priors of denoising diffusion models [S1, S2]. The method utilizes a denoising diffusion model trained on RGBD patches from the synthetic Hypersim dataset to predict the logarithmic gradient of the joint probability distribution of color and depth patches [S2]. It is used for novel view synthesis tasks [S1].

## Sources
[S1] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S2] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30
