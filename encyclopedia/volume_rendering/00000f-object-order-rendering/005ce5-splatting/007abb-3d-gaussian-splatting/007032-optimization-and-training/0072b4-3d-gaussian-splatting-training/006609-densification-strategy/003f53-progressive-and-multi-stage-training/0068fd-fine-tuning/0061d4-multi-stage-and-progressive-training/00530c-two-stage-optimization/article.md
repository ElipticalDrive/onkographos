# Two-stage Optimization

Also called: Full-Resolution Refinement, GS-IR Training Process, Low-Resolution Optimization

## Overview
Two-stage optimization is a training strategy that divides the optimization of 3D Gaussian Splatting parameters into distinct phases to improve stability, convergence, or task-specific performance [S1][S2][S3, unofficial]. It addresses the instability of jointly optimizing complex representations, such as those involving codecs or physically based rendering, or the difficulty of capturing fine details from coarse initializations [S1][S3, unofficial]. Unlike single-stage training, it separates the problem into a coarse or stable initialization phase followed by a refinement or specialization phase [S1][S2][S3, unofficial]. It differs from [On-the-Fly GS Progressive Training](17502-on-the-fly-gs-progressive-training.md) by using fixed resolution stages rather than dynamic densification, and from [Warm-up stage](18447-warm-up-stage.md) by involving a structural change in the optimization objective or representation rather than just learning rate scheduling [G].

## How it works
The method consists of two sequential stages [S1][S2][S3, unofficial]. The specific parameters and objectives vary by application, but the general structure is:
1. Stage 1 (Coarse/Stable Initialization): Optimize a subset of parameters or a simplified representation to establish a valid geometric and appearance baseline [S1][S2][S3, unofficial].
2. Stage 2 (Refinement/Specialization): Initialize from Stage 1 results, enable additional complexity, and optimize the remaining parameters to refine details or achieve specific metrics [S1][S2][S3, unofficial].

### Inputs and Outputs
* Inputs: Multi-view images or projections, camera poses, initial Gaussian set, and stage-specific hyperparameters [S1][S2][S3, unofficial].
* Outputs: Optimized Gaussian set with refined positions, scales, rotations, opacities, colors, and potentially material properties or compressed latent codes [S1][S2][S3, unofficial].

### Data Structures
The Gaussian set $G$ typically contains:
* Position: $\mathbf{t} \in \mathbb{R}^3$
* Scale: $\mathbf{s} \in \mathbb{R}^3$
* Rotation: $\mathbf{q} \in \mathbb{R}^4$ (quaternion)
* Opacity: $\alpha \in \mathbb{R}$
* Color: $\mathbf{c}$ (SH coefficients or RGB)
* Normal: $\mathbf{n} \in \mathbb{R}^3$ (optional, for inverse rendering [S2])
* Material: $\mathbf{m}$ (optional, for inverse rendering [S2])
* Latent Features: $\mathbf{F}$ (optional, for codec-aware training [S3, unofficial])

### Numbered Steps

#### Variant 1: Resolution-Based (CT Reconstruction) [S1]
1. Stage 1 (Low-Resolution):
   * Sample a low-resolution grid, specifically $1/2 \times 1/2 \times 1/2$ of the original volume [S1].
   * Initialize Gaussians on this grid.
   * Minimize the projection loss:
     $$ \min_{\theta_i} \sum_{i=1}^{N} || \hat{p}[V(\theta)] - p ||_2^2 $$
     where $\hat{p}$ is the projected data from the discretized volume $V$, and $p$ is the actual measurement [S1].
   * Optimize rapidly to place Gaussians in approximately correct positions [S1].
2. Stage 2 (Full-Resolution Refinement):
   * Sample over all voxels of the original volume [S1].
   * Refine Gaussian parameters ($\theta$) for fine-grained adjustments [S1].
   * Minimize the same L2 projection loss to capture finer details [S1].

#### Variant 2: Task-Specific Decomposition (Inverse Rendering) [S2]
1. Stage 1 (Initial):
   * Optimize geometric parameters $\mathbf{T} = \{\mathbf{p}, \mathbf{s}, \mathbf{q}, \mathbf{n}\}$ and appearance $\mathbf{A}$ (color) [S2].
   * Minimize the initial loss $L_{init}$:
     $$ L_{init} = L_c + L_n $$
     where $L_c$ is the L1 color reconstruction loss and $L_n$ is the normal loss:
     $$ L_n = L_{n-p} + \lambda_{n-TV} TV_{normal} $$
     where $TV_{normal}$ is a total variation smoothing term on normals [S2].
   * Run for 30,000 iterations [S2].
2. Stage 2 (Decomposition):
   * Fix $\mathbf{T}$ and $\mathbf{A}$ [S2].
   * Optimize material parameters $\mathbf{M} = \{a, \rho, m\}$ (albedo, roughness, etc.) [S2].
   * Minimize the decomposition loss $L_d$:
     $$ L_d = || I - \hat{I}_{shade}(\hat{M}, \hat{E}, V_{illu}) || + \lambda_M TV_{mat} + \lambda_E TV_{light} $$
     where $TV_{mat}$ and $TV_{light}$ are total variation terms for material and lighting smoothness [S2].
   * Run for 10,000 iterations [S2].

#### Variant 3: Codec-Aware Training (Compression) [S3, unofficial]
1. Stage 1 (Codec-Free):
   * Train the feed-forward Gaussian generation pipeline without the feature codec [S3, unofficial].
   * Predict Gaussian set $G_{cf}$ from refined feature $F_c$ and encoder-side depth $D_{enc}$ [S3, unofficial].
   * Render target view $\hat{Y}_{tcf} = \text{Render}(G_{cf}, K_t, T_t)$ [S3, unofficial].
   * Minimize Stage 1 loss:
     $$ L_{stage1} = D_{render}(\hat{Y}_{tcf}, Y_t) $$
     where $Y_t$ is the target-view image and $D_{render}$ is the rendering reconstruction loss [S3, unofficial].
2. Stage 2 (Codec-Aware):
   * Initialize from Stage 1 checkpoint [S3, unofficial].
   * Enable the feature codec and post-codec refiner [S3, unofficial].
   * Optimize codec-related modules while keeping remaining backbone modules fixed [S3, unofficial].
   * Render decoded Gaussian set $\hat{G}$: $\hat{Y}_t = \text{Render}(\hat{G}, K_t, T_t)$ [S3, unofficial].
   * Minimize Stage 2 loss:
     $$ L_{stage2}(\lambda) = \frac{\lambda}{\lambda_{max}} [ D_{render}(\hat{Y}_t, Y_t) + \gamma D_{codec-depth} ] + \beta R $$
     where $R$ is the estimated rate, $\gamma$ weights the codec-side depth supervision, and $\beta$ controls the rate penalty [S3, unofficial].
   * The codec-side depth loss is:
     $$ D_{codec-depth} = || S - S_{enc} ||_1 $$
     where $S$ is the decoder-side normalized inverse-depth map and $S_{enc}$ is the encoder-side normalized inverse-depth map:
     $$ S_{enc,i}(p) = \frac{D_{enc,i}(p)^{-1} - f_i^{-1}}{n_i^{-1} - f_i^{-1}} $$
     with $n_i, f_i$ being near and far bounds of context view $i$ [S3, unofficial].
   * During training, sample $\lambda \in [16, 1024]$ [S3, unofficial]. At test time, fix $\lambda$ [S3, unofficial].

### Parameters and Typical Values
* Optimizer: Adam [S2] or AdamW [S3, unofficial].
* Learning Rate: $10^{-4}$ [S3, unofficial].
* Weight Decay: $0.01$ [S3, unofficial].
* Iterations: GS-IR uses 30,000 for Stage 1 and 10,000 for Stage 2 [S2]. CT and CodecSplat iteration counts are not given in the sources [S1][S3, unofficial].
* Loss Weights: GS-IR uses $\lambda_{n-TV} = 5.0$, $\lambda_M = 1.0$, $\lambda_E = 0.01$ [S2]. CodecSplat uses $\gamma = 0.1$, $\beta = 10^{-4}$ for DL3DV or $4 \times 10^{-4}$ for RE10K [S3, unofficial].
* Hardware: Single NVIDIA V100 [S2] or four NVIDIA RTX 5880 48GB GPUs [S3, unofficial].

### Edge Cases and Pitfalls
* Degenerate Input: If the initial SfM points are sparse, Stage 1 may fail to place Gaussians correctly, leading to poor convergence in Stage 2 [G].
* Precision: Normalized inverse-depth computation requires careful handling of near/far plane bounds to avoid division by zero or numerical instability [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_stage_optimization(gaussians, data, config, variant="codec"):
    if variant == "codec":
        # Stage 1: Codec-Free
        for iteration in range(config.stage1_iterations):
            G_cf = predict_gaussians(gaussians.features, gaussians.depth_enc)
            Y_hat = render_gaussians(G_cf, data.cameras)
            loss = torch.mean(torch.abs(Y_hat - data.targets))
            loss.backward()
            config.optimizer.step()
            config.optimizer.zero_grad()
        checkpoint = gaussians.state_dict()
        # Stage 2: Codec-Aware
        gaussians.load_state_dict(checkpoint)
        gaussians.enable_codec()
        for iteration in range(config.stage2_iterations):
            lambda_val = torch.randint(config.lambda_min, config.lambda_max + 1, (1,)).item()
            G_decoded = decode_gaussians(gaussians.features, gaussians.codec)
            Y_hat = render_gaussians(G_decoded, data.cameras)
            S_decoded = compute_normalized_inverse_depth(G_decoded.depth_dec, gaussians.near, gaussians.far)
            S_enc = compute_normalized_inverse_depth(gaussians.depth_enc, gaussians.near, gaussians.far)
            depth_loss = torch.mean(torch.abs(S_decoded - S_enc))
            rate = estimate_rate(gaussians.codec)
            loss = (lambda_val / config.lambda_max) * (torch.mean(torch.abs(Y_hat - data.targets)) + config.gamma * depth_loss) + config.beta * rate
            for param in gaussians.backbone.parameters():
                param.requires_grad = False
            loss.backward()
            config.optimizer.step()
            config.optimizer.zero_grad()
    elif variant == "inverse_rendering":
        # Stage 1: Geometry and Appearance
        for iteration in range(30000):
            Y_hat = render_gaussians(gaussians, data.cameras)
            loss_c = torch.mean(torch.abs(Y_hat - data.targets))
            loss_n = compute_normal_loss(gaussians.normals)
            loss = loss_c + config.lambda_n_tv * loss_n
            loss.backward()
            config.optimizer.step()
            config.optimizer.zero_grad()
        # Stage 2: Material Decomposition
        for key in ["position", "scale", "rotation", "opacity", "color"]:
            gaussians[key].requires_grad = False
        for iteration in range(10000):
            Y_hat = render_gaussians(gaussians, data.cameras)
            Y_shade = compute_shading(gaussians.material, gaussians.lighting, gaussians.geometry)
            loss_shade = torch.mean(torch.abs(Y_hat - Y_shade))
            loss_mat = compute_tv_loss(gaussians.material)
            loss_light = compute_tv_loss(gaussians.lighting)
            loss = loss_shade + config.lambda_m * loss_mat + config.lambda_e * loss_light
            loss.backward()
            config.optimizer.step()
            config.optimizer.zero_grad()
    elif variant == "ct":
        # Stage 1: Low-Resolution
        grid_res = config.original_res / 2
        gaussians = initialize_gaussians_on_grid(grid_res)
        for iteration in range(config.stage1_iterations):
            p_hat = project_gaussians(gaussians, data.projections)
            loss = torch.mean(torch.square(p_hat - data.measurements))
            loss.backward()
            config.optimizer.step()
            config.optimizer.zero_grad()
        # Stage 2: Full-Resolution
        grid_res = config.original_res
        gaussians = initialize_gaussians_on_grid(grid_res, init_from=gaussians)
        for iteration in range(config.stage2_iterations):
            p_hat = project_gaussians(gaussians, data.projections)
            loss = torch.mean(torch.square(p_hat - data.measurements))
            loss.backward()
            config.optimizer.step()
            config.optimizer.zero_grad()
    return gaussians

def compute_normalized_inverse_depth(depth_map, near, far):
    inv_depth = 1.0 / depth_map
    inv_near = 1.0 / near
    inv_far = 1.0 / far
    return (inv_depth - inv_far) / (inv_near - inv_far)

def compute_rendering_loss(rendered, target):
    return torch.mean(torch.abs(rendered - target))

def compute_normal_loss(normals):
    return torch.mean(torch.abs(normals[:, 1:, :] - normals[:, :-1, :]))

def compute_tv_loss(tensor):
    return torch.mean(torch.abs(tensor[:, 1:, :] - tensor[:, :-1, :]))

def compute_shading(material, lighting, geometry):
    # PBR shading function not specified in sources [G]
    return geometry.color * material.albedo * lighting.intensity

def project_gaussians(gaussians, projections):
    # Differentiable CT projector not fully specified in sources [G]
    return torch.sum(gaussians.density, dim=1)

def estimate_rate(codec):
    return codec.estimated_bits

def predict_gaussians(features, depth_enc):
    # Gaussian prediction head not fully specified in sources [G]
    return GaussianSet(features, depth_enc)

def decode_gaussians(features, codec):
    return codec.decode(features)

def render_gaussians(gaussians, cameras):
    # Differentiable rasterization not fully specified in sources [G]
    return gaussians.color

def initialize_gaussians_on_grid(res, init_from=None):
    # Grid initialization logic not fully specified in sources [G]
    return GaussianSet(res)
```

## Subtopics

### [Two-stage training procedure for Relightable 3D Gaussians](15262-two-stage-training-procedure-for-relightable-3d-gaussians.md)
Defines the optimization protocol for Relightable 3D Gaussians (R3DG), combining standard 3DGS with PBR. It uses normal gradient-based densification in Stage 1 and PBR-specific loss terms in Stage 2. Choose this when relighting is required.

## Operating characteristics
* Time Complexity: Proportional to the sum of iterations in both stages [G]. Stage 1 is often faster due to lower resolution or simpler objectives [G].
* Memory Complexity: Similar to standard 3DGS, but Stage 2 may require additional memory for codec latents or material properties [G].
* Strengths: Stabilizes training for unstable components, such as codecs; allows coarse-to-fine refinement [G].
* Limitations: Requires careful tuning of stage transitions and hyperparameters; increases total training time [G].
* When to Use: When single-stage training fails to converge or produces poor results for complex representations [G].
* When Not to Use: For simple view synthesis where standard 3DGS training is sufficient [G].

## Background
Two-stage optimization was introduced in various forms for specific 3DGS applications [S1][S2][S3, unofficial]. The resolution-based approach was used in 3DGR-CT for sparse-view CT reconstruction [S1]. The task-specific decomposition approach was used in GS-IR for inverse rendering [S2]. The codec-aware approach was introduced in CodecSplat for ultra-compact latent coding [S3, unofficial].

## Sources
[S1] 3DGR-CT: Sparse-view CT reconstruction with a 3D Gaussian representation, https://doi.org/10.1016/j.media.2025.103585, fetched 2026-10-26
[S2] GS-IR: 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.1109/cvpr52733.2024.02045, fetched 2026-10-26
[S3] CodecSplat: Ultra-Compact Latent Coding for Feed-Forward 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2605.25563, fetched 2026-10-29 (unofficial)
