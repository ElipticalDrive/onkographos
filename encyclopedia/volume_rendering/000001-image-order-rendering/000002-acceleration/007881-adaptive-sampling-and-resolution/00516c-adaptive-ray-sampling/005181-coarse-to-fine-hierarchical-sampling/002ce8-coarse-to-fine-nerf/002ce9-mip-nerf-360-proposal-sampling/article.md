# Mip-NeRF 360 Proposal Sampling

Also called: Mip-NeRF 360 Proposal Network, Proposal Network Importance Sampling, Proposal Sampling, Proposal sampler

## Overview
Mip-NeRF 360 Proposal Sampling is a multi-level volumetric rendering strategy that uses a cascade of proposal networks to sample ray intervals, dilating weights to reduce aliasing, and integrating positional encoding (IPE) via Gaussian casting [S3, unofficial]. It reduces aliasing by sampling $n$ sorted values from a coarse histogram and using midpoints of adjacent sample pairs as endpoints for fine intervals, reflecting first/last samples to handle boundaries [S1].

## How it works
The method consists of a proposal network $\Theta_{\text{prop}}$ and a main NeRF network $\Theta_{\text{NeRF}}$ [S4]. The proposal network learns a mapping from 3D positions to density, $\Theta_{\text{prop}}: \mathbb{R}^3 \rightarrow \mathbb{R}, \vec{p} \mapsto \sigma$, which is optimized concurrently with the main NeRF to bound the weights produced by $\Theta_{\text{NeRF}}$ [S4]. The sampling process operates in levels. For each ray, the algorithm performs multiple rounds of proposal sampling followed by a final NeRF rendering round [S2].

### Inputs and Outputs
**Inputs:**
- Ray parameters: `origins`, `directions`, `near`, `far` bounds [S3, unofficial].
- Camera parameters: `viewdirs`, `imageplane`, `exposure_values` [S3, unofficial].
- Training state: `train_frac` for annealing schedules [S3, unofficial].
- Hyperparameters: `num_levels`, `num_prop_samples`, `num_nerf_samples`, `dilation_bias`, `dilation_multiplier`, `anneal_slope`, `resample_padding`, `single_jitter`, `stop_level_grad`, `near_anneal_rate`, `near_anneal_init` [S3, unofficial].

**Outputs:**
- Rendered color and auxiliary variables for the final level [S3, unofficial].
- History of distances and weights from all levels for gradient computation [S3, unofficial].

### Data Structures
- **Distances (`sdist`)**: Tensor of shape `(batch, num_samples + 1)` representing the endpoints of intervals in normalized distance space $s \in [0, 1]$. The values are sorted [S3, unofficial].
- **Weights (`weights`)**: Tensor of shape `(batch, num_samples)` representing the opacity contribution of each interval [S3, unofficial].
- **Proposal Network (`prop_mlp`)**: A small MLP with 4 layers and 256 hidden units, mapping 3D coordinates to density $\sigma$ [S4]. If `single_mlp` is True, this shares weights with `nerf_mlp` [S3, unofficial].
- **Ray Warp Function (`s_to_t`)**: A mapping from normalized distance $s$ to metric distance $t$, computed using the ray distance function and near/far bounds [S3, unofficial].

### Numbered Steps

1.  **Initialization**:
    - Compute the ray warp function `s_to_t` mapping normalized distance $s$ to metric distance $t$ [S3, unofficial].
    - Initialize `init_s_near` to $0.0$ if `near_anneal_rate` is None, otherwise `init_s_near = clip(1 - train\_frac / near\_anneal\_rate, 0, near\_anneal\_init)` [S3, unofficial].
    - Set `init_s_far` to $1.0$ [S3, unofficial].
    - Concatenate `init_s_near` and `init_s_far` to form initial `sdist` with shape `(batch, 2)` [S3, unofficial].
    - Initialize `weights` to ones with shape `(batch,)` [S3, unofficial].
    - Set `prod_num_samples = 1` [S3, unofficial].

2.  **Iterate over Levels**:
    Loop over level index `i_level` from $0$ to `num_levels - 1` [S3, unofficial].
    - Determine if current level is a proposal level: `is_prop = i_level < (num_levels - 1)` [S3, unofficial].
    - Set `num_samples`: if `is_prop`, use `num_prop_samples` (default 64); else use `num_nerf_samples` (default 32) [S3, unofficial].

3.  **Dilate Weights (if not first level)**:
    - If `i_level > 0` and dilation is active (`dilation_bias > 0` or `dilation_multiplier > 0`):
        - Calculate dilation factor: `dilation = dilation_bias + dilation_multiplier * (init_s_far - init_s_near) / prod_num_samples` [S3, unofficial].
        - Update `prod_num_samples *= num_samples` [S3, unofficial].
        - Dilate weights: Call `stepfun.max_dilate_weights(sdist, weights, dilation, domain=(init_s_near, init_s_far), renormalize=True)` [S3, unofficial].
        - Slice `sdist` and `weights` to remove first and last elements: `sdist = sdist[..., 1:-1]`, `weights = weights[..., 1:-1]` [S3, unofficial].

4.  **Compute Annealing Factor**:
    - If `anneal_slope > 0`:
        - Define bias function: $\text{bias}(x, s) = \frac{s \cdot x}{(s - 1) \cdot x + 1}$ [S3, unofficial].
        - Compute `anneal = bias(train_frac, anneal_slope)` [S3, unofficial].
    - Else, `anneal = 1.0` [S3, unofficial].

5.  **Compute Resampling Logits**:
    - Calculate logits for sampling new intervals:
      $$ \text{logits\_resample}_i = \begin{cases} \text{anneal} \cdot \log(\text{weights}_i + \text{resample\_padding}) & \text{if } \text{sdist}_{i+1} > \text{sdist}_i \\ -\infty & \text{otherwise} \end{cases} $$
      where `resample_padding` is added for stability (default 0.0) [S3, unofficial].

6.  **Sample New Intervals (Resampling)**:
    - Split RNG key [S3, unofficial].
    - Call `stepfun.sample_intervals(key, sdist, logits_resample, num_samples, single_jitter=single_jitter, domain=(init_s_near, init_s_far), use_gpu_resampling=use_gpu_resampling)` [S3, unofficial].
    - This function samples $n$ sorted values from the coarse histogram weights [S1]. It uses the midpoints of each adjacent sample pair as the endpoints of the new set of "fine" intervals [S1]. It reflects the first and last sample around the first and last endpoint to deal with boundary conditions [S1].
    - If `stop_level_grad` is True, apply `sdist = jax.lax.stop_gradient(sdist)` [S3, unofficial].

7.  **Convert to Metric Distance**:
    - Compute `tdist = s_to_t(sdist)` [S3, unofficial].

8.  **Cast Rays and Evaluate MLP**:
    - Cast rays to Gaussians using `tdist`, origins, directions, and `ray_shape` (default 'cone') [S3, unofficial].
    - Split RNG key [S3, unofficial].
    - Evaluate MLP (`prop_mlp` if proposal, `nerf_mlp` if final):
        - Input: Gaussian cast positions, view directions (if `use_viewdirs`), image plane, exposure [S3, unofficial].
        - Output: Density $\sigma$ and RGB color [S3, unofficial].

9.  **Compute Alpha Weights**:
    - Compute weights using the formula:
      $$ w_i = T_i (1 - \exp(-\sigma_i \delta_i)) $$
      where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is the transmittance, $\sigma_i$ is the density, and $\delta_i$ is the distance between sample points [S4].
    - Call `compute_alpha_weights(density, tdist, directions, opaque_background)` [S3, unofficial].

10. **Determine Background Color**:
    - If `bg_intensity_range[0] == bg_intensity_range[1]`, `bg_rgbs` is that scalar [S3, unofficial].
    - Else if `rng` is None, `bg_rgbs` is the midpoint [S3, unofficial].
    - Else, sample `bg_rgbs` uniformly from the range [S3, unofficial].

11. **Volumetric Rendering**:
    - Call `volumetric_rendering(rgb, weights, tdist, bg_rgbs, far, compute_extras, extras)` [S3, unofficial].

12. **Store History**:
    - Append rendering to `renderings` [S3, unofficial].
    - Copy `sdist` and `weights` to `ray_results` [S3, unofficial].
    - Append `ray_results` to `ray_history` [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def mipnerf360_proposal_sampling(
    origins, directions, near, far, viewdirs, imageplane, exposure_values,
    nerf_mlp, prop_mlp, config, train_frac, rng
):
    batch_size = origins.shape[0]

    # 1. Initialization
    def s_to_t(s):
        return near + s * (far - near)

    if config.near_anneal_rate is None:
        init_s_near = 0.0
    else:
        init_s_near = np.clip(1.0 - train_frac / config.near_anneal_rate, 0.0, config.near_anneal_init)
    init_s_far = 1.0

    sdist = np.concatenate([np.full((batch_size, 1), init_s_near),
                            np.full((batch_size, 1), init_s_far)], axis=-1)
    weights = np.ones((batch_size, 1))
    prod_num_samples = 1

    renderings = []
    ray_history = []

    # 2. Iterate over levels
    for i_level in range(config.num_levels):
        is_prop = i_level < (config.num_levels - 1)
        num_samples = config.num_prop_samples if is_prop else config.num_nerf_samples

        # 3. Dilate weights (if not first level)
        if i_level > 0 and (config.dilation_bias > 0 or config.dilation_multiplier > 0):
            dilation = config.dilation_bias + config.dilation_multiplier * (init_s_far - init_s_near) / prod_num_samples
            prod_num_samples *= num_samples

            # max_dilate_weights implementation
            midpoints = (sdist[:, :-1] + sdist[:, 1:]) / 2.0
            half_widths = (sdist[:, 1:] - sdist[:, :-1]) / 2.0
            new_half_widths = half_widths + dilation
            new_sdist = np.concatenate([
                np.maximum(midpoints - new_half_widths, init_s_near),
                np.minimum(midpoints + new_half_widths, init_s_far)
            ], axis=-1)
            weights = weights / np.sum(weights, axis=-1, keepdims=True)
            sdist = new_sdist

            # Slice to remove first and last elements
            sdist = sdist[:, 1:-1]
            weights = weights[:, 1:-1]

        # 4. Compute Annealing Factor
        if config.anneal_slope > 0:
            bias = lambda x, s: (s * x) / ((s - 1) * x + 1)
            anneal = bias(train_frac, config.anneal_slope)
        else:
            anneal = 1.0

        # 5. Compute Resampling Logits
        valid = sdist[:, 1:] > sdist[:, :-1]
        logits_resample = np.where(
            valid,
            anneal * np.log(weights + config.resample_padding),
            -np.inf
        )

        # 6. Sample New Intervals (Resampling)
        # sample_intervals implementation
        probs = logits_resample - np.max(logits_resample, axis=-1, keepdims=True)
        probs = np.exp(probs)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        indices = np.sort(np.random.choice(sdist.shape[1] - 1, size=num_samples, p=probs, replace=True), axis=-1)
        new_sdist = (sdist[:, indices] + sdist[:, indices + 1]) / 2.0
        new_sdist[:, 0] = 2.0 * sdist[:, 0] - new_sdist[:, 0]
        new_sdist[:, -1] = 2.0 * sdist[:, -1] - new_sdist[:, -1]
        new_sdist = np.clip(np.sort(new_sdist, axis=-1), init_s_near, init_s_far)
        sdist = new_sdist

        if config.stop_level_grad:
            sdist = sdist.copy()

        # 7. Convert to Metric Distance
        tdist = s_to_t(sdist)

        # 8. Cast Rays and Evaluate MLP
        gaussians = tdist
        mlp = prop_mlp if is_prop else nerf_mlp
        ray_results = mlp(gaussians, viewdirs=viewdirs if config.use_viewdirs else None,
                          imageplane=imageplane, exposure=exposure_values)

        # 9. Compute Alpha Weights
        density = ray_results['density']
        deltas = np.diff(tdist, axis=-1)
        transmittance = np.exp(-np.cumsum(density[:, :-1] * deltas, axis=-1))
        transmittance = np.concatenate([np.ones((batch_size, 1)), transmittance], axis=-1)
        weights = transmittance * (1.0 - np.exp(-density * deltas))

        # 10. Determine Background Color
        if config.bg_intensity_range[0] == config.bg_intensity_range[1]:
            bg_rgbs = config.bg_intensity_range[0]
        elif rng is None:
            bg_rgbs = (config.bg_intensity_range[0] + config.bg_intensity_range[1]) / 2.0
        else:
            bg_rgbs = np.random.uniform(config.bg_intensity_range[0], config.bg_intensity_range[1],
                                        size=(batch_size, 3))

        # 11. Volumetric Rendering
        rendering = np.sum(weights[:, :, np.newaxis] * ray_results['rgb'], axis=1) + bg_rgbs

        # 12. Store History
        renderings.append(rendering)
        ray_results['sdist'] = sdist
        ray_results['weights'] = weights
        ray_history.append(ray_results)

    return renderings, ray_history
```

### Parameters with Typical Values
- `num_prop_samples`: 64 [S3, unofficial].
- `num_nerf_samples`: 32 [S3, unofficial].
- `num_levels`: 3 (2 proposals, 1 NeRF) [S3, unofficial].
- `dilation_multiplier`: 0.5 [S3, unofficial].
- `dilation_bias`: 0.0025 [S3, unofficial].
- `anneal_slope`: 10 [S3, unofficial].
- `stop_level_grad`: True [S3, unofficial].
- `resample_padding`: 0.0 [S3, unofficial].
- `single_jitter`: True [S3, unofficial].
- `ray_shape`: 'cone' [S3, unofficial].
- `near_anneal_init`: 0.95 [S3, unofficial].
- `near_anneal_rate`: None (optional) [S3, unofficial].

### Edge Cases and Pitfalls
- **Boundary Conditions**: The resampling procedure reflects the first and last sample around the first and last endpoint to handle boundary conditions, preventing aliasing that occurs when samples do not span the extent of coarse histogram bins [S1].
- **Precision**: `resample_padding` is added to weights before taking the log to prevent numerical instability when weights are zero or very small [S3, unofficial].
- **Gradient Flow**: `stop_level_grad` prevents gradients from flowing back through the sampling process of previous levels, stabilizing training [S3, unofficial].
- **Near Bound Annealing**: If `near_anneal_rate` is set, the near bound `init_s_near` anneals from 0 to `near_anneal_init` over the course of training, helping to stabilize early training [S3, unofficial].

## Subtopics

### [Dynamic Optimal Sampling Layer](8681-dynamic-optimal-sampling-layer.md)
The Dynamic Optimal Sampling Layer is a three-stage sampling strategy (coarse, optimal, fine) that inserts an optimal sampling layer between coarse and fine sampling to adaptively adjust the number and locations of new sample points based on priorities from the previous stage, targeting high-weight regions. It builds on [Mip-NeRF 360 Proposal Sampling](5408-mip-nerf-360-proposal-sampling.md) by replacing uniform or fixed-density refinement with a priority-driven allocation mechanism that uses dilation to expand coverage in high-density areas, thereby improving sampling efficiency and rendering quality in sparse reconstruction scenarios.

### [NeRF-Casting Optimization and Representation](11489-nerf-casting-optimization-and-representation.md)
NeRF-Casting is a differentiable volume rendering method that extends NeRF with explicit reflection modeling to handle glossy surfaces and consistent view-dependent appearance. It solves the problem of inaccurate specular highlights and inconsistent reflections in standard neural radiance fields by introducing a reflection-dependent color MLP and a modified proposal sampling scheme. It builds on [Mip-NeRF 360 Proposal Sampling](5408-mip-nerf-360-proposal-sampling.md) and [Zip-NeRF](https://arxiv.org/abs/2302.11423) by adapting their adaptive sampling and hash grid structures to support reflected rays.

### [MCBlock](12607-mcblock.md)
MCBlock is a dynamic-resolution ray-sampling algorithm for Neural Radiance Field (NeRF) training that partitions training images into pixel blocks of varying sizes based on texture intensity, using Monte Carlo Tree Search (MCTS) to optimize the partition during training. It accelerates training by focusing high-frequency sampling on complex regions and low-frequency sampling on simple regions, addressing the inefficiency of uniform pixel-wise sampling and the artifacts of static multi-resolution methods. Unlike its siblings, it combines active sampling with dynamic block partitioning and block-wise novel view synthesis to eliminate high-frequency flaws in simple-texture regions.

### Inverse-Depth Uniform Sampling
Sampling strategy for depth in the GeNeRF component, using uniform sampling in inverse-depth space [S6]. Number of inverse-depth samples: 64 for IBRNet and DBARF. 128 for BARF and GARF [S6].

## Operating characteristics
- **Time Complexity**: The proposal network is small (4 layers, 256 units) compared to the main NeRF MLP, making the sampling rounds efficient [S4].
- **Memory Complexity**: Requires storing distances and weights for all levels. The proposal network uses significantly less memory than the main NeRF due to its smaller architecture [S4].
- **Measured Performance**: In unbounded scenes, this method reduces aliasing compared to using sampled points directly as endpoints [S1]. The dilation helps reduce aliasing by expanding intervals in high-weight regions [S3, unofficial].
- **Strengths**: Not given in the sources.
- **Limitations**: Not given in the sources.
- **When to use**: Not given in the sources.
- **When not to use**: Not given in the sources.

## Background
Mip-NeRF 360 Proposal Sampling was introduced in "Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields" [S1]. It builds on the original Mip-NeRF by adding a proposal network to guide sampling in unbounded scenes [S4]. The method is implemented in the MultiNeRF codebase [S3, unofficial]. It is used in various NeRF variants, including Zip-NeRF [S2] and NeRF-Casting [S1].

## Sources
[S1] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S2] Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01804, fetched 2026-10-26
[S3] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)
[S4] Analyzing the Internals of Neural Radiance Fields, https://doi.org/10.1109/cvprw63382.2024.00288, fetched 2026-10-26
[S5] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
[S6] DBARF: Deep Bundle-Adjusting Generalizable Neural Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00011, fetched 2026-10-29
[S7] HashPoint: Accelerated Point Searching and Sampling for Neural Rendering, https://doi.org/10.1109/cvpr52733.2024.00427, fetched 2026-10-27
