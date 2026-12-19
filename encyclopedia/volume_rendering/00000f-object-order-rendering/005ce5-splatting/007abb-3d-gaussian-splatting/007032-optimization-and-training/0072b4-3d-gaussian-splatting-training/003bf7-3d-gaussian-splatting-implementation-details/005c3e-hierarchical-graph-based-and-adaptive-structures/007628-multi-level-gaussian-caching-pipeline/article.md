# Multi-Level Gaussian Caching Pipeline

Also called: gscache

## Overview
The Multi-Level Gaussian Caching Pipeline (gscache) is a hierarchical optimization framework for 3D Gaussian Splatting that maintains multiple independent levels of Gaussian splats, each rasterized and optimized against cached reference radiance samples [S1, unofficial]. It enables progressive refinement and accelerated training by decoupling the optimization of different spatial or frequency resolutions [S1, unofficial]. Unlike flat Gaussian lists or single-resolution hierarchies, gscache rasterizes each level independently against its own cached target, allowing lower levels to capture coarse structure while higher levels refine details, without requiring explicit cross-level gradient propagation during the rasterization step [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Inputs**: A scene represented by a set of 3D Gaussians (position, covariance/scale, rotation, opacity, spherical harmonic coefficients), camera parameters (view/projection matrices), and a configuration specifying the number of pyramid levels and optimization hyperparameters [G].
*   **Outputs**: Optimized Gaussian parameters for each level, and rendered images (or cached radiance samples) for each level [G].

### Data Structures

#### `gscache_config`
Configuration parameters for the pipeline [S1, unofficial].
*   `sh_degree`: Degree of spherical harmonics (int).
*   `n_levels`: Number of pyramid levels (int). Default: 3. Range: 1 to `MAX_NUM_CACHE_LEVELS` (16) [S1, unofficial].
*   `subsample_levels`: Boolean flag for subsampling strategy [S1, unofficial].
*   `scene_extent`: Extent of the scene (float) [S1, unofficial].
*   `size_threshold`: Minimum size for Gaussian splitting (int) [S1, unofficial].
*   `gradient_threshold`: Minimum gradient magnitude to trigger densification (float). Default: 0.0002 [S1, unofficial].
*   `opacity_threshold`: Minimum opacity to retain a Gaussian (float). Default: 0.005 [S1, unofficial].
*   `densification_interval`: Iterations between densification steps (int). Default: 100 [S1, unofficial].
*   `max_densification_iteration`: Maximum densification iterations (int). Default: 1000 [S1, unofficial].
*   `opacity_reset_interval`: Iterations between opacity resets (int). Default: 250 [S1, unofficial].
*   `max_opacity_reset_iteration`: Maximum opacity reset iterations (int). Default: $2^{20}$ (1,048,576) [S1, unofficial].
*   `background`: Background color (glm::vec3) [S1, unofficial].
*   `loss_fn`: Loss function type (enum: `GSCACHE_LOSS_FUNCTION_MSE` or `GSCACHE_LOSS_FUNCTION_HDR`) [S1, unofficial].

#### `gscache_context`
Global state managing the pipeline [S1, unofficial].
*   `version`: Context version (int) [S1, unofficial].
*   `config`: Configuration object [S1, unofficial].
*   `iterations`: Vector of iteration counters, one per level (`std::vector<size_t>`) [S1, unofficial].
*   `models`: Vector of Gaussian models, one per level (`std::vector<GaussianModel*>`) [S1, unofficial].
*   `forward_results`: Vector of forward rasterization results (`std::vector<DiffRasterizerForwardResult*>`) [S1, unofficial].
*   `backward_results`: Vector of backward rasterization results (`std::vector<DiffRasterizerBackwardResult*>`) [S1, unofficial].
*   `camera`: Current camera object [S1, unofficial].
*   `rasterizer`: Differentiable rasterizer instance [S1, unofficial].
*   `sample_factor_c`: Scaling factor for sampling strategy (float) [S1, unofficial].
*   `device_context`: GPU-side context structure [S1, unofficial].
*   `device_radiance_samples`: Vector of PyTorch tensors storing cached radiance for each level [S1, unofficial].
*   `device_betas`: Shared PyTorch tensor storing beta values for importance sampling [S1, unofficial].

#### `gscache_device_context`
GPU-side structure for efficient access during rasterization and sampling [S1, unofficial].
*   `n_levels`: Number of levels [S1, unofficial].
*   `height`, `width`: Image dimensions [S1, unofficial].
*   `sample_factor_c`: Sampling scaling factor [S1, unofficial].
*   `cache_levels`: Array of pointers to cached radiance buffers (`gscache_vec3f*`), size `MAX_NUM_CACHE_LEVELS` [S1, unofficial].
*   `radiance_samples`: Array of pointers to current radiance samples (`gscache_vec3f*`), size `MAX_NUM_CACHE_LEVELS` [S1, unofficial].
*   `betas`: Pointer to beta values tensor (`float*`) [S1, unofficial].

### Algorithm Steps
1.  **Initialize Context**: Allocate `gscache_context`, set version to 0, copy config [S1, unofficial]. Loop $i$ from 0 to $n_{levels}-1$: push 0 to `iterations`, create new `GaussianModel` with specified `sh_degree`, create new `DiffRasterizerForwardResult`, create new `DiffRasterizerBackwardResult`, create empty PyTorch tensor for `device_radiance_samples[i]` [S1, unofficial]. Create shared PyTorch tensor for `device_betas`, create `DiffRasterizer` with background color, create `Camera` [S1, unofficial].
2.  **Update Device Context**: If `device_context` exists, free it via `cudaFree` [S1, unofficial]. Populate local `device_context` struct: `radiance_samples[i]` = pointer to `context->device_radiance_samples[i].data_ptr<float>()`, `cache_levels[i]` = pointer to `context->forward_results[i]->framebuffer.getRGBPtr()`, `width`/`height` from framebuffer, `betas` = `context->device_betas->data_ptr<float>()`, `n_levels` = `config->n_levels`, `sample_factor_c` = `config->sample_factor_c` [S1, unofficial]. `cudaMalloc` `device_context_ptr`, `cudaMemcpy` host struct to `device_context_ptr`, assign to `context->device_context` [S1, unofficial].
3.  **Rasterize Level**: If $l \ge n_{levels}$, return [S1, unofficial]. Call `context->rasterizer->forward(*context->models[l], *context->camera, *context->forward_results[l])` [S1, unofficial]. Fill `device_betas` with 1.0 [S1, unofficial].
4.  **Update Level**: If $l \ge n_{levels}$, return [S1, unofficial]. Set `expected` = `device_radiance_samples[l]` [S1, unofficial]. Compute gradient: if `loss_fn` == `GSCACHE_LOSS_FUNCTION_MSE`, `gradient` = `util::mseLossGradient(framebuffer.getRGB(), expected)`; if `loss_fn` == `GSCACHE_LOSS_FUNCTION_HDR`, `gradient` = `util::hdrLossGradient(framebuffer.getRGB(), expected)` [S1, unofficial]. Call `context->rasterizer->backward(*context->models[l], *context->camera, *context->forward_results[l], gradient, *context->backward_results[l])` [S1, unofficial]. Fill `device_radiance_samples[l]` with 0 [S1, unofficial].
5.  **Optimize Level**: If $l \ge n_{levels}$, return [S1, unofficial]. Increment `context->iterations[l]` [S1, unofficial]. Compute learning rate factor: $factor = \frac{1.0}{1.0 + \log(frameid + 1)}$ [S1, unofficial]. Call `context->models[l]->updateLearningRate(factor)` [S1, unofficial]. Call `context->models[l]->updateGradients(*context->backward_results[l])` [S1, unofficial]. Call `context->models[l]->updateDensificationStats(*context->backward_results[l])` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def mse_loss_gradient(rendered, expected):
    # Standard MSE gradient: d/dx (1/N * ||x - y||^2) = 2/N * (x - y) [G]
    return (rendered - expected)

def hdr_loss_gradient(rendered, expected):
    # Standard HDR gradient (e.g., log-L1 or similar) [G]
    return (rendered - expected) / (expected + 1e-8)

def gscache_rasterize_level(context, level):
    if level >= context.config.n_levels:
        return
    context.rasterizer.forward(context.models[level], context.camera, context.forward_results[level])
    context.device_betas.fill_(1.0)

def gscache_update_level(context, level):
    if level >= context.config.n_levels:
        return
    expected = context.device_radiance_samples[level]
    framebuffer_rgb = context.forward_results[level].framebuffer.get_rgb()
    if context.config.loss_fn == 'MSE':
        gradient = mse_loss_gradient(framebuffer_rgb, expected)
    elif context.config.loss_fn == 'HDR':
        gradient = hdr_loss_gradient(framebuffer_rgb, expected)
    context.rasterizer.backward(context.models[level], context.camera, context.forward_results[level], gradient, context.backward_results[level])
    context.device_radiance_samples[level].zero_()

def gscache_optimize_level(context, level, frameid):
    if level >= context.config.n_levels:
        return
    context.iterations[level] += 1
    factor = 1.0 / (1.0 + math.log(frameid + 1))
    context.models[level].update_learning_rate(factor)
    context.models[level].update_gradients(context.backward_results[level])
    context.models[level].update_densification_stats(context.backward_results[level])

def gscache_query_cache(context, query):
    # Device-side sampling logic
    q = min(context.sample_factor_c * gscache_luminance(query.throughput), 1.0)
    p = 1.0 - q
    result = {'cache_hit': False, 'L': query.L, 'throughput': query.throughput}
    if q < 0.9:
        beta_idx = query.v * context.width + query.u
        beta = context.betas[beta_idx]
        if query.rand01 < p:
            cache_idx = query.scatter_index
            cache_L = context.cache_levels[cache_idx][beta_idx]
            result['L'] = cache_L / beta
            result['throughput'] = query.throughput
            result['cache_hit'] = True
        else:
            context.betas[beta_idx] = beta * q
            result['throughput'] = query.throughput / q
    return result

def gscache_luminance(L):
    return 0.212671 * L.x + 0.715160 * L.y + 0.072169 * L.z
```

### Parameters
*   `n_levels`: Number of pyramid levels. Default: 3 [S1, unofficial].
*   `gradient_threshold`: Minimum gradient magnitude for densification. Default: 0.0002 [S1, unofficial].
*   `opacity_threshold`: Minimum opacity to retain Gaussian. Default: 0.005 [S1, unofficial].
*   `densification_interval`: Iterations between densification. Default: 100 [S1, unofficial].
*   `max_densification_iteration`: Max densification iterations. Default: 1000 [S1, unofficial].
*   `opacity_reset_interval`: Iterations between opacity resets. Default: 250 [S1, unofficial].
*   `max_opacity_reset_iteration`: Max opacity reset iterations. Default: $2^{20}$ [S1, unofficial].
*   `sample_factor_c`: Scaling factor for sampling strategy [S1, unofficial].

### Edge Cases and Pitfalls
*   **Subsampling Randomization**: The subsampling strategy assumes the input point cloud is spatially randomized [S1, unofficial]. If not, subsampling may cluster Gaussians or leave gaps [S1, unofficial]. The source code includes a `FIXME` comment noting this limitation [S1, unofficial].
*   **Precision**: The use of floating-point arithmetic for luminance and beta updates may introduce precision errors in extreme HDR scenarios [G].
*   **Boundary Conditions**: The `gscache_clamp` function ensures values stay within [0, 1], but edge cases near 0 or 1 may affect sampling stability [G].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: Not given in the sources.
*   **Strengths**: Progressive refinement, reduced training time, modular optimization per level [S1, unofficial].
*   **Limitations**: Requires careful tuning of level-specific parameters, potential artifacts if levels are not well-separated, and memory overhead for caching [G].
*   **When to Use**: Large-scale scenes, long training runs, or when progressive refinement is desired [G].
*   **When Not to Use**: Small scenes, real-time rendering with strict memory constraints, or when single-resolution optimization is sufficient [G].

## Background
The Multi-Level Gaussian Caching Pipeline (gscache) was introduced in an unofficial GitHub repository [S1, unofficial]. It extends the 3D Gaussian Splatting framework by introducing a hierarchical optimization structure [S1, unofficial]. The method leverages the idea that different spatial frequencies can be optimized independently, using cached radiance samples to guide the optimization process [S1, unofficial]. This approach is particularly useful for large-scale scenes where traditional single-resolution optimization may be inefficient [S1, unofficial].

## Sources
[S1] DBauer15/gscache, https://github.com/DBauer15/gscache, fetched 2026-10-26 (unofficial)
