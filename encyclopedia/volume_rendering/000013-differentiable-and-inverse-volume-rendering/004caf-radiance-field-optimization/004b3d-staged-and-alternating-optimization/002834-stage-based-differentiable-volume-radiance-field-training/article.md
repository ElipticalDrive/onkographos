# Stage-based Differentiable Volume/Radiance Field Training

Also called: Mitsuba radiance field optimization, TLIR training loop

## Overview
A stage-based optimization loop for differentiable volume or radiance field reconstruction that alternates between image-based and ray-based sampling modes, applies stochastic preconditioning with exponential alpha decay, and optionally upsamples parameters between stages [S1, unofficial]. Unlike [Staggered Optimization Scheme](5832-staggered-optimization-scheme.md) which focuses on temporal staggering, this method explicitly manages memory via ray batching and stabilizes gradients via stochastic preconditioning [S1, unofficial].

## How it works
**Inputs:** Training dataset (images, masks, optional depth/normals), scene definition (geometry, materials, sensors), and configuration parameters [G].
**Outputs:** Optimized radiance field parameters (MLP weights, grid densities), rendered test images, and PSNR metrics per stage [G].

**Data Structures:**
* `spn_state`: Dictionary storing stochastic preconditioning state [S1, unofficial].
    * `alpha` (float): Current preconditioning scale factor.
    * `step` (int): Iteration counter for SPN updates.
    * `gamma` (float): Exponential decay factor for alpha.

**Parameters:**
* `use_ray_batching` (bool): Selects sampling mode (`True` for ray-based, `False` for image-based) [S1, unofficial].
* `rays_per_batch` (int): Number of rays sampled per iteration in ray-based mode [S1, unofficial].
* `spp` (int): Samples per pixel for test image rendering [S1, unofficial].
* `num_iterations_per_stage` (int): Optimization iterations per training stage [S1, unofficial].
* `num_stages` (int): Total number of training stages for progressive upsampling [S1, unofficial].
* `enable_upsampling` (bool): Whether to upsample parameters between stages [S1, unofficial].
* `learning_rate` (float): Base learning rate for the optimizer [S1, unofficial].
* `stochastic_preconditioning_starting_alpha` (float): Initial alpha value for SPN decay [S1, unofficial].
* `stochastic_preconditioning_iterations` (int): Number of iterations over which alpha decays exponentially [S1, unofficial].
* `stochastic_preconditioning_update_interval` (int): Frequency of SPN state updates [S1, unofficial].
* `num_test_images` (int): Number of test images rendered for evaluation per stage [S1, unofficial].

**Algorithm:**
1. **Initialization:** Set integrator loss type. Initialize random number generator (RNG) with seed `stage_idx * 1000`. Initialize `spn_state` with `alpha = stochastic_preconditioning_starting_alpha` and `step = 0`. Compute `gamma` using exponential decay formula. If `stochastic_preconditioning_iterations` is 0, explicitly set `gamma` and `alpha` to 0.0 to prevent division by zero [S1, unofficial]. Initialize `losses` list.
2. **Stage Loop:** For `stage_idx` from 0 to `num_stages - 1`:
   * **Sampling Mode Selection:** If `use_ray_batching` is enabled, shuffle the pre-extracted `ray_batch` using the RNG, then sample `rays_per_batch` rays from the shuffled batch. Otherwise, select a random sensor index and sample all rays from that image using `sample_rays_from_image` [S1, unofficial].
   * **Rendering and Loss:** Retrieve current `spn_alpha` from `spn_state['alpha']`. Set AOV loss masks if available. Create an independent sampler seeded with `iteration_index` and ray count. Render rays with automatic gradient computation. Append the scalar loss value to `losses`. Step the optimizer. Perform post-step updates on the integrator [S1, unofficial].
   * **Stochastic Preconditioning Update:** Increment `spn_state['step']`. If `spn_state['step']` is a multiple of `stochastic_preconditioning_update_interval`, update `alpha` via exponential decay: $\alpha_{new} = \alpha_{old} \times \gamma$ [S1, unofficial].
   * **Iteration Check:** If `iteration_index` reaches `num_iterations_per_stage`, render `num_test_images` test images using the current scene state and `spp`, compute PSNR against reference images, and break the inner iteration loop [S1, unofficial].
   * **Upsampling:** If `enable_upsampling` is enabled and `stage_idx` is not the final stage, upsample integrator parameters and update the scene state before proceeding to the next stage [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_stage_based_field(config, scene, integrator, ray_batch=None):
    # Initialization
    rng = Random()
    rng.seed(config.stage_idx * 1000)
    
    spn_state = {
        'alpha': config.stochastic_preconditioning_starting_alpha,
        'step': 0
    }
    if config.stochastic_preconditioning_iterations > 0:
        spn_state['gamma'] = 1e-4 ** (1.0 / config.stochastic_preconditioning_iterations)
    else:
        spn_state['gamma'] = 0.0
        spn_state['alpha'] = 0.0
        
    losses = []
    
    for stage_idx in range(config.num_stages):
        # Sampling Mode Selection
        if config.use_ray_batching:
            rng.shuffle(ray_batch)
            rays = ray_batch[:config.rays_per_batch]
            rays_mi = convert_to_mitsuba_tensors(rays)
            target_colors = None
            masks = None
        else:
            sensor_idx = rng.randint(0, len(scene.sensors))
            rays, target_colors, masks = sample_rays_from_image(scene.sensors[sensor_idx])
            rays_mi = convert_to_mitsuba_tensors(rays)
            
        # Rendering and Loss
        spn_alpha = spn_state['alpha']
        sampler = IndependentSampler(seed=iteration_index * len(rays))
        rendered_colors, loss, aovs = integrator.render_rays_with_gradient(
            rays=rays_mi,
            target_colors=target_colors,
            sampler=sampler,
            scene=scene,
            spp=config.spp,
            spn_alpha=spn_alpha,
            aov_masks=masks
        )
        losses.append(loss)
        integrator.optimizer.step()
        integrator.post_step_update()
        
        # Stochastic Preconditioning Update
        spn_state['step'] += 1
        if spn_state['step'] % config.stochastic_preconditioning_update_interval == 0:
            spn_state['alpha'] *= spn_state['gamma']
            
        # Iteration Check
        if iteration_index == config.num_iterations_per_stage:
            for i in range(config.num_test_images):
                test_img = integrator.render_test_image(scene, spp=config.spp)
                compute_psnr(test_img, reference_images[i])
            break
            
        # Upsampling
        if config.enable_upsampling and stage_idx < config.num_stages - 1:
            upsample_integrator_parameters(integrator)
            update_scene_state(scene, integrator)
            
    return losses
```

**Edge Cases and Pitfalls:**
* **Division by Zero:** If `stochastic_preconditioning_iterations` is 0, `gamma` and `alpha` must be explicitly set to 0.0 to prevent invalid decay calculations [S1, unofficial].
* **Memory Overhead:** Ray-based mode requires pre-extracting and storing a large ray batch, while image-based mode samples rays on-the-fly, reducing memory but potentially increasing I/O or sensor access latency [S1, unofficial].
* **RNG State:** The RNG seed depends on `stage_idx`. Ensure the RNG is re-initialized or advanced correctly between stages to maintain reproducibility [S1, unofficial].

## Subtopics

### Three-Stage Inverse Rendering Training
A specific variant for inverse rendering that optimizes geometry, SVBRDF, and lighting in three distinct phases [S2].
* **Stage 1:** Optimizes SDF MLP $S(x)$ and outgoing radiance MLP $R$ using method [29] (NeRF) [S2].
* **Stage 2:** Samples 256 surface points, draws 16 rays per point, and performs sphere tracing to obtain visibility and incoming radiance. These serve as ground truth to supervise visibility MLP $V$ (via cross-entropy loss) and indirect illumination MLP $I$ (via L1 loss) [S2].
* **Stage 3:** Jointly optimizes diffuse albedo, roughness, and direct illumination by minimizing reconstruction loss $\ell_{recon}$ between renderings and observed images [S2].
* **Loss:** The full loss in the final stage is $\ell = \lambda_{recon} \ell_{recon} + \lambda_{KL} \ell_{KL} + \lambda_{s} \ell_{s}$ [S2].
* **Parameters:** $\lambda_{recon} = 1.0$, $\lambda_{KL} = 0.01$, $\lambda_{s} = 0.1$. Stages 2 and 3 run for 200 epochs each [S2].
* **When to choose:** Use when recovering detailed material properties (SVBRDF) and indirect illumination effects is required, rather than just geometry and direct lighting [S2].

## Operating characteristics
* **Time Complexity:** Linear with respect to the number of iterations per stage and the number of rays sampled per iteration. Upsampling adds a one-time cost per stage.
* **Memory Complexity:** Image-based mode requires $O(N)$ memory where $N$ is the number of pixels in the selected image. Ray-based mode requires $O(B)$ memory where $B$ is the size of the pre-extracted ray batch, which can be significant for high-resolution datasets [S1, unofficial].
* **Performance:** Stochastic preconditioning helps stabilize training in early stages by scaling gradients, potentially allowing for higher learning rates or faster convergence [S1, unofficial].
* **Strengths:** Flexible sampling strategies (image vs. ray-based) allow tuning for memory constraints. Progressive upsampling enables training of high-resolution fields that would otherwise be infeasible. Stochastic preconditioning improves gradient stability [S1, unofficial].
* **Limitations:** Ray-based mode requires significant memory for large datasets. Stochastic preconditioning introduces hyperparameters (`starting_alpha`, `iterations`, `update_interval`) that may require tuning [S1, unofficial].
* **When to use:** Suitable for large-scale differentiable volume/radiance field reconstruction where memory management and training stability are critical [S1, unofficial].
* **When not to use:** For small scenes where memory is not a constraint and simpler optimization schemes suffice, or when real-time training is required and the overhead of stage management is prohibitive.

## Background
The method originates from the TLIR (Two-Stage Inverse Rendering) project and its implementation in Mitsuba [S1, unofficial]. It was developed to address the challenges of training differentiable radiance fields, specifically focusing on memory-efficient sampling and gradient stabilization through stochastic preconditioning [S1, unofficial]. The three-stage variant for inverse rendering was introduced in "Modeling Indirect Illumination for Inverse Rendering" [S2].

## Sources
[S1] JackZhouSz/tlir, https://github.com/JackZhouSz/tlir, fetched 2026-10-27 (unofficial)
[S2] Modeling Indirect Illumination for Inverse Rendering, https://doi.org/10.1109/cvpr52688.2022.01809, fetched 2026-10-26
