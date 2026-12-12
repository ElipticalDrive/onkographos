# Stage-based Differentiable Volume/Radiance Field Training

Also called: Mitsuba radiance field optimization, TLIR training loop

## Overview
A stage-based optimization loop for differentiable volume or radiance field reconstruction that alternates between image-based and ray-based sampling modes, applies stochastic preconditioning with exponential alpha decay, and optionally upsamples parameters between stages [S1, unofficial]. It builds on [Staged and Alternating Optimization](12945-staged-and-alternating-optimization.md) by explicitly alternating sampling modes per iteration rather than staggering parameter updates [S1, unofficial].

## How it works
**Inputs:**
- Training dataset (posed images, masks, optional auxiliary data like depth/normals) [S1, unofficial].
- Reference images for PSNR evaluation [S1, unofficial].
- Configuration parameters (see below) [S1, unofficial].

**Outputs:**
- Optimized radiance field parameters (e.g., MLP weights, voxel grid values) [S1, unofficial].
- Rendered test images and PSNR metrics per stage [S1, unofficial].

**Data Structures:**
- `spn_state`: Dictionary with keys `alpha` (float, current preconditioning scale), `step` (int, iteration counter), and `gamma` (float, exponential decay factor) [S1, unofficial].
- `ray_batch`: Pre-extracted batch of rays used in ray-based mode [S1, unofficial].
- `losses`: List of scalar loss values recorded per iteration [S1, unofficial].

**Parameters:**
- `use_ray_batching` (bool): Selects between image-based and ray-based sampling modes [S1, unofficial].
- `rays_per_batch` (int): Number of rays sampled per iteration in ray-based mode [S1, unofficial].
- `spp` (int): Samples per pixel used for test image rendering [S1, unofficial].
- `num_iterations_per_stage` (int): Number of optimization iterations per training stage [S1, unofficial].
- `num_stages` (int): Total number of training stages for progressive upsampling [S1, unofficial].
- `enable_upsampling` (bool): Whether to upsample parameters between stages [S1, unofficial].
- `learning_rate` (float): Base learning rate for the optimizer [S1, unofficial].
- `stochastic_preconditioning_starting_alpha` (float): Initial alpha value for SPN decay [S1, unofficial].
- `stochastic_preconditioning_iterations` (int): Number of iterations over which alpha decays exponentially [S1, unofficial].
- `stochastic_preconditioning_update_interval` (int): Frequency of SPN state updates [S1, unofficial].

**Algorithm:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def stage_based_training_loop(config, scene, sensors, ray_batch, integrator, optimizer, reference_images):
    losses = []
    spn_state = {'alpha': config.stochastic_preconditioning_starting_alpha, 'step': 0}
    rng = Random(seed=config.stage_idx * 1000)

    if config.stochastic_preconditioning_iterations > 0:
        spn_state['gamma'] = 1e-4 ** (1.0 / config.stochastic_preconditioning_iterations)
    else:
        spn_state['gamma'] = 0.0
        spn_state['alpha'] = 0.0

    for stage_idx in range(config.num_stages):
        for iteration_idx in range(config.num_iterations_per_stage):
            if config.use_ray_batching:
                rng.shuffle(ray_batch)
                rays, target_colors, masks = ray_batch.sample(config.rays_per_batch)
            else:
                sensor_idx = rng.integers(0, len(sensors))
                rays, target_colors, masks = sample_rays_from_image(sensors[sensor_idx])

            sampler = IndependentSampler(seed=iteration_idx * config.rays_per_batch)
            spn_alpha = spn_state['alpha']
            rendered_colors, loss, aovs = integrator.render_rays_with_gradient(
                rays=rays,
                target_colors=target_colors,
                sampler=sampler,
                scene=scene,
                spp=config.spp,
                spn_alpha=spn_alpha
            )

            losses.append(loss)
            optimizer.step()
            integrator.post_step_update()

            if spn_state['step'] % config.stochastic_preconditioning_update_interval == 0:
                spn_state['alpha'] *= spn_state['gamma']
            spn_state['step'] += 1

        test_images = render_test_images(scene, config.num_test_images, config.spp)
        psnr = compute_psnr(test_images, reference_images)
        log_metrics(psnr)

        if config.enable_upsampling and stage_idx < config.num_stages - 1:
            upsample_parameters(integrator)
            update_scene_state(scene, integrator.parameters)

def sample_rays_from_image(sensor):
    film = sensor.film()
    width, height = film.size()
    num_pixels = width * height
    idx = arange(num_pixels)
    x = idx % width
    y = idx // width
    pos_x = (x + 0.5) / width
    pos_y = (y + 0.5) / height
    pos_sample = Point2f(pos_x, pos_y)
    rays, _ = sensor.sample_ray(time=0.0, wavelength=0.5, pos=pos_sample, aperture=Point2f(0.5, 0.5))
    target_colors = render_ground_truth(sensor)
    masks = compute_intersection_masks(rays)
    return rays, target_colors, masks
```

**Edge Cases and Pitfalls:**
- If `stochastic_preconditioning_iterations` is 0, `gamma` and `alpha` are explicitly set to 0.0 to prevent division by zero or invalid decay calculations [S1, unofficial].
- Ray-based mode samples from a pre-extracted batch, which reduces memory overhead and enables better data shuffling for large datasets compared to image-based mode [S1, unofficial].
- Image-based mode samples all rays from a single random image per iteration, which may be slower due to repeated ray generation but avoids pre-extraction memory costs [S1, unofficial].

## Subtopics

### Three-Stage Inverse Rendering Training
A specific variant for inverse rendering that optimizes geometry, visibility, indirect illumination, and material properties in three distinct stages [S2]. Stage 1 optimizes SDF MLP $S(x)$ and outgoing radiance MLP $R$ using the method from [29] [S2]. Stage 2 samples 256 surface points, draws 16 rays per point, performs sphere tracing to obtain visibility and incoming radiance, and supervises visibility MLP $V$ (via cross-entropy loss) and indirect illumination MLP $I$ (via L1 loss) [S2]. Stage 3 jointly optimizes diffuse albedo, roughness, and direct illumination by minimizing reconstruction loss $\ell_{recon}$ between renderings and observed images [S2]. The full loss in the final stage is $\ell = \lambda_{recon} \ell_{recon} + \lambda_{KL} \ell_{KL} + \lambda_{s} \ell_{s}$, with weights $\lambda_{recon} = 1.0$, $\lambda_{KL} = 0.01$, $\lambda_{s} = 0.1$ [S2]. Each of the latter two stages runs for 200 epochs [S2]. Choose this variant when explicit supervision of visibility and indirect illumination components is required for high-fidelity inverse rendering [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Ray-based mode requires storing the pre-extracted ray batch, which scales with dataset size and resolution, but reduces memory overhead compared to generating rays per iteration [S1, unofficial]. Image-based mode has lower memory overhead per iteration but may be slower due to repeated ray generation [S1, unofficial].
- **Measured Performance:** On a single RTX 3090 GPU, the two-stage variant (Stages 2 and 3 of the Three-Stage method) takes approximately 1 and 2 hours respectively for 200 epochs each [S2].
- **Scaling:** Upsampling allows training at lower resolutions initially, reducing memory requirements and enabling convergence to coarser structures before refining details [S1, unofficial].
- **Strengths:** Flexible sampling modes, progressive refinement, and stochastic preconditioning for stable training [S1, unofficial].
- **Limitations:** Ray batching requires pre-extraction of all rays; upsampling requires careful parameter interpolation [S1, unofficial].

## Background
Implemented in the Mitsuba 3 renderer [S1, unofficial]. The three-stage variant was introduced in "Modeling Indirect Illumination for Inverse Rendering" (CVPR 2022) [S2].

## Sources
[S1] JackZhouSz/tlir, https://github.com/JackZhouSz/tlir, fetched 2026-10-27 (unofficial)
[S2] Modeling Indirect Illumination for Inverse Rendering, https://doi.org/10.1109/cvpr52688.2022.01809, fetched 2026-10-26
