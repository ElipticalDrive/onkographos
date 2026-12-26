# Optimization Schedule


## Overview
An optimization schedule defines the temporal progression of parameter updates, resolution levels, and loss weights during the training of differentiable volume rendering or radiance field models [G]. It addresses the problem of non-convex optimization landscapes where naive gradient descent fails to converge to high-fidelity solutions due to local minima or conflicting objectives [G]. Unlike simultaneous optimization, it decouples the problem into sequential stages or adaptive phases, progressively increasing model complexity or restricting parameter freedom to guide the optimizer [G]. Builds on [Staged and Alternating Optimization](12945-staged-and-alternating-optimization.md).

## How it works
The method consists of a sequence of phases, each characterized by specific active parameters, resolution constraints, and optimization hyperparameters. The general workflow follows these steps:

1.  **Initialization**: Initialize the scene representation with coarse parameters. Opacity is scaled by the number of input views to ensure gradient propagation [S1].
2.  **Staged Execution**: Iterate through predefined stages. Freeze parameters not active in the current stage (e.g., keep the rotation matrix as identity) [S1]. Adjust the resolution of spatial representations (e.g., displacement maps, octree depth) [S2, S4]. Monitor convergence metrics to dynamically deactivate subdivision or pruning [S4].
3.  **Refinement**: Final stages involve full optimization of all parameters with high-resolution representations [S1, S4].

### Inputs and Outputs
*   **Inputs**: Initial scene parameters $\theta_0$, input images $\mathcal{I}$, camera poses $\mathcal{C}$ (if known), optimization hyperparameters (learning rate, optimizer type) [G].
*   **Outputs**: Optimized scene parameters $\theta^*$, reconstructed volume or radiance field [G].

### Data Structures
*   **Scene Representation**: Varies by variant (e.g., 3D Gaussians [S1], displacement maps [S2], octrees [S4]).
*   **Convergence Metric**: $\Delta SSIM_t = SSIM_t - SSIM_{t-1000}$ [S4].

### Formulas
*   **Sky Loss** (for background pruning):
    $$ \mathcal {L}_{\text {sky}} = \frac {1}{|\mathcal {M}_{\text {sky}}|} \sum _{i \in \mathcal {M}_{\text {sky}}} (T_{\text {final}, i} - 1)^2 $$
    where $T_{\text {final}, i}$ is the residual transmittance at the terminal boundary [S4].
*   **Convergence Threshold**:
    $$ \Delta SSIM < \epsilon \implies \text{Deactivate Subdivision} $$
    where $\epsilon$ is a small threshold [S4].

### Pseudocode
The following pseudocode illustrates a generic staged optimization schedule, incorporating elements from the cited sources. Standard differentiable rendering and loss operations are marked [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimization_schedule(params, images, cameras, config):
    # [G] Standard optimizer initialization
    optimizer = Optimizer(params, lr=config.lr)
    ssim_history = []
    bg_subdivision_active = True
    bg_pruning_active = False
    pruning_step_start = 0

    # Stage 1: Coarse Alignment / Pre-optimization
    for step in range(1, config.stage1_iters + 1):
        optimizer.zero_grad()
        render = render_scene(params, cameras) # [G]
        loss = mean_squared_error(render, images) # [G]
        loss.backward()
        optimizer.step()

        if config.variant == "global_transport":
            # [S3] Scale velocity of first frame according to schedule
            velocity = params.velocity[0]
            velocity *= config.velocity_scale_factors[step]

    # Stage 2: Regularized / Multi-scale / Adaptive Optimization
    for step in range(config.stage1_iters + 1, config.total_iters + 1):
        optimizer.zero_grad()

        # [S1] Freeze rotation and scale in first 8,000 steps of regularized phase
        if step <= config.stage1_iters + 8000:
            params.rotation.requires_grad = False
            params.scale.requires_grad = False
            # Eq. 9 not provided in sources; assign scale based on view count [S1]
            params.scale.assign_scale_from_view_count(config.num_views)

        render = render_scene(params, cameras) # [G]
        loss = mean_squared_error(render, images) # [G]

        # [S4] Adaptive pruning for background octree
        if config.variant == "adaptive":
            current_ssim = compute_ssim(render, images) # [G]
            ssim_history.append(current_ssim)
            if len(ssim_history) >= 1000:
                delta_ssim = ssim_history[-1] - ssim_history[-1000]
                if delta_ssim < config.epsilon and bg_subdivision_active:
                    bg_subdivision_active = False
                    bg_pruning_active = True
                    pruning_step_start = step
            if bg_pruning_active and (step - pruning_step_start) < 2000:
                # [G] Standard voxel pruning based on density threshold
                prune_low_density_voxels(params.bg_octree, threshold=config.density_threshold)
            elif bg_pruning_active and (step - pruning_step_start) >= 2000:
                bg_pruning_active = False

        # [S2] Progressively increase resolution every 40 steps
        if config.variant == "multi_scale_shape":
            if step % 40 == 0:
                params.displacement_map.resize_up()
                params.reflectance_map.resize_up()
                # [S2] Ensure reflectance resolution stays below displacement resolution
                if params.reflectance_map.resolution >= params.displacement_map.resolution:
                    params.reflectance_map.resize_down()

        loss.backward()
        optimizer.step()

        # [S1] Freely optimize rotation and scale in final 5,000 steps
        if step > config.stage1_iters + 8000:
            params.rotation.requires_grad = True
            params.scale.requires_grad = True

    # Stage 3: Final Refinement (Adaptive)
    if config.variant == "adaptive":
        for step in range(config.total_iters + 1, config.total_iters + 3000):
            optimizer.zero_grad()
            render = render_scene(params, cameras) # [G]
            loss = mean_squared_error(render, images) # [G]
            loss.backward()
            optimizer.step()
            # [S4] Foreground asset octrees {Oi} bypass early deactivation and subdivide independently

    return params
```

### Parameters
*   **Optimizer**: Adam [S1].
*   **Iterations**:
    *   Coarse Alignment: 1,000 [S1].
    *   Regularized Optimization: 13,000 [S1].
    *   Multi-scale Shape: 300–500 steps [S2].
    *   Adaptive Refinement: 3,000 iterations [S4].
*   **Resolution Updates**: Every 40 steps for displacement and reflectance textures [S2].
*   **Samples per Pixel**: 16 for optimization rendering [S2].
*   **Views**: 4–7 different views [S2].

### Edge Cases and Pitfalls
*   **Local Minima**: Naive gradient descent gets stuck in local minima; multi-scale approaches help by reconstructing low-frequency features first [S2].
*   **Gradient Propagation**: Opacity initialization must be adjusted based on the number of views to ensure gradients propagate [S1].
*   **Resolution Mismatch**: In coupled phases, density and velocity may operate at different resolutions; densities must be down-sampled to match velocity resolution [S3].
*   **Background Leakage**: Without sky loss, background primitives may generate color instead of using the environment map [S4].

## Subtopics

### [SAMURAI Optimization Schedule](18655-samurai-optimization-schedule.md)
The SAMURAI optimization schedule is a staged training procedure for jointly estimating camera poses, geometry (shape), Bidirectional Reflectance Distribution Functions (BRDF), and illumination from unconstrained real-world image collections. It solves the problem of decomposing complex scenes captured under varying backgrounds and illuminations where ground-truth poses are unavailable or noisy. It distinguishes itself from alternatives like BARF by using a camera multiplexing strategy and specific fading weights ($\lambda$) to handle coarse pose initialization and high-frequency texture reconstruction, which BARF fails to do accurately when initialization is too noisy.

### Multi-scale shape optimization
This variant initializes the scene with a mesh whose shape and topology are similar to the target object, assigning a constant displacement map and texture [S2]. It performs gradient descent using momentum, learning rate decay, maximum step size in parameter space, and the CIELAB $\Delta E$ distance metric [S2]. It progressively increases degrees of freedom by transitioning to finer resolutions of displacement and reflectance textures every 40 steps [S2]. Reflectance texture resolution should be below that of displacement maps at the beginning of optimization to prioritize shape reconstruction over texture details [S2]. Typical parameters include 300–500 optimization steps, 8 path pairs per pixel, 4–7 different views, and 16 samples per pixel [S2].

### Hyperparameter Schedule
Used in Global Transport for Fluid Reconstruction, this schedule involves a pre-optimization phase where the velocity of the first frame is scaled 4 times (14→18→21→25→30) [S3]. In the coupled phase, density and velocity are synchronized and scaled an additional 8 times (30→36→43→51→62→74→88→106→128) [S3]. The first frame velocity optimization operates on a lower resolution than the densities $\rho_t, \rho_{t+1}$, requiring densities to be temporarily down-sampled (with filtering) to match velocity resolution [S3]. No smoothness regularization is used for density or velocity [S3].

### Adaptive Optimization Schedule
This schedule dynamically determines convergence to deactivate background octree subdivision and prune low-density voxels, while keeping foreground asset octrees active [S4]. It monitors structural rendering improvements every 1,000 iterations using $\Delta SSIM = SSIM_t - SSIM_{t-1000}$ [S4]. Once $\Delta SSIM$ falls below a threshold $\epsilon$, background octree subdivision is deactivated [S4]. The background octree then undergoes two pruning cycles (2,000 iterations total) to eliminate residual low-density voxels, followed by a final 3,000-iteration refinement phase with frozen subdivision and pruning [S4]. Foreground asset octrees $\{O_i\}$ bypass early deactivation and subdivide independently throughout training [S4].

## Operating characteristics
*   **Time Complexity**: Generally linear with respect to the number of iterations, but each iteration's cost depends on the resolution and scene complexity [G]. Multi-scale methods reduce early iteration costs by using lower resolutions [G].
*   **Memory Complexity**: Depends on the scene representation [G]. Adaptive schedules reduce memory usage by pruning low-density voxels [S4]. Global Transport methods may require significant memory for back-propagation through long sequences, mitigated by gradient checkpointing or reduced path bounces [S3].
*   **Performance**: Staged and multi-scale approaches significantly improve convergence quality and final reconstruction fidelity compared to naive optimization, especially for complex scenes with specular reflections or sparse views [S1, S2].
*   **Strengths**: Avoids local minima, handles ambiguous problems (e.g., shape-texture disentanglement), and manages computational resources by focusing on coarse details first [S2].
*   **Limitations**: Requires careful tuning of stage transitions and hyperparameters [G]. May increase total training time due to multiple phases [G].

## Background
Optimization schedules have been developed to address the challenges of training differentiable volume rendering and radiance field models [G]. Early works like SAMURAI [S1] introduced staged optimization for joint pose and appearance estimation. Multi-scale shape optimization [S2] was proposed to handle the ambiguity between geometry and texture in inverse rendering. Global Transport methods [S3] utilized hyperparameter scheduling for fluid reconstruction. More recently, adaptive schedules [S4] have been introduced to dynamically manage scene complexity during training.

## Sources
[S1] CoherentGS: Sparse Novel View Synthesis with Coherent 3D Gaussians, https://doi.org/10.1007/978-3-031-73404-5_2, fetched 2026-10-27
[S2] Reparameterizing discontinuous integrands for differentiable rendering, https://doi.org/10.1145/3355089.3356510, fetched 2026-10-26
[S3] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
[S4] DrivingVoxels: Compositional Sparse Voxel Rasterization for Dynamic Driving Scene Reconstruction, https://doi.org/10.48550/arxiv.2606.23031, fetched 2026-10-26
