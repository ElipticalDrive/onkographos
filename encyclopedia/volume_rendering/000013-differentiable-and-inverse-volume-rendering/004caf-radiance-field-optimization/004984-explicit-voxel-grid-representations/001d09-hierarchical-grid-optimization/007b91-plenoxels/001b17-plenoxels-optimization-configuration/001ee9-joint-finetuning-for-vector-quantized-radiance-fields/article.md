# Joint Finetuning for Vector-Quantized Radiance Fields

Also called: VQ-DVGO, VQ-Plenoxels, VQ-TensoRF finetuning

## Overview
Joint finetuning is a post-compression optimization procedure applied to vector-quantized radiance fields to recover rendering quality lost during voxel pruning and codebook initialization [S1].

## How it works
The method recovers rendering quality in compressed radiance field representations through a sequence of pruning, initialization, and joint optimization [S1].

### Inputs and Outputs
- **Inputs**: A pre-trained radiance field model (DVGO, Plenoxels, or TensoRF), training images, camera poses, and a pruning quantile for cumulative score rates [S1].
- **Outputs**: A vector-quantized radiance field model with recovered rendering quality and up to 100× lower storage cost compared to uncompressed models [S1].

### Data Structures
The data structures depend on the specific variant being finetuned [S1]:
1. **DVGO Model**: Density grid, feature grid, and a shallow MLP for color estimation [S1].
2. **Plenoxels Model**: Density grid and a feature grid filled with spherical harmonic coefficients [S1].
3. **TensoRF Model**: Virtual grid for importance scoring, with points projected onto density and feature tri-planes by aggregating them along each axis [S1].

### Steps
1. **Pruning**: Prune less important voxels according to the quantile of the cumulative score rate [S1].
2. **Codebook Initialization**: Use only the pruned voxels for codebook initialization [S1].
3. **Joint Finetuning**: Begin joint finetuning with method-specific learning rates and exponential decay schedules [S1].

### Parameters and Schedules
The specific parameters for each variant are as follows [S1]:

**DVGO (VQ-DVGO)**
- Density grid learning rate: $8 \times 10^{-2}$ [S1].
- Feature grid and shallow MLP learning rate: $1.6 \times 10^{-3}$ [S1].
- Decay schedule: Exponential decay, scaling learning rates by $0.3$ every $10,000$ iterations [S1].
- Duration: $10,000$ iterations [S1].
- Batch size: $8,192$ rays per iteration [S1].

**Plenoxels (VQ-Plenoxels)**
- Duration: $25,600$ iterations, equivalent to two epochs in the original Plenoxels training [S1].
- Scheduler reset: Reset to the sixth epoch of the original setting [S1].

**TensoRF (VQ-TensoRF)**
- Learning rate: $5 \times 10^{-3}$ for all density tri-planes, feature tri-planes, and the shallow MLP [S1].
- Decay schedule: Exponential decay, scaling learning rate by $0.3$ every $30,000$ iterations [S1].
- Duration: $10,000$ iterations [S1].

### Formulas
The exponential learning rate decay follows:
$$L_{t} = L_{0} \cdot \gamma^{\lfloor t / \tau \rfloor}$$
where $L_t$ is the learning rate at iteration $t$, $L_0$ is the initial learning rate, $\gamma$ is the decay factor, and $\tau$ is the decay interval [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def joint_finetune(model, voxel_scores, config):
    # 1. Prune less important voxels according to the quantile of the cumulative score rate
    quantile = config['pruning_quantile']
    sorted_scores = sorted(voxel_scores)
    threshold = sorted_scores[int(quantile * len(sorted_scores))]
    active_mask = voxel_scores >= threshold
    model.prune_voxels(active_mask)

    # 2. Use only the pruned voxels for codebook initialization
    # [Comment: Source does not specify the codebook initialization algorithm]
    model.initialize_codebook(active_mask)

    # 3. Begin joint finetuning with method-specific learning rates and exponential decay schedules
    lr_density = config.get('lr_density', config['lr'])
    lr_feature = config.get('lr_feature', config['lr'])
    lr_mlp = config.get('lr_mlp', config['lr'])
    decay_factor = config['decay_factor']
    decay_interval = config['decay_interval']
    num_iterations = config['num_iterations']
    rays_per_iter = config['rays_per_iter']

    current_lr_density = lr_density
    current_lr_feature = lr_feature
    current_lr_mlp = lr_mlp

    for iteration in range(num_iterations):
        rays = generate_rays(rays_per_iter, model.camera_poses)
        rendered = model.forward(rays)
        loss = sum((r - g) ** 2 for r, g in zip(rendered, rays.targets)) / len(rendered)
        grads = compute_gradient(loss, model.parameters())

        model.parameters()['density'] -= current_lr_density * grads['density']
        model.parameters()['feature'] -= current_lr_feature * grads['feature']
        model.parameters()['mlp'] -= current_lr_mlp * grads['mlp']

        if (iteration + 1) % decay_interval == 0:
            current_lr_density *= decay_factor
            current_lr_feature *= decay_factor
            current_lr_mlp *= decay_factor

    return model

def generate_rays(count, poses):
    # Standard ray generation from camera poses and image grid
    return [ray for ray in sample_from_poses(poses, count)]

def compute_gradient(loss, params):
    # Standard automatic differentiation via backpropagation
    return autograd.grad(loss, params, retain_graph=True)
```

### Edge Cases and Pitfalls
- **Scheduler Reset**: For Plenoxels, the learning rate scheduler is reset to the sixth epoch of the original setting [S1].
- **Precision and Boundaries**: Standard differentiable rendering precision limits apply during gradient computation through the quantized grids [G].

## Subtopics

### [Atlas Finetuning with Sparse Adam](2711-atlas-finetuning-with-sparse-adam.md)
A post-baking optimization step that refines only texel colors for 3,000 iterations while freezing geometry and view-dependent color parameters. It distinguishes itself from continuing neural teacher training by eliminating hash collisions inherent in the original hash grid and leveraging a larger parameter count (5–29× more) to exceed the teacher's performance. Choose this when recovering rendering quality after compression into a texture atlas is required.

## Operating characteristics
- **Storage Cost**: Achieves up to 100× lower storage cost compared to uncompressed models while preserving rendering quality [S1].
- **Performance**: Effectively preserves rendering quality, including fine details, compared to the uncompressed model [S1].
- **Computational Cost**: Finetuning duration varies by variant: 10,000 iterations for DVGO and TensoRF, and 25,600 iterations for Plenoxels [S1].
- **Scalability**: Not given in the sources.
- **Strengths**: Significant compression with minimal quality loss; recovers quality lost during quantization [S1].
- **Limitations**: Performance depends on the underlying grid structure and the chosen pruning quantile [S1].

## Background
Joint finetuning for vector-quantized radiance fields was introduced in "Compressing Volumetric Radiance Fields to 1 MB" [S1]. The method addresses the challenge of compressing neural radiance fields while maintaining high rendering quality by applying targeted gradient-based optimization after quantization and pruning [S1].

## Sources
[S1] Compressing Volumetric Radiance Fields to 1 MB, https://doi.org/10.1109/cvpr52729.2023.00411, fetched 2026-10-26
