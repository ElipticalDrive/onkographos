# Partial Point Cloud Completion Optimization

Also called: Shape completion, free-space optimization

## Overview
This method optimizes an object-level latent code to reconstruct a complete 3D shape from a partial point cloud, using a generative prior (ObjectNet) to infer missing geometry, followed by a patch-level refinement stage to recover high-frequency details [S1]. It distinguishes itself from global implicit field methods by decoupling coarse shape completion from local detail recovery, allowing generalizable completion without per-scene network training [S1].

## How it works
**Inputs:**
* Partial point cloud derived from depth maps at fixed and per-scene random viewpoints [S1].
* ObjectNet (trained on the target category) and PatchNet (pre-trained on a different category, kept fixed) [S1].
* Initial object latent code estimate [S1].

**Outputs:**
* Optimized object latent code $z_{obj}$ and patch latent codes $z_{patch}$ representing the completed 3D shape [S1].

**Data Structures:**
* **Object Latent Code ($z_{obj}$):** A vector sampled from a multivariate Gaussian fitted to object latent codes obtained during ObjectNet training [S1].
* **Patch Latent Codes ($z_{patch}$):** Intermediate variables representing local patches of the shape, regressed during optimization [S1].
* **Extrinsics:** Camera parameters associated with the input depth maps [S1].

**Formulas and Losses:**
1. **Reconstruction Loss:** Measures the discrepancy between the rendered output and the input partial point cloud [S1].
2. **L2 Regularizer:** Applied to the latent codes to prevent overfitting [S1].
3. **Coverage Loss:** Ensures the generated shape covers the visible region of the input [S1].
4. **Free-Space Loss:** Encourages the network to regress positive values for samples located between the surface and the camera [S1].
5. **Extrinsics Losses:** Explicitly excluded during optimization to avoid detrimental effects on patches outside the partial point cloud [S1].

**Algorithm Steps:**
1. **Initialization:** Compute the average of the object latent codes obtained during ObjectNet training [S1].
2. **Global Optimization (600 iterations):**
   * Sample 8,000 points per iteration [S1].
   * Optimize $z_{obj}$, $z_{patch}$, and extrinsics to minimize the sum of Reconstruction Loss, L2 Regularizer, Coverage Loss, and Free-Space Loss [S1].
   * Update learning rate: Start at $\eta = 0.01$ [S1]. Halve $\eta$ every 200 iterations [S1].
   * Allocate 30% of samples for free-space loss and 70% for surface reconstruction [S1].
3. **Local Refinement (Last 100 iterations):**
   * Fix the extrinsics [S1].
   * Optimize $z_{obj}$ and $z_{patch}$ [S1].
   * Use a learning rate of $\eta = 0.001$ [S1].
   * This step integrates details not captured by the object-level prior [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def partial_point_cloud_completion(partial_pc, object_net, patch_net, training_latents):
    # 1. Initialization
    z_obj = sum(training_latents) / len(training_latents)
    z_patch = [0.0] * 256  # Not given in the sources.
    extrinsics = [0.0] * 12  # Not given in the sources.

    # 2. Global Optimization
    learning_rate = 0.01
    num_global_iters = 600
    lr_decay_step = 200
    samples_per_iter = 8000
    free_space_ratio = 0.3

    for i in range(num_global_iters):
        if i > 0 and i % lr_decay_step == 0:
            learning_rate /= 2.0

        # Sample rays/points
        n_surface = int(samples_per_iter * (1 - free_space_ratio))
        n_free = int(samples_per_iter * free_space_ratio)
        surface_samples = sample_rays(n_surface)
        free_space_samples = sample_rays(n_free)

        # Forward pass
        surface_outputs = evaluate_network(z_obj, z_patch, extrinsics, surface_samples)
        free_space_outputs = evaluate_network(z_obj, z_patch, extrinsics, free_space_samples)

        # Losses
        loss_recon = mean_squared_error(surface_outputs, partial_pc)
        loss_reg = l2_norm(z_obj) + l2_norm(z_patch)
        loss_cov = coverage_loss(surface_outputs)
        loss_free = free_space_loss(free_space_outputs)

        total_loss = loss_recon + loss_reg + loss_cov + loss_free

        # Update
        z_obj -= learning_rate * compute_gradient(total_loss, z_obj)
        z_patch -= learning_rate * compute_gradient(total_loss, z_patch)
        extrinsics -= learning_rate * compute_gradient(total_loss, extrinsics)

    # 3. Local Refinement
    refinement_lr = 0.001
    num_refinement_iters = 100

    for i in range(num_refinement_iters):
        samples = sample_rays(samples_per_iter)
        outputs = evaluate_network(z_obj, z_patch, extrinsics, samples)

        loss_recon = mean_squared_error(outputs, partial_pc)
        loss_reg = l2_norm(z_obj) + l2_norm(z_patch)
        loss_cov = coverage_loss(outputs)
        loss_free = free_space_loss(outputs)

        total_loss = loss_recon + loss_reg + loss_cov + loss_free

        z_obj -= refinement_lr * compute_gradient(total_loss, z_obj)
        z_patch -= refinement_lr * compute_gradient(total_loss, z_patch)
        # extrinsics are fixed, so no update

    return z_obj, z_patch

def sample_rays(n):
    # Not given in the sources. Standard ray/point sampling.
    return [random_vector() for _ in range(n)]

def evaluate_network(z_obj, z_patch, extrinsics, samples):
    # Not given in the sources. Standard differentiable rendering forward pass.
    return [object_net(z_obj) + patch_net(z_patch, extrinsics, s) for s in samples]

def mean_squared_error(pred, target):
    return sum((p - t)**2 for p, t in zip(pred, target)) / len(pred)

def l2_norm(vec):
    return sum(x**2 for x in vec)

def coverage_loss(outputs):
    # Not given in the sources. Standard differentiable coverage loss.
    return sum(max(0.0, 1.0 - o)**2 for o in outputs)

def free_space_loss(outputs):
    # Not given in the sources. Standard differentiable free-space loss.
    return sum(max(0.0, -o)**2 for o in outputs)

def compute_gradient(loss, param):
    # Standard autograd operation [G]
    return autograd.grad(loss, param, retain_graph=True)[0]
```

**Edge Cases and Pitfalls:**
* **Extrinsics Losses:** Including extrinsics losses during optimization has a detrimental effect on patches outside the partial point cloud; they must be excluded [S1].
* **PatchNet Pre-training:** PatchNet is pre-trained on a different object category and kept fixed, making the task more challenging than if it were category-specific [S1].
* **Baseline Comparison:** Baselines use versions where the eight final layers are pre-trained on all categories and fine-tuned on the target shape category [S1].

## Operating characteristics
* **Performance:** On the ShapeNet dataset, the method achieves higher F-scores than baselines across sofas and airplanes for both fixed and random viewpoints [S1]. For sofas (fixed viewpoint), it achieves an accuracy of 0.091 and F-score of 48.1, yielding 0.052 accuracy and 53.6 F-score after refinement [S1]. For sofas (random viewpoint), it achieves 0.077 accuracy and 49.2 F-score, yielding 0.053 accuracy and 52.4 F-score after refinement [S1]. For airplanes (fixed viewpoint), it achieves 0.058 accuracy and 60.5 F-score, yielding 0.041 accuracy and 67.7 F-score after refinement [S1]. For airplanes (random viewpoint), it achieves 0.056 accuracy and 59.4 F-score, yielding 0.043 accuracy and 65.8 F-score after refinement [S1].
* **Complexity:** The method requires 600 iterations of global optimization and 100 iterations of local refinement, using 8,000 samples per iteration [S1].
* **Strengths:** The two-stage approach allows the object prior to handle global shape completion while patch-level refinement captures local details [S1].
* **Limitations:** The method requires training ObjectNet on the target category while keeping PatchNet fixed, limiting applicability to categories covered by these networks [S1].

## Background
The method is part of the PatchNets framework, which introduces patch-based generalizable deep implicit 3D shape representations [S1]. It builds upon the Completion Framework, which uses two encoders for existing and missing parts [Parent]. The optimization strategy is inspired by techniques for shape completion from depth maps, such as those by Park et al. [S1].

## Sources
[S1] PatchNets: Patch-Based Generalizable Deep Implicit 3D Shape Representations, https://doi.org/10.1007/978-3-030-58517-4_18, fetched 2026-10-27
