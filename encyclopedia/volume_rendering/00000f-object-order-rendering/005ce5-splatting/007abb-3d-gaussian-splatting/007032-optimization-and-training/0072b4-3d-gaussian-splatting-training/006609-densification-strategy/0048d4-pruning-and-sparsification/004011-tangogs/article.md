# TangoGS

## Overview
TangoGS is a density control strategy for 3D Gaussian Splatting that automatically scales the Gaussian population to match capture size without per-scene tuning [S1, unofficial]. It combines a capture-derived learning allowance (model sizing) with training-based adaptation (quality feedback) to determine the final number of Gaussians [S1, unofficial]. Unlike sibling methods that rely on fixed thresholds or per-capture calibration, TangoGS uses a square-root scaling of track-adjusted pixels for the budget and dynamic PSNR-based pruning to select the final subset [S1, unofficial].

## How it works
**Inputs:**
- Sparse reconstruction model (tracks, image list) [S1, unofficial].
- Training images (resolution $W \times H$) [S1, unofficial].
- Training configuration (total iterations, seeds) [S1, unofficial].

**Outputs:**
- A set of 3D Gaussians optimized for the scene [S1, unofficial].

**Data Structures:**
- **Gaussian Population:** Parameters (position, covariance, opacity, SH coefficients) [S1, unofficial].
- **Cluster Alignment:** Parameters are organized into Morton-ordered groups of 128 elements to align with batch removal operations [S1, unofficial].
- **Sensitivity Scores:** Accumulated per-Gaussian scores during the backward pass, stored in a buffer aligned with the Gaussian population [S1, unofficial].

**Constants:**
- $g \approx 0.063362106$: Effective Gaussian count scaling factor [S1, unofficial].
- $T_{\text{ref}} = 2,462,476$: Reference count (geometric mean of linear allowances on 13 standard scenes) [S1, unofficial].
- $s = 1.7$: Multiplier for final selection keep fraction [S1, unofficial].
- $c = 0.0075$: PSNR sensitivity coefficient [S1, unofficial].
- $P^* = 20$ dB: Threshold below which no pruning occurs [S1, unofficial].
- Opacity decay factor: 0.5 per step, floor 1/128 [S1, unofficial].
- Split/clone gradient threshold: 0.001 [S1, unofficial].
- SH learning-rate divisor: 20 [S1, unofficial].

**Steps:**

1. **Calculate Learning Allowance:**
   Compute the track-adjusted pixel count $\mathcal{A}$ from the sparse model [S1, unofficial]. The linear allowance $T_{\text{lin}}$ is:
   $$ T_{\text{lin}} = \text{round} \left[ 0.90 \cdot \text{round}(0.07040234 \cdot \mathcal{A}) \right] $$
   The cap allowance $T_{\text{cap}}$ is:
   $$ T_{\text{cap}} = \text{round} \left[ T_{\text{ref}} \cdot \left( \frac{T_{\text{lin}}}{T_{\text{ref}}} \right)^{0.5} \right] $$
   [S1, unofficial]

2. **Initialize Training:**
   Start with an initial Gaussian population (e.g., from SfM points) [S1, unofficial]. Set training seeds (e.g., 4114, 4115) to fix view order and stochastic draws [S1, unofficial].

3. **Training Loop (Iterative):**
   For each training iteration:
   - Render image and compute photometric loss [S1, unofficial].
   - Backward pass: Accumulate sensitivity scores for each Gaussian [S1, unofficial]. The scoring kernel substitutes a unit upstream image multiplier during the loss backward pass [S1, unofficial].
   - Update parameters using Adam. Apply opacity decay (factor 0.5, floor 1/128) instead of reset [S1, unofficial]. Reduce SH learning rate by divisor 20 [S1, unofficial].

4. **Epoch Completion:**
   After processing all training views (one epoch):
   - Compute mean per-image PSNR $P$ over the training views [S1, unofficial].
   - Check if a growth or pruning event is scheduled [S1, unofficial].

5. **Growth Event (Densification):**
   Triggered at fixed intervals (5 epochs apart for $\ge 150$ epochs, scaled for shorter runs) [S1, unofficial].
   - Calculate target $T_{\text{adapt}} = \rho \cdot T_{\text{cap}}$, where $\rho$ is derived from $P$ (see Step 6) [S1, unofficial].
   - Perform budgeted densification: Add Gaussians (split/clone based on gradient magnitude $> 0.001$) to ramp linearly from the current point count to $T_{\text{adapt}}$ over the growth window [S1, unofficial].
   - Newly created Gaussians are exempt from immediate pruning [S1, unofficial].

6. **Pruning Event (Soft Prune):**
   Triggered after some growth events (starts at ~9% of training) [S1, unofficial].
   - Calculate keep fraction $\rho$:
     $$ \rho = 0.7382 - 0.0075 \cdot P $$
     If $P \le 19.995$ dB, $\rho = 1$ (no pruning) [S1, unofficial].
   - Rank Gaussians present *before* growth by their accumulated sensitivity score [S1, unofficial].
   - Keep the top $\rho$ fraction.
   - Remove the rest. Removal counts are rounded down to the nearest multiple of 128 [S1, unofficial].
   - Guard: If removal would exceed 90% of population, abort pruning [S1, unofficial].
   - Recluster remaining Gaussians into Morton-ordered groups of 128 [S1, unofficial].

7. **Final Selection:**
   Occurs when densification ends (80% of training) [S1, unofficial].
   - Let $N_{\text{pre}}$ be the population size [S1, unofficial].
   - Calculate final keep fraction $f = \min(1, s \cdot \rho)$, where $s=1.7$ [S1, unofficial].
   - Calculate retained count $N_G = N_{\text{pre}} \cdot f^h$, where $h$ is the number of remaining events in a reference schedule spaced 8% of total iterations apart [S1, unofficial].
   - Rank all Gaussians by sensitivity score [S1, unofficial]. Keep the top $N_G$.
   - Optimize the final subset for the remainder of training [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_tango_gs(scene, total_iterations, seeds):
    import random
    random.seed(seeds[0])
    # [S1, unofficial] Track-adjusted pixel count from sparse model
    A = scene.track_adjusted_pixels
    t_lin = round(0.90 * round(0.07040234 * A))
    t_ref = 2462476
    t_cap = round(t_ref * (t_lin / t_ref) ** 0.5)

    gaussians = scene.sparse_model.points
    sensitivity_scores = [0.0] * len(gaussians)
    views = scene.training_views
    epoch_size = len(views)
    total_epochs = total_iterations // epoch_size

    for iter_idx in range(total_iterations):
        view = views[iter_idx % epoch_size]
        # [G] Standard differentiable rasterization
        rendered_img = [gaussian.project(view.camera) for gaussian in gaussians]
        # [G] Standard photometric loss
        loss = sum((rendered_img[i] - view.gt[i])**2 for i in range(len(view.gt)))
        # [G] Standard gradient computation
        for g in gaussians:
            g.grad_position = compute_gradient(g, view)

        # [S1, unofficial] Accumulate opacity-weighted effect
        for i, g in enumerate(gaussians):
            sensitivity_scores[i] += g.opacity * abs(g.grad_position)

        # [G] Standard Adam optimizer step
        for g in gaussians:
            g.position -= g.lr * g.grad_position
            g.covariance = update_covariance(g)
            g.opacity = max(1/128, g.opacity * 0.5)
            g.sh_lr /= 20

        if (iter_idx + 1) % epoch_size == 0:
            p = compute_mean_psnr(gaussians, scene.held_out_views)
            epochs_elapsed = (iter_idx + 1) // epoch_size
            spacing = 5 if total_epochs >= 150 else max(1, int(5 * total_epochs / 150))

            # Growth event
            if 0.02 * total_iterations <= iter_idx < 0.80 * total_iterations and epochs_elapsed % spacing == 0:
                rho = compute_rho(p)
                t_adapt = rho * t_cap
                current_count = len(gaussians)
                # [S1, unofficial] Budgeted densification: ramp linearly to t_adapt
                target_add = max(0, t_adapt - current_count)
                add_per_step = target_add / spacing
                for _ in range(int(add_per_step)):
                    g = split_clone_gaussian(gaussians, grad_threshold=0.001)
                    gaussians.append(g)
                    sensitivity_scores.append(0.0)

            # Soft prune event
            if iter_idx >= 0.09 * total_iterations and epochs_elapsed % spacing == 0:
                rho = compute_rho(p)
                if rho < 1.0:
                    # [S1, unofficial] Only Gaussians scored before growth are eligible
                    eligible_indices = list(range(len(gaussians)))
                    scores = [(sensitivity_scores[i], i) for i in eligible_indices]
                    scores.sort(key=lambda x: x[0], reverse=True)
                    n_keep = int(len(scores) * rho)
                    n_keep = (n_keep // 128) * 128
                    if n_keep < 0.1 * len(scores):
                        continue
                    keep_indices = set(idx for _, idx in scores[:n_keep])
                    gaussians = [g for i, g in enumerate(gaussians) if i in keep_indices]
                    sensitivity_scores = [sensitivity_scores[i] for i in range(len(gaussians))]
                    # [S1, unofficial] Recluster into Morton-ordered groups of 128
                    gaussians = reclustering(gaussians, group_size=128)

    # Final selection
    rho = compute_rho(p)
    s = 1.7
    f = min(1.0, s * rho)
    # [G] h counts remaining events in 8%-spaced reference schedule
    h = max(1, round((total_iterations - iter_idx) / (0.08 * total_iterations)))
    n_pre = len(gaussians)
    n_g = int(n_pre * (f ** h))
    scores = [(sensitivity_scores[i], i) for i in range(len(gaussians))]
    scores.sort(key=lambda x: x[0], reverse=True)
    keep_indices = set(idx for _, idx in scores[:n_g])
    gaussians = [g for i, g in enumerate(gaussians) if i in keep_indices]
    sensitivity_scores = [sensitivity_scores[i] for i in range(len(gaussians))]

    return gaussians

def compute_rho(psnr):
    return min(1.0, 0.7382 - 0.0075 * psnr)

def compute_gradient(g, view):
    # [G] Standard backpropagation through rasterizer
    return view.gt - g.project(view.camera)

def update_covariance(g):
    # [G] Standard covariance update from accumulated gradients
    return g.covariance + g.grad_position * g.grad_position.T

def split_clone_gaussian(gaussians, grad_threshold):
    # [G] Standard 3DGS densification: split large Gaussians, clone small ones
    for g in gaussians:
        if abs(g.grad_position) > grad_threshold:
            if g.scale > 1.0:
                return split_gaussian(g)
            else:
                return clone_gaussian(g)
    return gaussians[-1] # Fallback

def reclustering(gaussians, group_size):
    # [G] Standard Morton-order clustering for batch operations
    indices = sorted(range(len(gaussians)), key=lambda i: morton_code(gaussians[i].position))
    return [gaussians[i] for i in indices]

def morton_code(pos):
    # [G] Standard Morton/Z-order curve encoding for 3D coordinates
    return 0 # Placeholder for standard bit-interleaving logic
```

## Subtopics

### [Capture-Conditioned Learning Allowance](10214-capture-conditioned-learning-allowance.md)
Determines the target Gaussian population size based on capture characteristics (track-adjusted pixels) to replace fixed defaults. It ensures the model budget is invariant to redundant views, unlike sibling methods that scale with total pixel count or SfM density.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Proportional to the final Gaussian count $N_G$ [S1, unofficial]. TangoGS typically uses 48% fewer Gaussians than baselines like LeGS on standard scenes [S1, unofficial].
- **Performance:** Matches the mean PSNR of the best-performing baseline (LeGS) on 13 standard benchmark scenes [S1, unofficial]. Automatically scales to larger models on 8 large captures without retuning [S1, unofficial].
- **Strengths:** Single configuration for all scenes; no per-capture tuning; handles varying capture sizes robustly; reduces memory footprint [S1, unofficial].
- **Limitations:** Requires accurate sparse reconstruction (tracks) for allowance calculation; sensitivity scoring relies on LiteGS implementation details [S1, unofficial].
- **When to use:** When deploying 3DGS across diverse captures with unknown complexity and limited tuning resources [S1, unofficial].
- **When not to use:** When strict real-time inference constraints require a fixed, pre-determined model size independent of training quality feedback [S1, unofficial].

## Background
TangoGS was introduced in the paper "Gauss What You Need: Compact Gaussian Splatting Across Scene Scales" [S1, unofficial]. It builds on the Adaptive Density Control principles of 3D Gaussian Splatting [16882-3d-gaussian-splatting-optimization-heuristics.md] and integrates sensitivity-based pruning from LiteGS/Speedy-Splat [S1, unofficial]. The method addresses the limitation of fixed Gaussian counts by deriving a scale-invariant budget from capture metadata and refining it with training quality metrics [S1, unofficial].

## Sources
[S1] Gauss What You Need: Compact Gaussian Splatting Across Scene Scales, https://arxiv.org/abs/2609.31248, fetched 2026-10-29 (unofficial)
