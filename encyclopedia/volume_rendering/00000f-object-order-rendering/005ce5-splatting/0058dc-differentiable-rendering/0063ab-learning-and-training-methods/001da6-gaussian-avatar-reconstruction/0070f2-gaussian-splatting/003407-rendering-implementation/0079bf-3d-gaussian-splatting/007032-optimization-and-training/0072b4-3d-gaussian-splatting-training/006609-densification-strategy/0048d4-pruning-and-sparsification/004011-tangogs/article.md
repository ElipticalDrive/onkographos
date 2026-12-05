# TangoGS


## Overview
TangoGS is a density control method for 3D Gaussian Splatting that automatically scales the number of Gaussian primitives to match the complexity of the input capture without per-scene tuning [S1, unofficial]. It solves the problem of fixed hyperparameters in standard Gaussian Splatting by combining a capture-derived "learning allowance" (model sizing) with training-based quality feedback (adaptation) [S1, unofficial]. Unlike sibling methods that rely on fixed thresholds or per-capture calibration, TangoGS uses a shared configuration across diverse scene scales, achieving comparable reconstruction quality with significantly fewer Gaussians [S1, unofficial].

## How it works
TangoGS operates on the set of 3D Gaussians $\mathcal{G}$ inherited from the densification strategy [S1, unofficial]. The method consists of three phases: allowance calculation, adaptive densification/pruning during training, and final selection [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   $N_{\text{img}}$: Total number of images in the capture, including held-out validation images [S1, unofficial].
    *   $P$: Mean per-image PSNR over the training views from the preceding calibration epoch [S1, unofficial].
    *   $\mathcal{G}_{\text{pre}}$: Set of Gaussians present before a growth/pruning event [S1, unofficial].
    *   $N_{\text{pre}}$: Population size of $\mathcal{G}_{\text{pre}}$ [S1, unofficial].
*   **Outputs:**
    *   Updated set of Gaussians $\mathcal{G}$ with adjusted count and parameters [S1, unofficial].

### Data Structures
*   **Gaussian Parameters:** Unclustered, filtered, and reclustered into Morton-ordered groups of 128 elements to align with batch removal operations [S1, unofficial].
*   **Adam Optimizer Buffers:** Stored alongside parameters, also reclustered into groups of 128 [S1, unofficial].
*   **Sensitivity Scores:** Accumulated per-Gaussian scores during the epoch, mapped back to original indices via a culling map [S1, unofficial].

### Constants and Parameters
*   $g \approx 0.063362106$: Effective Gaussian count scaling factor [S1, unofficial].
*   $T_{\text{ref}} = 2,462,476$: Reference count, rounded geometric mean of linear allowances over 13 standard scenes [S1, unofficial].
*   $s = 1.7$: Scaling factor for final selection [S1, unofficial].
*   $c = 0.0075$: Sensitivity coefficient [S1, unofficial].
*   $P^* = 20 \text{ dB}$: Threshold PSNR for no-removal [S1, unofficial].
*   $h$: Number of remaining events in a reference pruning schedule spaced 8% of total training iterations apart [S1, unofficial].
*   Epoch spacing unit: 150 epochs (scales proportionally for shorter runs, minimum 1 epoch) [S1, unofficial].
*   Densification range: Starts at 2% of total training iterations, ends at 80% [S1, unofficial].
*   Soft pruning start: ~9% of total training iterations [S1, unofficial].
*   Opacity decay: Factor 0.5 per step, floor 1/128 [S1, unofficial].
*   Split/clone threshold: 0.001 [S1, unofficial].
*   SH-rest learning-rate divisor: 20 [S1, unofficial].
*   Training seeds: 4114 and 4115 [S1, unofficial].
*   Standard iteration count: 30,000 [S1, unofficial].
*   Large capture iteration count: 60,000 [S1, unofficial].
*   Validation hold-out: Every eighth name-sorted frame [S1, unofficial].

### Formulas
1.  **Linear Allowance ($T_{\text{lin}}$):**
    $$T_{\text{lin}} = \text{round} \left[ 0.90 \cdot \text{round}(0.07040234 \cdot N_{\text{img}}) \right]$$
    This nested rounding implements the effective scaling factor $g$ [S1, unofficial].

2.  **Cap Allowance ($T_{\text{cap}}$):**
    $$T_{\text{cap}} = \text{round} \left[ T_{\text{ref}} \cdot \left( \frac{T_{\text{lin}}}{T_{\text{ref}}} \right)^{0.5} \right]$$
    This square-root mapping reduces spread between scenes while preserving the geometric mean [S1, unofficial].

3.  **Keep Fraction ($\rho$) for Soft Pruning:**
    $$\rho = 0.7382 - 0.0075 \cdot P$$
    Derived from $\rho = \frac{1}{s} - c(P - P^*)$ with rounded intercept [S1, unofficial]. If $P \le 19.995$ dB, $\rho$ is effectively 1 (no removal) [S1, unofficial].

4.  **Adaptive Target ($T_{\text{adapt}}$):**
    $$T_{\text{adapt}} = \rho \cdot T_{\text{cap}}$$
    Used as the upper bound for densification at growth events [S1, unofficial].

5.  **Final Selection Keep Fraction ($f$):**
    $$f = \min(1, s \cdot \rho)$$
    Used to calculate the final retained count [S1, unofficial].

6.  **Final Gaussian Count ($N_G$):**
    $$N_G = N_{\text{pre}} \cdot f^h$$
    Applied once at the end of training [S1, unofficial].

### Steps
1.  **Pre-training Calculation:**
    *   Compute $T_{\text{lin}}$ using $N_{\text{img}}$ [S1, unofficial].
    *   Compute $T_{\text{cap}}$ using $T_{\text{lin}}$ and $T_{\text{ref}}$ [S1, unofficial].

2.  **Training Loop (Iterations $t$):**
    *   **Growth Events:** Occur every 5 epochs for runs $\ge 150$ epochs, scaled proportionally for shorter runs down to a minimum of 1 epoch [S1, unofficial].
        *   If $t$ is within densification range (2% to 80%):
            *   Perform budgeted densification: Add Gaussians to ramp linearly from current count to $T_{\text{adapt}}$ over the growth window [S1, unofficial].
            *   $T_{\text{adapt}}$ is recalculated using $P$ from the preceding epoch [S1, unofficial].
    *   **Soft Pruning Events:** Occur after some growth events, starting at ~9% of training [S1, unofficial].
        *   Rank Gaussians present before growth using a sensitivity score [S1, unofficial].
        *   Sensitivity score is accumulated over the epoch using LiteGS's kernel (unit upstream image multiplier during photometric-loss backward pass) [S1, unofficial].
        *   Keep top fraction $\rho$ of Gaussians [S1, unofficial].
        *   Newly created Gaussians are exempt until they have trained [S1, unofficial].
        *   Remove count rounded down to nearest multiple of 128 [S1, unofficial].
        *   Guard: Abort if removal > 90% of population [S1, unofficial].
    *   **Final Selection:** At 80% of training (end of densification) [S1, unofficial].
        *   Calculate $f = \min(1, s \cdot \rho)$ using current $P$ [S1, unofficial].
        *   Calculate $N_G = N_{\text{pre}} \cdot f^h$ [S1, unofficial].
        *   Rank all Gaussians by sensitivity score [S1, unofficial].
        *   Keep top $N_G$ Gaussians [S1, unofficial].
        *   Optimize this population for the remainder of training [S1, unofficial].

3.  **Optimization Settings:**
    *   Use SH-rest learning-rate divisor of 20 [S1, unofficial].
    *   Use split/clone threshold of 0.001 [S1, unofficial].
    *   Apply opacity decay (factor 0.5, floor 1/128) instead of reset [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tangogs_training(gaussians, training_images, total_iterations):
    # Pre-training allowance calculation
    N_img = len(training_images)
    T_lin = round(0.90 * round(0.07040234 * N_img))
    T_ref = 2462476
    T_cap = round(T_ref * (T_lin / T_ref)**0.5)

    # Schedule parameters
    densify_start = 0.02 * total_iterations
    densify_end = 0.80 * total_iterations
    prune_start = 0.09 * total_iterations
    base_epoch_spacing = 150

    # Helper: compute epoch from iteration and image count
    def get_epoch(iter_idx, num_images):
        return iter_idx // (total_iterations // num_images)

    # Helper: check growth event with proportional scaling
    def is_growth_event(epoch, num_images):
        total_epochs = total_iterations // num_images
        spacing = max(1, round(5 * (base_epoch_spacing / max(base_epoch_spacing, total_epochs))))
        return epoch > 0 and epoch % spacing == 0

    # Helper: standard optimization step with TangoGS settings
    def optimize_step(g, img):
        # Adam update, SH LR divisor 20, split/clone threshold 0.001, opacity decay 0.5 floor 1/128
        pass

    # Helper: compute mean per-image PSNR over training views
    def compute_mean_psnr(g, imgs):
        # Standard PSNR calculation over held-out validation frames
        pass

    # Helper: compute sensitivity scores using LiteGS kernel
    def compute_sensitivity_scores(g):
        # Accumulate opacity-weighted photometric loss gradients with unit upstream multiplier
        pass

    # Helper: linear densification to target
    def densify_to_target(g, target):
        # Add Gaussians linearly from current count to target over growth window
        pass

    # Helper: compact buffers into Morton-ordered groups of 128
    def compact_buffers(g, group_size=128):
        # Uncluster, filter, recluster parameters and Adam buffers
        pass

    # Training loop
    for iter_idx in range(total_iterations):
        optimize_step(gaussians, training_images[iter_idx % len(training_images)])

        current_epoch = get_epoch(iter_idx, len(training_images))

        if densify_start <= iter_idx <= densify_end:
            if is_growth_event(current_epoch, len(training_images)):
                P = compute_mean_psnr(gaussians, training_images)
                rho = 0.7382 - 0.0075 * P
                T_adapt = rho * T_cap
                densify_to_target(gaussians, T_adapt)

                if iter_idx >= prune_start:
                    scores = compute_sensitivity_scores(gaussians)
                    # Only pre-growth Gaussians eligible; newly created exempt
                    eligible_mask = get_pre_growth_mask(gaussians)
                    scores[~eligible_mask] = -float('inf')

                    keep_count = int(len(gaussians) * rho)
                    if keep_count < 0.1 * len(gaussians):
                        break # Guard: abort catastrophic collapse

                    sorted_indices = argsort(scores, descending=True)
                    gaussians = gaussians[sorted_indices[:keep_count]]
                    compact_buffers(gaussians, group_size=128)

        if iter_idx == densify_end:
            P = compute_mean_psnr(gaussians, training_images)
            rho = 0.7382 - 0.0075 * P
            f = min(1, 1.7 * rho)
            N_pre = len(gaussians)
            h = max(1, round((total_iterations - iter_idx) / (0.08 * total_iterations)))
            N_G = N_pre * (f ** h)

            scores = compute_sensitivity_scores(gaussians)
            sorted_indices = argsort(scores, descending=True)
            gaussians = gaussians[sorted_indices[:N_G]]
            compact_buffers(gaussians, group_size=128)

            for rem_iter in range(iter_idx, total_iterations):
                optimize_step(gaussians, training_images[rem_iter % len(training_images)])

    return gaussians
```

### Edge Cases and Pitfalls
*   **Catastrophic Collapse:** If a pruning event would remove more than 90% of the Gaussian population, the operation is aborted [S1, unofficial].
*   **Short Runs:** Epoch spacing must be reduced proportionally for runs shorter than 150 epochs, with a minimum of 1 epoch spacing [S1, unofficial].
*   **New Gaussians:** Newly created Gaussians are exempt from pruning until they have trained [S1, unofficial].
*   **Batch Alignment:** Removal counts are rounded down to the nearest multiple of 128 to maintain group alignment [S1, unofficial].

## Subtopics

### [Capture-Conditioned Learning Allowance](10214-capture-conditioned-learning-allowance.md)
Determines the target Gaussian population size based on capture characteristics (track-adjusted pixels), replacing fixed defaults. It ensures model budget invariance to redundant views, unlike sibling methods that scale with view count or SfM density.

## Operating characteristics
*   **Memory Complexity:** Significantly reduced compared to standard 3DGS [S1, unofficial]. On 13 standard benchmark scenes, TangoGS uses 48% fewer Gaussians than the best-performing baseline (LeGS) while matching mean PSNR [S1, unofficial].
*   **Performance:** Matches or exceeds baseline quality on 13 standard scenes and 8 large captures with a single shared configuration [S1, unofficial].
*   **Strengths:** Automatic scaling across scene sizes; no per-capture tuning required; reduced memory footprint [S1, unofficial].
*   **Limitations:** Requires sensitivity score accumulation (LiteGS kernel); sensitive to PSNR calibration; guard against >90% removal is a hard limit [S1, unofficial].
*   **When to Use:** When training on diverse scene scales without manual hyperparameter adjustment; when memory is constrained [S1, unofficial].
*   **When Not to Use:** When per-capture optimization is acceptable and maximum possible quality is prioritized over model size; when strict real-time training constraints prohibit sensitivity score accumulation [S1, unofficial].

## Background
TangoGS was introduced in the paper "Gauss What You Need: Compact Gaussian Splatting Across Scene Scales" [S1, unofficial]. It builds on LiteGS [S1, unofficial] and Speedy-Splat [S1, unofficial] for sensitivity scoring. The method addresses the lack of generalizability in 3D Gaussian Splatting density control, which typically requires per-scene tuning [S1, unofficial]. It was evaluated on 13 standard benchmark scenes and 8 large captures, demonstrating robust scaling [S1, unofficial].

## Sources
[S1] Gauss What You Need: Compact Gaussian Splatting Across Scene Scales, https://arxiv.org/abs/2609.31248, fetched 2026-10-29 (unofficial)
