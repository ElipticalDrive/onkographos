# Active View Selection and Residual Learning for 3DGS

Also called: SA-ResGS (Self-augmented Residual 3D Gaussian Splatting), Self-augmented Residual 3D Gaussian Splatting

## Overview
SA-ResGS is a training framework that combines active view selection with residual learning to improve 3D reconstruction quality from sparse input views [S1]. It addresses the limitation of training improvements alone under large uncertainty by using a self-augmented pre-filtering strategy (SA-HashGS) to stabilize view selection, which then enables residual supervision to further improve reconstruction in sparse or ambiguous regions [S1]. It distinguishes itself from sibling methods like [Uncertainty-Guided Residual Learning for 3DGS](20901-uncertainty-guided-residual-learning-for-3dgs.md) by explicitly integrating a hash-based candidate restriction for Fisher uncertainty to ensure a reliable view sequence [S1].

## How it works
**Inputs:** A set of candidate training views (typically from a COLMAP SfM initialization), an initial subset of views, and a target number of training views [S1].
**Outputs:** A set of 3D Gaussian primitives optimized for the selected views [S1].

**Data Structures:**
*   **Gaussian Primitives:** Standard 3DGS representation (position, covariance, opacity, SH coefficients) [G].
*   **Fisher Uncertainty Map:** A per-pixel or per-region uncertainty metric derived from the current Gaussian model state [S1].
*   **Candidate View Set:** A restricted subset of views selected via SA-HashGS pre-filtering [S1].

**Parameters:**
*   **Initial Views:** 4 uniformly distributed views [S1].
*   **View Addition Schedule:** Add 1 view every 100 epochs until reaching 20 training views [S1].
*   **Total Iterations:** 20,000 iterations per experiment [S1].
*   **Random Seed:** Fixed for reproducibility across all models [S1].

**Steps:**
1.  **Initialization:** Initialize all Gaussian models with the same random seed and the same COLMAP SfM initialization [S1]. Start with the initial configuration of 4 uniformly distributed views [S1].
2.  **Active View Selection (SA-HashGS):** Compute Fisher uncertainty for the current model state [S1]. Restrict the candidate view set using SA-HashGS pre-filtering to stabilize selection [S1]. Select the next best view from this restricted candidate set [S1].
3.  **View Addition:** After every 100 epochs, add the selected view to the training set [S1]. Repeat until the total number of training views reaches 20 [S1].
4.  **Residual Learning (ResGS):** During training, apply residual supervision to the Gaussian parameters [S1]. The synergy between SA-HashGS and ResGS is critical: SA-HashGS provides a reliable view sequence, while ResGS leverages this sequence to improve reconstruction quality in sparse or ambiguous regions [S1].
5.  **Optimization:** Optimize the Gaussian primitives using standard 3DGS loss functions combined with the residual loss term [S1]. Train for 20,000 iterations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_sa_resgs(candidates, initial_views, target_views=20, epochs_per_view=100, total_iterations=20000, iterations_per_epoch=100):
    # Initialize with fixed seed and COLMAP SfM initialization [S1]
    gaussians = initialize_gaussians(seed=42, colmap_init=True) # [G]
    current_views = list(initial_views) # 4 uniformly distributed views [S1]
    
    for epoch in range(total_iterations // iterations_per_epoch):
        for step in range(iterations_per_epoch):
            rendered_images = render(gaussians, current_views) # [G]
            standard_loss = compute_standard_loss(rendered_images, ground_truth) # [G]
            residual_loss = compute_residual_loss(rendered_images, ground_truth, gaussians) # [G]
            total_loss = standard_loss + residual_loss
            optimize(gaussians, total_loss) # [G]
        
        if (epoch + 1) % epochs_per_view == 0 and len(current_views) < target_views:
            uncertainty_map = compute_fisher_uncertainty(gaussians) # [G]
            restricted_candidates = sa_hashgs_filter(candidates, uncertainty_map) # [G]
            next_view = select_best_view(restricted_candidates, uncertainty_map) # [G]
            current_views.append(next_view)
            
    return gaussians

def initialize_gaussians(seed, colmap_init): # [G]
    pass
def render(gaussians, views): # [G]
    pass
def compute_standard_loss(rendered, gt): # [G]
    pass
def compute_residual_loss(rendered, gt, gaussians): # [G]
    pass
def optimize(gaussians, loss): # [G]
    pass
def compute_fisher_uncertainty(gaussians): # [G]
    pass
def sa_hashgs_filter(candidates, uncertainty_map): # [G]
    pass
def select_best_view(candidates, uncertainty_map): # [G]
    pass
```

**Edge Cases and Pitfalls:**
*   **Boundaries:** The restricted candidate set must not be empty; if SA-HashGS filters out all views, fallback to a broader set or random selection is needed [G].
*   **Precision:** Numerical stability in uncertainty computation is required to avoid poor view selection [G].

## Subtopics

### [Active View Selection for 3D Gaussian Splatting](21848-active-view-selection-for-3d-gaussian-splatting.md)
Active View Selection (AVS) for 3D Gaussian Splatting (3DGS) identifies a subset of training views that maximizes final reconstruction quality while limiting the total number of views used. PRIMU-AVS distinguishes itself from the full PRIMU method by omitting the gradient boosting regressor, thereby avoiding the need for an additional hold-out view for training. It relies on a single direction-dependent coverage feature map with max aggregation and dropped opacity to guide view selection.

## Operating characteristics
*   **Time Complexity:** The method adds overhead for Fisher uncertainty computation and SA-HashGS filtering at each view selection step (every 100 epochs) [G]. The residual learning adds a small constant factor to the loss computation per iteration [G].
*   **Memory Complexity:** Requires storing the Fisher uncertainty map and the candidate view set [G]. The residual learning does not significantly increase memory usage beyond standard 3DGS [G].
*   **Measured Performance:** SA-ResGS outperforms baselines like FisherRF, ACP, and random view selection [S1]. On the Tanks & Temples dataset, SA-ResGS achieves a PSNR of 21.410 and SSIM of 0.613, compared to 21.045 PSNR and 0.604 SSIM for +ResGS alone [S1]. On the Mip-NeRF 360 dataset, it achieves 20.401 PSNR and 0.732 SSIM, compared to 19.602 PSNR and 0.709 SSIM for +ResGS alone [S1].
*   **Strengths:** Improves reconstruction quality in sparse or ambiguous regions by combining stable view selection with residual supervision [S1].
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
SA-ResGS was introduced in the paper "SA-ResGS: Self-augmented Residual 3D Gaussian Splatting for Next Best View Selection" [S1]. It builds upon the 3D Gaussian Splatting framework and addresses the challenges of active view selection by integrating residual learning [S1]. The method was developed to improve reconstruction quality from sparse views [S1].

## Sources
[S1] SA-ResGS: Self-augmented Residual 3D Gaussian Splatting for Next Best View Selection, https://doi.org/10.1007/978-3-032-37013-6_17, fetched 2026-10-29
