# Paired Simulation Protocol
## Overview
The Paired Simulation Protocol is a standardized evaluation framework for comparing volume rendering and neural scene reconstruction methods under controlled, degraded conditions, specifically targeting underwater rendering scenarios [S1, unofficial]. It solves the problem of inconsistent benchmarking by freezing all input data, camera poses, and evaluation metrics before training begins, ensuring that performance differences arise solely from the algorithmic approach rather than data leakage or hyperparameter tuning on test sets [S1, unofficial]. It sets itself apart from sibling pipelines like the [Difix3D Pipeline](20628-difix3d-pipeline.md) by enforcing a strict blind evaluation where clean ground-truth images are inaccessible during training and checkpoint selection, and by mandating that all final metrics be computed on a single, frozen export format to eliminate environment-specific variance [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs:** Synthetic subsets from Plenodium Beach and Street simulations at easy, medium, and hard water levels [S1, unofficial]. Each subset contains 100 posed $512 \times 512$ images and a pose-matched clean counterpart [S1, unofficial]. A subset-specific sparse point cloud and frozen camera poses for testing are also provided [S1, unofficial].
*   **Outputs:** Rendered images from the evaluated method [S1, unofficial]. Quantitative metrics: PSNR, SSIM, and AlexNet-LPIPS [S1, unofficial].

### Data Structures and Layout
The dataset is structured into two disjoint sets of 50 images each, derived from the 100 available poses per subset:
1.  **Training Set:** 50 degraded views used for optimization [S1, unofficial].
2.  **Held-out Set:** 50 degraded views used for final evaluation [S1, unofficial].
*   **Clean Images:** The pose-matched clean counterparts are stored but are explicitly inaccessible to the training loop [S1, unofficial]. They are read only by the final evaluator [S1, unofficial].

### Numbered Steps
1.  **Dataset Freezing:** Explicit filenames are assigned to freeze the 50 degraded training views and 50 held-out views before any full run begins [S1, unofficial].
2.  **Environment Setup:** All methods receive the same degraded images, cameras, subset-specific sparse point cloud, and frozen test poses [S1, unofficial].
3.  **Training:** Methods are trained using only the degraded training views [S1, unofficial]. No clean target, test image, or test metric is used to select a checkpoint or tune hyperparameters [S1, unofficial].
4.  **Export:** All methods export lossless 8-bit RGB PNGs [S1, unofficial].
5.  **Evaluation:** The frozen metric environment rescoring is applied to the exported PNGs [S1, unofficial]. Metrics are computed for two comparisons: (i) the rendered underwater image against its degraded target from the held-out set, and (ii) the raw medium-disabled branch (or full output if no branch exists) against the clean target [S1, unofficial].

### Formulas and Parameters
*   **Image Resolution:** $512 \times 512$ pixels [S1, unofficial].
*   **Subset Size:** 100 posed images per subset [S1, unofficial].
*   **Training Iterations:** Nerfstudio 3DGS: 30,000 iterations [S1, unofficial]. WaterSplatting and Ours: 15,000 iterations [S1, unofficial]. Depth-assisted Plenodium: 15,001 iterations [S1, unofficial].
*   **Metrics:** PSNR, SSIM, AlexNet-LPIPS [S1, unofficial].

### Edge Cases and Pitfalls
*   **No Separation Branch:** Ordinary 3DGS lacks a medium-separation branch [S1, unofficial]. Its output must be clearly labeled as a "no-separation reference" in the second test (vs. clean target) to distinguish it from methods that explicitly model and remove the medium [S1, unofficial].
*   **Metric Environment:** Method-native float metrics are retained only as a render audit [S1, unofficial]. All table results must be rescored from the lossless 8-bit PNG exports to remove training-environment differences [S1, unofficial].
*   **Data Leakage:** The clean images must never influence checkpoint selection or hyperparameter tuning [S1, unofficial]. Violating this invalidates the protocol [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def run_paired_simulation_protocol():
    # 1. Load Frozen Dataset
    dataset = load_plenodium_subsets()
    train_views = dataset.frozen_training_views()  # 50 degraded images
    test_views = dataset.frozen_held_out_views()   # 50 degraded images
    clean_targets = dataset.clean_counterparts()   # Inaccessible during training
    
    # 2. Initialize Methods
    methods = [
        Nerfstudio3DGS(iterations=30000),
        WaterSplatting(iterations=15000),
        Ours(iterations=15000),
        DepthAssistedPlenodium(iterations=15001, depth_priors="DepthAnythingV2")
    ]
    
    results = {}
    
    for method in methods:
        # 3. Train
        method.train(inputs=train_views, 
                     cameras=dataset.cameras, 
                     point_cloud=dataset.sparse_point_cloud)
        
        # 4. Export
        exported_pngs = method.export_pngs(test_views)
        
        # 5. Evaluate
        metrics = {}
        
        # Comparison 1: Rendered vs Degraded Target
        for i, (rendered, degraded_target) in enumerate(zip(exported_pngs, test_views)):
            psnr_1 = compute_psnr(rendered, degraded_target)
            ssim_1 = compute_ssim(rendered, degraded_target)
            lpips_1 = compute_lpips(rendered, degraded_target)
            metrics[f"vs_degraded_{i}"] = (psnr_1, ssim_1, lpips_1)
            
        # Comparison 2: Output vs Clean Target
        for i, (rendered, clean_target) in enumerate(zip(exported_pngs, clean_targets)):
            psnr_2 = compute_psnr(rendered, clean_target)
            ssim_2 = compute_ssim(rendered, clean_target)
            lpips_2 = compute_lpips(rendered, clean_target)
            metrics[f"vs_clean_{i}"] = (psnr_2, ssim_2, lpips_2)
            
        results[method.name] = metrics
        
    return results

# Helper definitions for self-contained execution
def load_plenodium_subsets():
    """Loads Plenodium Beach and Street simulations at easy, medium, hard levels.
    Returns an object with frozen_training_views(), frozen_held_out_views(), 
    clean_counterparts(), cameras, and sparse_point_cloud attributes."""
    # [G] Standard dataset loading routine for synthetic underwater scenes.
    pass

class Nerfstudio3DGS:
    def __init__(self, iterations): self.iterations = iterations
    def train(self, inputs, cameras, point_cloud): pass
    def export_pngs(self, views): pass

class WaterSplatting:
    def __init__(self, iterations): self.iterations = iterations
    def train(self, inputs, cameras, point_cloud): pass
    def export_pngs(self, views): pass

class Ours:
    def __init__(self, iterations): self.iterations = iterations
    def train(self, inputs, cameras, point_cloud): pass
    def export_pngs(self, views): pass

class DepthAssistedPlenodium:
    def __init__(self, iterations, depth_priors): 
        self.iterations = iterations
        self.depth_priors = depth_priors
    def train(self, inputs, cameras, point_cloud): pass
    def export_pngs(self, views): pass

def compute_psnr(rendered, target):
    """Standard PSNR calculation on 8-bit RGB PNG arrays."""
    mse = ((rendered.astype(float) - target.astype(float)) ** 2).mean()
    return 10 * math.log10(255**2 / mse) if mse > 0 else float('inf')

def compute_ssim(rendered, target):
    """Standard SSIM calculation on 8-bit RGB PNG arrays."""
    # [G] Standard SSIM implementation using sliding window covariance over luminance, contrast, and structure.
    pass

def compute_lpips(rendered, target):
    """Standard AlexNet-LPIPS calculation on 8-bit RGB PNG arrays."""
    # [G] Standard AlexNet-LPIPS implementation using pretrained network features and learned weights.
    pass
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Eliminates variability from data splits, hyperparameter tuning, and metric computation environments [S1, unofficial].
*   **Limitations:** Restricted to synthetic datasets (Plenodium) [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
The Paired Simulation Protocol was introduced in the context of evaluating "Optical-Mass Water Gaussians for Per-Scene Underwater Rendering" [S1, unofficial]. It addresses the challenges of underwater imaging where media scattering and absorption degrade input images [S1, unofficial]. The protocol uses the official Plenodium Beach and Street simulations [S1, unofficial] and compares against baselines including Nerfstudio 3DGS [S1, unofficial], the official WaterSplatting and Ours implementations [S1, unofficial], and the official depth-assisted Plenodium implementation [S1, unofficial].

## Sources
[S1] Optical-Mass Water Gaussians for Per-Scene Underwater Rendering, https://doi.org/10.21203/rs.3.rs-10938586/v1, fetched 2026-10-26 (unofficial)
