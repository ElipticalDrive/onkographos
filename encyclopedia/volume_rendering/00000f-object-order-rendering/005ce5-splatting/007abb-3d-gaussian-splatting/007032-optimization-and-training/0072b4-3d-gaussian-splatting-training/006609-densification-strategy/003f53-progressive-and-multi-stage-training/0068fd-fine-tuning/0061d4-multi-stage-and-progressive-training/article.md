# Multi-stage and Progressive Training
## Overview
Multi-stage and progressive training strategies partition the optimization of 3D Gaussian Splatting into sequential phases to stabilize learning, enable incremental scene expansion, or amortize optimization for feed-forward predictors. Unlike single-phase training, these methods separate the problem into distinct stages, such as coarse initialization followed by refinement, or dynamic densification for streaming data.
## Shared principles
The core mechanism divides the training process into distinct stages or phases, where specific subsets of parameters are optimized, fixed, or introduced later. Common patterns include coarse-to-fine resolution scaling, static-to-dynamic initialization, incremental expansion for streaming data, and distillation-based stabilization for feed-forward predictors.
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_stage_training(gaussians, data, config):
    # Stage 1: Initialization / Coarse Optimization
    gaussians = initialize_gaussians(config.stage1_params)
    for iteration in range(config.stage1_iterations):
        rendered = render_gaussians(gaussians, data.cameras)
        loss = compute_stage1_loss(rendered, data.targets, config)
        update_parameters(gaussians, loss, config.optimizer)

    # Stage 2: Refinement / Specialization
    if config.variant == "static_to_dynamic":
        freeze_parameters(gaussians, keys=["position", "scale", "rotation", "opacity"])
    elif config.variant == "codec_aware":
        enable_codec(gaussians)
        gaussians = load_checkpoint(config.stage1_checkpoint)
    elif config.variant == "progressive_stream":
        gaussians = append_new_gaussians(gaussians, data.new_points)
        update_image_weights(gaussians, data.overlap_matrix)

    for iteration in range(config.stage2_iterations):
        rendered = render_gaussians(gaussians, data.cameras)
        loss = compute_stage2_loss(rendered, data.targets, config)
        update_parameters(gaussians, loss, config.optimizer)

    return gaussians

def initialize_gaussians(params):
    # Initialize Gaussian parameters from SfM points or random initialization [G]
    return {"position": params.position, "scale": params.scale, "rotation": params.rotation, "opacity": params.opacity, "color": params.color}

def render_gaussians(gaussians, cameras):
    # Differentiable rasterization of Gaussians [G]
    return {"image": [0.0] * len(cameras)}

def compute_stage1_loss(rendered, targets, config):
    # Standard reconstruction loss (L1/SSIM) or projection loss [G]
    return sum(abs(rendered["image"][i] - targets[i]) for i in range(len(rendered["image"]))) / len(rendered["image"])

def compute_stage2_loss(rendered, targets, config):
    # Variant-specific loss implementation (e.g., material decomposition, codec rate, load-balancing, or distillation) [G]
    return sum(abs(rendered["image"][i] - targets[i]) for i in range(len(rendered["image"]))) / len(rendered["image"])

def update_parameters(gaussians, loss, optimizer):
    # Compute gradients and apply optimizer step [G]
    pass # Not given in the sources.

def freeze_parameters(gaussians, keys):
    # Disable gradients for specified parameter keys [G]
    for key in keys:
        gaussians[key].requires_grad = False

def enable_codec(gaussians):
    # Activate quantized bottleneck and post-codec refiner
    gaussians["codec_enabled"] = True

def load_checkpoint(path):
    # Restore parameters from saved state [G]
    return {"position": [], "scale": [], "rotation": [], "opacity": [], "color": []}

def append_new_gaussians(gaussians, new_points):
    # Initialize and append new Gaussians from SfM points [G]
    new_gs = {"position": new_points, "scale": [1.0] * len(new_points), "rotation": [1.0, 0.0, 0.0, 0.0] * len(new_points), "opacity": [1.0] * len(new_points), "color": [0.0, 0.0, 0.0] * len(new_points)}
    return {k: gaussians[k] + new_gs[k] for k in gaussians}

def update_image_weights(gaussians, overlap_matrix):
    # Hierarchical weighting formula from On-the-Fly GS [G]
    pass # Not given in the sources.
```
## Subtopics

### [Two-stage Optimization](14857-two-stage-optimization.md)
Divides learning into distinct phases to improve stability, convergence speed, or attribute recovery. It addresses instability in jointly optimizing complex representations by first establishing a robust geometric/appearance prior, then refining specific parameters or enabling compression bottlenecks. Chosen when decoupling objectives prevents interference between geometry, material, or codec modules.

### [On-the-Fly GS Progressive Training](17502-on-the-fly-gs-progressive-training.md)
Incrementally optimizes a 3DGS field as new images are acquired in real-time, addressing overfitting and computational bottlenecks in sequential reconstruction. Distinguishes itself by integrating On-the-Fly SfM pose updates with hierarchical image weighting and load-balancing loss to ensure rapid convergence on new regions without degrading learned geometry. Chosen for streaming or large-scale captures where offline training is prohibitive.

### [Warm-up stage](18447-warm-up-stage.md)
Initializes 3D Gaussian parameters before optimizing complex representations like 4D Gaussians or applying distractor suppression. Solves convergence difficulties from sparse/absent SfM points or overly complex deformation networks by stabilizing the geometric prior. Chosen when direct optimization leads to numeric errors or failure to converge.

### [POD Pretraining](19686-pod-pretraining.md)
A distillation-based amortized optimization procedure that stabilizes multi-stage feed-forward Gaussian predictors by supervising them with locally refined Gaussian targets instead of unstable image-space gradients. Solves training collapse from the non-unique inverse mapping from residual images to Gaussian parameters, which amplifies across stages. Chosen when direct image-space supervision causes degenerate solutions or training collapse.

### Progressive Stage-wise Prediction
A prediction mode where Gaussian primitives are accumulated progressively across multiple stages rather than predicted in a single shot, allowing controllable trade-offs between reconstruction quality and representation compactness [S1, unofficial]. Patch size ($ps$) controls spatial granularity: $ps=7$ for one-shot baseline, $ps=14$ for stage-wise [S1, unofficial]. On DIV2K, stage-wise ($ps=14$) reaches 26.54 dB PSNR with 12,690 Gaussians at Stage 4, compared to one-shot ($ps=7$) at 26.58 dB PSNR with 14,528 Gaussians [S1, unofficial]. Stage-wise PSNR increases from 21.91 dB (Stage 1) to 26.54 dB (Stage 4), with Gaussians increasing from 3,658 to 12,690 [S1, unofficial]. Compared to one-shot, it does not clearly improve final quality but enables explicit control over activated Gaussians for quality-compactness adjustment [S1, unofficial].

## Background
Multi-stage and progressive training strategies partition the optimization of 3D Gaussian Splatting into sequential phases to stabilize learning, enable incremental scene expansion, or amortize optimization for feed-forward predictors. Two-stage approaches decouple geometry, material, and codec optimization to prevent parameter interference [Two-stage Optimization](14857-two-stage-optimization.md). Progressive training handles sequential data acquisition by updating the field and poses locally without full retraining [On-the-Fly GS Progressive Training](17502-on-the-fly-gs-progressive-training.md). Warm-up stages stabilize initialization for dynamic or refined models when SfM points are sparse [Warm-up stage](18447-warm-up-stage.md). POD pretraining stabilizes feed-forward predictors by distilling locally refined Gaussian increments, avoiding non-unique inverse mapping issues inherent in direct image-space supervision [POD Pretraining](19686-pod-pretraining.md). Progressive stage-wise prediction accumulates Gaussian primitives across stages to control the trade-off between reconstruction quality and representation compactness [S1, unofficial].
## Sources
[S1] AIR: Amortized Image Reconstruction Framework for Self-Supervised Feed-Forward 2D Gaussian Splatting, https://doi.org/10.48550/arXiv.2605.20820, fetched 2026-10-29 (unofficial)
