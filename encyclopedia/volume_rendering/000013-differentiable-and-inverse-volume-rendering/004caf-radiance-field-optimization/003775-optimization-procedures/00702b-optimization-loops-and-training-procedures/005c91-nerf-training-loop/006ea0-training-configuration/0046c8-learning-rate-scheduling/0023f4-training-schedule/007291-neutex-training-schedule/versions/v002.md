# NeuTex Training Schedule
Also called: NeuTex Training Procedure
## Overview
The NeuTex Training Schedule is a multi-stage optimization procedure for training the NeuTex neural texture mapping model [S1]. It sets itself apart from standard training loops by initially optimizing geometry and mapping networks with a Chamfer loss alongside a rendering loss, then switching to a full loss function, and finally fine-tuning only the texture network while freezing the others to refine texture details [S1]. It differs from sibling methods like [Hierarchical Spherical Harmonics Optimization](5444-hierarchical-spherical-harmonics-optimization.md) and [Coarse-to-Fine Model Initialization](6793-coarse-to-fine-model-initialization.md) by explicitly decoupling the geometric initialization phase from the final texture synthesis phase [S1].
## How it works
**Inputs:** Input images with known camera poses, a sparse ground-truth point cloud (required for Stage 1), and the networks $F_\sigma$, $F_{\text{uv}}$, $F_{\text{uv}}^{-1}$, and $F_{\text{tex}}$ [S1].
**Outputs:** Optimized weights for $F_\sigma$, $F_{\text{uv}}$, $F_{\text{uv}}^{-1}$, and $F_{\text{tex}}$ [S1].
**Data Structures:** The networks are implemented as differentiable functions (e.g., MLPs) [G]. The loss functions include Chamfer loss, rendering loss, and the full loss defined in Equation 14 of the source [S1].
**Steps:**
1. **Stage 1: Geometric Initialization (50,000 iterations)** Train all networks ($F_\sigma$, $F_{\text{uv}}$, $F_{\text{uv}}^{-1}$, $F_{\text{tex}}$) jointly using a combination of Chamfer loss and rendering loss [S1].
2. **Stage 2: Full Optimization (~500,000 iterations)** Remove the Chamfer loss and train all networks jointly using the full loss function (Equation 14) until convergence [S1].
3. **Stage 3: Texture Fine-tuning** Freeze the weights of $F_\sigma$, $F_{\text{uv}}$, and $F_{\text{uv}}^{-1}$, and continue training only $F_{\text{tex}}$ until convergence to improve texture details [S1].
**Formulas:** Stage 1 loss: $L_{\text{stage1}} = L_{\text{Chamfer}} + L_{\text{render}}$ [S1]. Stage 2 loss: $L_{\text{stage2}} = L_{\text{full}}$ (Equation 14) [S1].
**Parameters:** Iterations for Stage 1: 50,000 [S1]. Iterations for Stage 2: approximately 500,000 [S1]. Hardware: single RTX 2080Ti GPU [S1]. Total training time: 2-3 days [S1].
**Edge Cases and Pitfalls:** The exact formulation of Equation 14 is not provided in the notes [S1]. Learning rates, batch sizes, and optimizer settings are not specified in the sources [S1]. The schedule requires a sparse ground-truth point cloud for Stage 1 [S1].
## Subtopics

### [NeuTex Initialization Training Procedure](22567-neutex-initialization-training-procedure.md)
The NeuTex Initialization Training Procedure is a pre-training stage designed to initialize the inverse texture mapping network $F_{uv}^{-1}$ and the texture mapping network $F_{uv}$ before the main optimization loop. It solves the problem of poor initialization in neural texture mapping by aligning the network's 3D geometry output with a sparse ground-truth point cloud and enforcing consistency between the forward and inverse mapping networks. It sets itself apart from standard NeRF initialization by explicitly optimizing for the bi-directional consistency of the UV-to-3D and 3D-to-UV mappings using Chamfer distance and cycle consistency losses, rather than relying solely on volume rendering losses from the start.

## Operating characteristics
**Time Complexity:** The method requires approximately 550,000 iterations of training plus fine-tuning [S1]. On a single RTX 2080Ti GPU, this takes 2-3 days [S1].
**Memory Complexity:** Not given in the sources.
**Strengths:** The staged approach first establishes geometric coherence before optimizing texture and mapping consistency, and the final fine-tuning stage improves texture details [S1].
**Limitations:** The training time is significant (2-3 days per scene) [S1]. The method requires sparse ground-truth geometry for the initial stage [S1].
**When to use:** When high-fidelity texture and geometry are required for neural texture mapping and sparse ground-truth data is available for initialization [S1].
**When not to use:** When training time is constrained or when sparse ground-truth geometry is not available [S1].
## Background
The NeuTex Training Schedule was introduced in the paper "NeuTex: Neural Texture Mapping for Volumetric Neural Rendering" [S1]. The method addresses the challenges of training neural texture mapping networks, which involve complex interactions between geometry, UV mapping, and texture synthesis [S1].
## Sources
[S1] NeuTex: Neural Texture Mapping for Volumetric Neural Rendering, https://doi.org/10.1109/cvpr46437.2021.00704, fetched 2026-10-26
