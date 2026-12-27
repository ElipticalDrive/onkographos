# NeRF-GT Baseline Training Setup

Also called: NeRF-GT

## Overview
The NeRF-GT baseline establishes a standard reference for training Neural Radiance Fields (NeRF) using Low Dynamic Range (LDR) inputs [S1]. It differs from HDR-NeRF by training on consistently exposed LDR views and tone-mapping predicted HDR-equivalent pixel values into LDR for loss computation, avoiding the encoding difficulties associated with high dynamic range scenes [S1]. It builds on the core differentiable volume rendering pipeline defined in [NeRF Training Loop](1522-training-loop-setup.md) [G].

## How it works
**Inputs:** A set of LDR images with known camera poses and intrinsics [S1].
**Outputs:** A trained NeRF model (MLPs for density $\sigma$ and color $\mathbf{c}$) and associated training metrics [G].

**Data Structures:**
*   **Ray Batch:** A batch of $B$ rays processed per iteration [S2, unofficial].
*   **Sample Points:** $N_c$ coarse samples and $N_f$ fine samples generated along each ray segment [S2, unofficial].
*   **Tone-Mapped Target:** The ground truth LDR image, tone-mapped to match the prediction pipeline [S1].

**Parameters:**
*   $N_c = 64$: Number of samples in the coarse phase [S2, unofficial].
*   $N_f = 128$: Number of samples in the fine phase [S2, unofficial].
*   $B = 2048$: Batch size (rays per iteration) [S2, unofficial].
*   $T_{max} = 200,000$: Maximum solver steps [S2, unofficial].
*   Resolution: $800 \times 600$ pixels [S2, unofficial].

**Steps:**
1.  **Ray Sampling:** Randomly select $B$ rays from the training views [S2, unofficial].
2.  **Volume Rendering:** Query the coarse and fine MLPs for density and color at the sample points, then integrate to compute the predicted HDR-equivalent pixel color [G].
3.  **Tone-Mapping:** Apply a tone-mapping operator to the predicted HDR pixel values to convert them into LDR pixel values [S1].
4.  **Loss Computation:** Compute the loss by comparing the tone-mapped predictions to the tone-mapped ground truth LDR views [S1].
5.  **Optimization:** Update the NeRF parameters using gradient descent [G].
6.  **Termination:** Stop after $T_{max}$ solver steps [S2, unofficial].

**Pitfalls:**
*   Training directly on HDR views can fail to encode all scene areas well due to the high dynamic range, even when using tone-mapped colors for loss calculation [S1]. The NeRF-GT baseline avoids this by using LDR inputs [S1].

## Subtopics

### NeRF Baseline
The standard NeRF configuration used for performance comparison in timing studies [S2, unofficial]. It uses the same sampling and batch parameters as the NeRF-GT setup but serves as a general reference for training speed and convergence behavior across different representation methods [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** 0.40 seconds per iteration [S2, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Rendering time is 32 seconds per frame [S2, unofficial].
*   **Scaling:** The method processes 2,048 rays per batch. Timing results were derived by sampling 100 iterations and extrapolating [S2, unofficial].
*   **Strengths:** Provides a stable baseline for LDR scenes; avoids the encoding difficulties of HDR data [S1].
*   **Limitations:** Limited to LDR inputs; may not capture high dynamic range details without modification [S1].

## Background
The NeRF-GT baseline is derived from the original NeRF paper [S2, unofficial]. The specific configuration (64/128 samples, 2048 batch size) was inspired by the `config_fern.txt` configuration provided by the original NeRF authors [S2, unofficial]. It is used as a reference point for training speed and convergence behavior in timing studies [S2, unofficial].

## Sources
[S1] HDR-NeRF: High Dynamic Range Neural Radiance Fields, https://xhuangcv.github.io/hdr-nerf/, fetched 2026-10-27
[S2] Fast Training of Neural Lumigraph Representations using Meta Learning, https://doi.org/10.48550/arxiv.2106.14942, fetched 2026-10-26 (unofficial)
