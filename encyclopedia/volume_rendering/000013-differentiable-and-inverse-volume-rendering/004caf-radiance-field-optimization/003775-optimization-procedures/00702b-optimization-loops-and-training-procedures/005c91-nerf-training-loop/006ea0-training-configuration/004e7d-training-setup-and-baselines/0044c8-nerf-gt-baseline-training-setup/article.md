# NeRF-GT Baseline Training Setup

Also called: NeRF-GT

## Overview
The NeRF-GT baseline establishes a ground-truth reference for Neural Radiance Field (NeRF) optimization by training directly on High Dynamic Range (HDR) views [S1]. It solves the problem of establishing a performance upper bound for methods that operate on Low Dynamic Range (LDR) data by providing a target where the full radiometric range is preserved [S1]. It differs from standard NeRF training [13271-nerf-training-setup.md] by utilizing HDR inputs and a specific tone-mapping loss strategy [S1].

## How it works
The method optimizes the standard NeRF MLP weights (density $\sigma$ and color $\mathbf{c}$) using gradient descent [S1]. The core distinction lies in the data pipeline: inputs are HDR images, and the loss is computed on tone-mapped LDR representations [S1].

**Inputs and Outputs:**
*   **Input:** A set of $M$ training views, each consisting of an HDR image $\mathbf{I}_{hdr}$ and its corresponding camera pose $\mathbf{P}$ [S1].
*   **Output:** A trained NeRF model capable of rendering HDR volumes [S1].

**Data Structures:**
*   **NeRF Model:** Standard MLP mapping 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ to density $\sigma$ and color $\mathbf{c}$ [G].
*   **Ray Batch:** A set of $B$ rays sampled from the training images [G].

**Steps:**
1.  **Ray Sampling:** For each training image, sample $N$ points along each ray [G]. The baseline uses a two-stage sampling strategy:
    *   Coarse phase: $N_c = 64$ samples per ray [S2, unofficial].
    *   Fine phase: $N_f = 128$ samples per ray [S2, unofficial].
2.  **Volume Rendering:** Compute the predicted HDR color $\mathbf{C}_{pred}$ for each ray using the discretized volume rendering integral:
    $$ \mathbf{C}_{pred} = \sum_{i=1}^{N} T_i \alpha_i \mathbf{c}_i $$
    where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ and $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ [13740-training-setup-and-baselines.md].
3.  **Tone Mapping:** Apply a tone-mapping operator $f_{TM}(\cdot)$ to convert the predicted HDR values to LDR:
    $$ \mathbf{C}_{pred}^{LDR} = f_{TM}(\mathbf{C}_{pred}) $$
    The same tone-mapping function is applied to the ground truth HDR image $\mathbf{I}_{hdr}$ to obtain $\mathbf{I}_{gt}^{LDR} = f_{TM}(\mathbf{I}_{hdr})$ [S1].
4.  **Loss Computation:** Compute the loss by comparing the tone-mapped predictions to the tone-mapped ground truth LDR views [S1].
5.  **Optimization:** Update network weights using gradient descent to minimize the loss [S1].

**Parameters:**
*   **Batch Size:** 2,048 rays per batch [S2, unofficial].
*   **Resolution:** 800 × 600 pixels [S2, unofficial].
*   **Iterations:** Training stops after 200,000 solver steps [S2, unofficial].
*   **Tone Mapping:** The specific hyperparameters are not detailed, but consistency between prediction and ground truth is required, using the same settings for all HDR images [S1].

**Pitfalls:**
*   **Dynamic Range Encoding:** Training directly on HDR views can fail to encode all scene areas well due to the high dynamic range, even when using tone-mapped colors for loss calculation [S1].

## Subtopics

### NeRF Baseline
The standard NeRF configuration used as a comparative baseline in performance evaluations [S2, unofficial]. It utilizes the same sampling strategy (64 coarse, 128 fine samples) and batch size (2,048 rays) as the NeRF-GT setup but typically operates on LDR data or serves as a reference for iteration counts and convergence behavior [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** 0.40 seconds per iteration [S2, unofficial].
*   **Memory Complexity:** Not given in the sources [G].
*   **Performance:** Rendering time is approximately 32 seconds per frame [S2, unofficial].
*   **Strengths:** Provides an upper-bound performance metric for HDR synthesis tasks [S1].
*   **Limitations:** Susceptible to poor encoding of high-dynamic-range details despite tone-mapped loss [S1].
*   **When to use:** When establishing a ground-truth reference for HDR NeRF methods or comparing against LDR-based approaches [S1].
*   **When not to use:** Not given in the sources [G].

## Background
The NeRF-GT baseline originates from the HDR-NeRF paper, which introduced a dataset and method for high dynamic range neural radiance fields [S1]. It was designed to address the lack of appropriate datasets for novel HDR view synthesis, utilizing HDR views rendered from 3D models via Blender's Cycles path-tracer [S1]. The baseline configuration details (sampling rates, batch sizes) were adapted from the original NeRF implementation's recommended settings for the DTU dataset evaluation [S2, unofficial].

## Sources
[S1] HDR-NeRF: High Dynamic Range Neural Radiance Fields, https://xhuangcv.github.io/hdr-nerf/, fetched 2026-10-27
[S2] Fast Training of Neural Lumigraph Representations using Meta Learning, https://doi.org/10.48550/arxiv.2106.14942, fetched 2026-10-26 (unofficial)
