# NLR Baseline


## Overview
The NLR Baseline is a reference implementation of the Neural Lumigraph Representation for differentiable volume rendering [S1, unofficial]. It establishes a performance benchmark for neural radiance field optimization [S1, unofficial]. It is distinguished from its siblings by its specific light field representation, which typically incurs higher per-iteration computational costs compared to standard NeRF or IDR baselines [S1, unofficial].

## How it works
The NLR Baseline optimizes the weights of shape and color prediction networks to minimize the reconstruction error between rendered and ground truth images [G]. The method relies on the differentiable volume rendering integral defined in [Training Setup and Baselines](13740-training-setup-and-baselines.md) [G].

**Inputs:** Training images with known camera poses and corresponding ground truth pixel colors [G].
**Outputs:** Optimized network weights for density ($\sigma$) and color ($\mathbf{c}$) [G].
**Data Structures:**
*   **Shape Network:** Predicts density $\sigma$ at a 3D point $\mathbf{x}$ [G].
*   **Color Network:** Predicts color $\mathbf{c}$ at $\mathbf{x}$ given viewing direction $\mathbf{d}$ [G].
**Algorithm Steps:**
1.  **Ray Sampling:** For each training image, sample $N$ points along rays $\mathbf{r}$ passing through pixels. The distance between consecutive samples is $\delta_i$ [G].
2.  **Network Forward Pass:** For each sample point $i$ on ray $\mathbf{r}$:
    *   Compute density $\sigma_i = \text{ShapeNet}(\mathbf{x}_i)$ [G].
    *   Compute color $\mathbf{c}_i = \text{ColorNet}(\mathbf{x}_i, \mathbf{d})$ [G].
3.  **Opacity and Transmittance Calculation:**
    *   Compute opacity: $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ [G].
    *   Compute transmittance: $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ [G].
    *   [G] Clamp $\sigma_i \delta_i$ to prevent numerical underflow in $T_i$ or overflow in $\alpha_i$.
4.  **Volume Rendering:** Compute the final color $C(\mathbf{r})$:
    $$ C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i $$
5.  **Loss Computation:** Calculate the Mean Squared Error (MSE) between the rendered color $C(\mathbf{r})$ and the ground truth pixel color [G].
6.  **Optimization:** Update network weights using gradient descent (e.g., Adam) to minimize the loss [G].
**Parameters:**
*   **Resolution:** Training and testing views are processed at 800x600 resolution [S1, unofficial].
*   **Inner Loop Steps:** The number of optimization steps per meta-iteration matches the baseline method's step count [S1, unofficial].
**Edge Cases:**
*   **Precision:** Numerical stability requires clamping $\sigma_i \delta_i$ to prevent underflow in $T_i$ or overflow in $\alpha_i$ [G].

## Subtopics

### MetaNLR Baseline
MetaNLR wraps the NLR implementation with an outer meta-learning loop that learns the initialization of the shape and color networks using Reptile [S1, unofficial]. Meta-training and testing are performed on the same meta-training and meta-test scenes [S1, unofficial]. Specialization to test scenes uses the same training and testing views at 800x600 resolution [S1, unofficial]. It uses a meta-learning rate of $5 \times 10^{-2}$ [S1, unofficial]. Unlike the standard baseline, it optimizes feature processing networks for multiple entire images per iteration instead of randomly selected rays, resulting in significantly larger ray-batch sizes and longer iteration times but requiring fewer total iterations to converge [S1, unofficial].

## Operating characteristics
*   **Training Time:** 2.21 seconds per iteration [S1, unofficial]. This is significantly slower than NeRF (0.40 sec/iteration) and IDR (0.2 sec/iteration) [S1, unofficial].
*   **Rendering Time:** 0.025 seconds per frame [S1, unofficial].
*   **Scaling:** MetaNLR++ takes 2.19 sec/iteration without shape optimization and 7.69 sec/iteration with shape optimization [S1, unofficial]. The increased iteration time is attributed to optimizing for multiple entire images instead of random rays, resulting in significantly larger ray-batch sizes [S1, unofficial].
*   **Strengths:** Requires significantly fewer iterations to converge compared to standard baselines [S1, unofficial].
*   **Limitations:** Higher per-iteration computational cost compared to other baselines [S1, unofficial].

## Background
The NLR Baseline originates from the Neural Lumigraph Representation method [S1, unofficial]. It is used as a reference point in studies comparing fast training techniques for neural radiance fields, specifically in the context of meta-learning for novel view synthesis [S1, unofficial].

## Sources
[S1] Fast Training of Neural Lumigraph Representations using Meta Learning, https://doi.org/10.48550/arxiv.2106.14942, fetched 2026-10-26 (unofficial)
