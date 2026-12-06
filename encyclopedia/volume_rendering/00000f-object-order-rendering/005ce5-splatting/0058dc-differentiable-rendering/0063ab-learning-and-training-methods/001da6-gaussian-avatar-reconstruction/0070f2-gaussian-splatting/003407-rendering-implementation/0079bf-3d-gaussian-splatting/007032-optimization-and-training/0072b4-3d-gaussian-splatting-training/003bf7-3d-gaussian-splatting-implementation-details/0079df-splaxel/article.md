# Splaxel

Also called: Pixel-level Communication for Distributed 3DGS

## Overview
Splaxel is a distributed training framework for 3D Gaussian Splatting (3DGS) that replaces Gaussian-level communication with pixel-level communication to eliminate scalability bottlenecks in large-scale scene reconstruction [S1, unofficial]. It sets itself apart from prior Gaussian-level approaches by ensuring that communication cost remains constant with respect to scene complexity and resolution, rather than growing with the number of Gaussians [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of camera poses and images; a partitioned scene of 3D Gaussians distributed across $M$ GPUs [S1, unofficial].
*   **Outputs:** Gradients for local Gaussian parameters on each GPU; final rendered images for loss computation [S1, unofficial].

**Data Structures:**
*   **Gaussian Partition $Q^m$:** The set of Gaussians stored on GPU $m$ [S1, unofficial].
*   **Partial Pixel Data:** For each pixel $p$ and GPU $m$, the following values are transmitted:
    *   $C_p^m$: Partial pixel color.
    *   $T_p^m$: Partial transmittance.
    *   $D_p^m$: Partial depth.
*   **Partition Geometry:** Partitions must be convex (e.g., axis-aligned bounding boxes) to ensure each camera ray intersects each GPU's region at most once [S1, unofficial].

**Algorithm Steps:**
1.  **Local Rendering:** Each GPU $m$ renders partial pixel contributions $C_p^m$ by blending its local Gaussians $Q^m$ in depth order [S1, unofficial]. The Gaussians associated with the camera ray of pixel $p$ are sorted locally by depth [S1, unofficial].
2.  **Global Composition:** Partial pixels from all GPUs are sorted by their partial depth $D_p^m$ [S1, unofficial]. The GPUs are traversed from front to back along the camera ray to accumulate the global color $C_p$ [S1, unofficial].
3.  **Backward Propagation:** Loss $L$ is calculated against ground truth [S1, unofficial]. Gradients for local Gaussians are computed using Eqs. 6 and 7 (not explicitly provided in source, but described as utilizing locally stored partial transmittance and colors from other GPUs) [S1, unofficial]. This step requires no additional cross-GPU communication beyond the forward pass data [S1, unofficial].
4.  **Load Balancing and Repartitioning:** 
    *   **Monitor:** Check load balance every few thousand iterations via a lightweight all-gather of per-GPU Gaussian counts (<100 ms) [S1, unofficial].
    *   **Metric:** Imbalance ratio is defined as:
        $$\text{Imbalance Ratio} = \frac{N_{\text{max}}}{\bar{N}} - 1$$
        where $N_{\text{max}}$ is the Gaussian count of the most loaded partition and $\bar{N}$ is the average across all partitions [S1, unofficial].
    *   **Repartition:** If imbalance ratio > 20%, compute new boundaries using lightweight local spatial histograms, followed by all-to-all redistribution [S1, unofficial].
5.  **Speculative Evaluation for Flipped Pixels:** When a GPU is pruned for a pixel, active GPUs retain stale per-partition transmittance consumption budgets [S1, unofficial]. In subsequent iterations:
    *   Each active GPU obtains a fresh residual transmittance from routine global composition [S1, unofficial].
    *   Check if residual budget exceeds threshold $\epsilon$ [S1, unofficial].
    *   If so, perform speculative evaluation by sequentially subtracting each pruned GPU’s stale consumption budget in depth order until residual budget falls below $\epsilon$ [S1, unofficial].
    *   Only pruned GPUs whose budgets are fully covered are counted as flips [S1, unofficial].

**Formulas:**
*   **Partial Color:**
    $$C_p^m = \sum_{i \in Q^m} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) \quad (3)$$
    Where $c_i$ is color, $\alpha_i$ is opacity, and $d_i$ is depth of Gaussian $i$ [S1, unofficial]. The index $i$ iterates over Gaussians in $Q^m$ sorted by depth [S1, unofficial].
*   **Partial Transmittance and Depth:**
    $$T_p^m = \prod_{i \in Q^m} (1 - \alpha_i), \quad D_p^m = \sum_{i \in Q^m} d_i \prod_{j=1}^{i-1} (1 - \alpha_j) \quad (4)$$
*   **Global Composition:**
    $$C_p = \sum_{m=1}^{M} C_p^m \prod_{k < m} T_p^k \quad (5)$$
    This equation holds equivalently to the standard 3DGS rendering equation for all pixels $p$ [S1, unofficial]. The index $m$ iterates over GPUs sorted by depth [S1, unofficial].

**Parameters:**
*   **Imbalance Threshold:** 20% [S1, unofficial].
*   **Convexity:** Partitions must be convex (e.g., axis-aligned bounding boxes) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Saturation Stability:** Pixels marked as saturated may later become informative again (flip cases) [S1, unofficial]. However, flip rates are low (<0.5%) and ignoring flips yields negligible quality loss (<0.05dB PSNR), so frequent re-evaluation is unnecessary [S1, unofficial].
*   **Stale Transmittance:** Handled via speculative evaluation using fresh residual transmittance and sequential subtraction of stale budgets [S1, unofficial].
*   **Cross-Boundary Handling:** Enabling per-ray filtering improves PSNR by 0.2–0.4 dB across all scenes at negligible training time overhead [S1, unofficial].

## Subtopics

### [Pixel-level Redundancy Reduction](24309-pixel-level-redundancy-reduction.md)
A technique used in distributed 3DGS training to eliminate bandwidth waste caused by geometric invisibility and transmittance saturation by dynamically identifying and excluding pixels that do not influence the final image.

## Operating characteristics
*   **Communication Complexity:** Constant with respect to scene complexity and resolution, unlike Gaussian-level communication where cost grows with the number of Gaussians and GPUs [S1, unofficial].
*   **Performance:** Achieves 2.8–5.6× speedup over Grendel across various datasets and imbalance levels (e.g., 6.0× on Small City Street at 0% imbalance, 5.6× at 20% imbalance) [S1, unofficial].
*   **Imbalance Sensitivity:** At 20% imbalance, per-iteration time increases by 15–19% while maintaining significant speedup over Grendel [S1, unofficial].
*   **Repartitioning Overhead:** Accounts for less than 0.7% of training time across all scenes (e.g., 0.22% for Small City Street, 0.65% for Big City Street) [S1, unofficial].
*   **Flip Rate:** Low (0.18%–0.42% across tested scenes), making the assumption that flipped pixels are negligible valid for most cases [S1, unofficial].
*   **Usage:** Designed for large-scale scene reconstruction (e.g., Small City Street, Big City Aerial) [S1, unofficial].

## Background
Splaxel was introduced in the paper "Splaxel: Efficient Distributed Training of 3D Gaussian Splatting for Large-scale Scene Reconstruction via Pixel-level Communication" [S1, unofficial]. It addresses the scalability issues of distributed 3DGS training by reformulating the communication pattern from Gaussian-level to pixel-level, leveraging the geometric properties of convex partitions to maintain global blending order [S1, unofficial].

## Sources
[S1] Splaxel: Efficient Distributed Training of 3D Gaussian Splatting for Large-scale Scene Reconstruction via Pixel-level Communication, https://doi.org/10.48550/arxiv.2606.18588, fetched 2026-10-26 (unofficial)
