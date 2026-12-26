# Two-level order


## Overview
Two-level order is a rendering strategy that approximates per-splat depth sorting by organizing splats into spatial boxes and sorting these boxes, while relying on a stored or derived order for splats within each box [S1, unofficial]. It avoids per-frame global sorting by using geometric heuristics for intra-box ordering [S1, unofficial]. It solves the computational bottleneck of sorting millions of splats per frame by reducing the sort key to box centroids [S1, unofficial].

## How it works
**Inputs:** Camera position $\mathbf{o}$, viewing direction $\mathbf{a}_b$ (or tile bounds), list of boxes containing splats, and for each box $b$, a stored order of splats and a principal axis $\mathbf{a}_b$ [S1, unofficial].
**Outputs:** A sequence of draw calls or splat processing steps ordered front-to-back [G].

**Data Structures:**
1. **Box List:** A list of active boxes. Each box $b$ has: Centroid $\bar{\mu}_b$, Principal axis $\mathbf{a}_b$ (unit vector), Sign bit $s_b \in \{-1, 1\}$, and List of splats in stored order [S1, unofficial].
2. **Tile/Box Index:** Pairs of (tile, box) sorted by distance [S1, unofficial].

**Steps:**
1. **Compute Box Sign:** For each box $b$, compute the sign $s_b$ based on the camera position $\mathbf{o}$ and the box's principal axis $\mathbf{a}_b$:
   $$s_b = \text{sign}((\bar{\mu}_b - \mathbf{o}) \cdot \mathbf{a}_b) \quad (1)$$
   [S1, unofficial]
   * If $s_b > 0$, the stored order is front-to-back relative to the camera [S1, unofficial].
   * If $s_b \le 0$, the stored order is back-to-front; the renderer must read splats in reverse stored order [S1, unofficial].
   * Note: $\mathbf{a}_b$ is the principal eigenvector of the covariance of vectors from training cameras to the box centroid [S1, unofficial]. For 360-degree captures, the mean direction cancels, but $\mathbf{a}_b$ remains well-defined [S1, unofficial].
2. **Sort Boxes:** Sort the active boxes by their centroid depth relative to the camera [S1, unofficial]. Alternatively, use BSP traversal for exact visibility order, which visits the child on the camera side of split planes first [S1, unofficial].
3. **Process Boxes:** For each box $b$ in the sorted list:
   a. Determine traversal direction using $s_b$ [S1, unofficial].
   b. Iterate through the splats in box $b$:
       * If $s_b > 0$, iterate splats in stored order [S1, unofficial].
       * If $s_b \le 0$, iterate splats in reverse stored order [S1, unofficial].
   c. Render splats using standard volume rendering integration (e.g., front-to-back alpha blending) [G].

**Parameters:**
* Box size (e.g., $K=128$ splats per box). Smaller boxes lower approximation error but increase draw call overhead [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Splats Extend Across Faces:** Splats are not confined to their cell boundaries; they extend across faces. This causes ordering errors even with perfect BSP box order, as splats from a "back" box may visually occlude splats from a "front" box [S1, unofficial].
* **360-Degree Captures:** The mean direction of training cameras cancels out, but the principal axis $\mathbf{a}_b$ remains valid for determining $s_b$ [S1, unofficial].
* **Precision:** Centroid-depth sorting fails the "consecutive box" check for ~10% of pairs, whereas BSP order passes for all tested pairs. However, BSP order still yields lower PSNR due to the splat extension issue [S1, unofficial].

## Subtopics

### Reversible Stored Order
A box traversal order that allows reading a box's splats in either front-to-back or back-to-front direction based on a stored sign bit $s_b$, avoiding per-frame sorting of splats within a box [S1, unofficial]. It is chosen when computational efficiency is prioritized over perfect intra-box depth accuracy [S1, unofficial]. It sets itself apart from "Stored Order" (which only supports one direction) and "Per-frame In-box Sort" (which sorts every frame) [S1, unofficial]. The sign $s_b$ is computed as $s_b = \text{sign}((\bar{\mu}_b - \mathbf{o}) \cdot \mathbf{a}_b)$ [S1, unofficial]. If $s_b > 0$, read stored order; if $s_b \le 0$, read reverse stored order [S1, unofficial]. Pitfall: For 360-degree captures, the mean of directions cancels out, but the principal axis remains well-defined [S1, unofficial].

## Operating characteristics
**Time Complexity:** Sorting boxes by centroid depth is $O(N \log N)$ where $N$ is the number of boxes, significantly faster than sorting $M$ splats ($M \gg N$) [S1, unofficial].
**Memory Complexity:** Requires storing box metadata (centroid, axis, sign) and maintaining box-splat indices. Compact format reduces memory by an order of magnitude compared to standard PL formats [S1, unofficial].
**Performance:** On CPU (throttled 4x), AbacusGS (two-level order) takes 6.3 ms for order vs. 45.2 ms for 3DGS depth sort. Frame time is 23.5 ms vs. 65.7 ms, achieving 60 FPS [S1, unofficial].
**Strengths:** Eliminates per-frame global sorting; enables compact file formats; maintains high frame rates [S1, unofficial].
**Limitations:** Approximate ordering leads to visual artifacts (e.g., transparency errors) due to splats extending across cell boundaries [S1, unofficial].
**When to Use:** Real-time rendering of large-scale Gaussian splatting scenes where sorting cost is prohibitive [S1, unofficial].
**When Not to Use:** When visual correctness of transparency is critical and artifacts are unacceptable, or when scene size is small enough for global sorting [S1, unofficial].

## Background
Originated in AbacusGS (2026), a method for Gaussian Splatting without per-splat sorting [S1, unofficial]. Building the per-frame index takes less time because the index sorts pairs of tile and box [S1, unofficial].

## Sources
[S1] AbacusGS: Gaussian Splatting without Per-Splat Sorting, https://doi.org/10.48550/arxiv.2611.01534, fetched 2026-11-04 (unofficial)
