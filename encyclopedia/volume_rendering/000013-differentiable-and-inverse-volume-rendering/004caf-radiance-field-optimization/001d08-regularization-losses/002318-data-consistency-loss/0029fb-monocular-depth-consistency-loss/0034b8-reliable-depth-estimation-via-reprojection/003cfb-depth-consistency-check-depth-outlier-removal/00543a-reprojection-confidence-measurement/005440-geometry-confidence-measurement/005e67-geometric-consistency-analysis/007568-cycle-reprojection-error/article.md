# Cycle Reprojection Error
Also called: Multi-view Consistency Metric, Per-pixel Cycle Reprojection Error

## Overview
Cycle Reprojection Error is a metric used to evaluate geometric consistency across multiple views in depth rendering and reconstruction [S1, unofficial]. It measures the Euclidean distance between original and reprojected pixel locations after a round-trip projection through 3D space [S1, unofficial].

## How it works
**Inputs:**
- Depth map $D_{ref}$ for a reference view [S1, unofficial].
- Camera intrinsic matrix $K$ and extrinsic matrix $[R|t]$ for the reference view [G].
- Camera intrinsic matrix $K'$ and extrinsic matrix $[R'|t']$ for a neighboring view [G].
- Pixel coordinates $(u, v)$ in the reference view [G].

**Outputs:**
- Scalar cycle error $E_{cycle}$ for each pixel [S1, unofficial].

**Data Structures:**
- Depth map: 2D array of floating-point values representing distance along the viewing ray or Euclidean distance to the camera center [G].
- Camera matrices: $3 \times 3$ intrinsic and $3 \times 4$ extrinsic matrices [G].

**Steps:**
1. **Back-project to 3D:** For each pixel $(u, v)$ in the reference view with depth $d = D_{ref}(u, v)$, compute the 3D point $P_{ref}$ in the reference camera coordinate system [S1, unofficial].
   $$P_{ref} = d \cdot K^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$
   [G] This assumes $d$ is the Euclidean distance from the camera center. If $d$ is optical-axis depth, use $P_{ref} = \begin{bmatrix} (u - c_x) \frac{d}{f_x} \\ (v - c_y) \frac{d}{f_y} \\ d \end{bmatrix}$.
2. **Transform to Neighbor Space:** Transform $P_{ref}$ to the neighboring view's coordinate system [S1, unofficial].
   $$P_{neighbor} = R_{rel} P_{ref} + t_{rel}$$
   [G] where $R_{rel} = R' R^T$ and $t_{rel} = t' - R' R^T t$.
3. **Project to Neighbor View:** Project $P_{neighbor}$ into the neighboring view's image plane to sample the corresponding depth value [S1, unofficial].
   $$\begin{bmatrix} u'_{proj} \\ v'_{proj} \\ w' \end{bmatrix} = K' P_{neighbor}$$
   $$u'_{proj} = \frac{u'_{proj}}{w'}, \quad v'_{proj} = \frac{v'_{proj}}{w'}$$
4. **Sample Depth in Neighbor View:** Sample the depth value $d'$ from the neighboring view's depth map $D_{neighbor}$ at $(u'_{proj}, v'_{proj})$ [S1, unofficial].
   [G] If $(u'_{proj}, v'_{proj})$ is outside image bounds or $w' \le 0$, the point is invalid and the error is masked or set to infinity.
5. **Back-project to Neighbor 3D:** Compute the 3D point $P'_{neighbor}$ in the neighbor camera coordinate system using the sampled depth $d'$ [S1, unofficial].
   $$P'_{neighbor} = d' \cdot K'^{-1} \begin{bmatrix} u'_{proj} \\ v'_{proj} \\ 1 \end{bmatrix}$$
6. **Reproject to Reference View:** Transform $P'_{neighbor}$ back to the reference view's coordinate system and project to 2D [S1, unofficial].
   $$P'_{ref} = R_{rel}^T (P'_{neighbor} - t_{rel})$$
   $$\begin{bmatrix} u'_{final} \\ v'_{final} \\ w'_{final} \end{bmatrix} = K P'_{ref}$$
   $$u'_{final} = \frac{u'_{final}}{w'_{final}}, \quad v'_{final} = \frac{v'_{final}}{w'_{final}}$$
7. **Compute Error:** Calculate the Euclidean distance between the original pixel $(u, v)$ and the reprojected pixel $(u'_{final}, v'_{final})$ to obtain the cycle error [S1, unofficial].
   $$E_{cycle} = \sqrt{(u - u'_{final})^2 + (v - v'_{final})^2}$$

**Parameters:**
- None explicitly defined in the source.

**Edge Cases and Pitfalls:**
- **Occlusions:** If the point is occluded in the neighbor view, the sampled depth $d'$ corresponds to a different surface, yielding a large error [G]. This is expected for consistency checking.
- **Invalid Projections:** Points behind the camera ($w' \le 0$) or outside bounds must be handled [G]. Typically, these pixels are masked or assigned a high error.
- **Depth Ambiguity:** Noisy or ambiguous depth maps may produce high cycle errors even for correct geometry [G].

## Subtopics

### [Multi-View Geometric Consistency Loss](24950-multi-view-geometric-consistency-loss.md)
Computes a loss based on the consistency of projected 2D coordinates between two views, derived from depth values and camera geometry. It differs from [Cycle Reprojection Error](23215-cycle-reprojection-error.md) by using explicit matched UV coordinates from a correspondence dataset rather than computing reprojection error for all pixels, making it a supervised geometric consistency metric.

## Operating characteristics
- **Time Complexity:** $O(N)$ per pixel pair, where $N$ is the number of pixels, requiring per-pixel matrix operations [G].
- **Memory Complexity:** $O(N)$ to store depth maps and intermediate 3D points [G].
- **Measured Performance:** The full pipeline incorporating this metric is faster than GeoSVR (15 vs. 53 min) and PGSR (25 vs. 30 min) for the same iterations, but slower than fastest baselines due to binary search and multi-view term costs [S1, unofficial].
- **Strengths:** Provides a per-pixel measure of geometric consistency without ground-truth 3D models, useful for evaluating depth-rendering methods [S1, unofficial].
- **Limitations:** Computationally expensive due to multiple projections/back-projections; sensitive to noise and occlusions [G].
- **When to use:** During training to evaluate geometric consistency and compare depth-rendering methods [S1, unofficial].

## Background
Cycle Reprojection Error is used in Geometry-Grounded Gaussian Splatting to evaluate geometric consistency across views [S1, unofficial]. It is compared with methods like PGSR and RaDe-GS [S1, unofficial].

## Sources
[S1] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)
