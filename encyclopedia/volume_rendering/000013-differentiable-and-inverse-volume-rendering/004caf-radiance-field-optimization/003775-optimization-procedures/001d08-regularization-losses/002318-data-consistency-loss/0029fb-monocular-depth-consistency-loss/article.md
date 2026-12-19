# Monocular Depth Consistency Loss

Also called: Monocular Depth Loss, Monocular Depth Regularization, Static monocular depth loss

## Overview
Monocular Depth Consistency Loss enforces geometric consistency in neural radiance field optimization by aligning rendered depth estimates with dense depth priors derived from off-the-shelf monocular depth estimation (MDE) networks [S1, S3, S4]. It solves the problem of scale ambiguity inherent in monocular predictions by computing closed-form scale and shift parameters to align the rendered depth with the MDE output [S3, S4]. Unlike sibling methods such as [Depth Consistency Loss](16534-depth-consistency-loss.md) which may use sensor data, or [Reliable Depth Estimation via Reprojection](7293-reliable-depth-estimation-via-reprojection.md) which uses geometric reprojection checks, this method directly minimizes the L2 distance between the aligned rendered depth and the monocular prior [S1, S3].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $\hat{D}(\mathbf{r})$: Rendered depth map for rays $\mathbf{r}$ in the current batch [S3, S4].
    *   $\bar{D}(\mathbf{r})$: Monocular depth estimate for the same rays, obtained from an external MDE network (e.g., ZoeDepth, DepthAnything, MiDaS) [S1, S2, S3].
    *   $D_{\text{sparse}}(\mathbf{r})$: Optional sparse depth map derived from Structure-from-Motion (SfM) points projected to the camera view, used in some variants for initial scale alignment [S1].
*   **Outputs:**
    *   $\mathcal{L}_{\text{Mono}}$: Scalar loss value [S3, S4].
    *   $\eta, \epsilon$ (or $w, q$): Scale and shift parameters computed for the current batch [S3, S4].

**Data Structures:**
*   **Depth Maps:** 2D arrays (height $\times$ width) or flattened vectors of depth values corresponding to pixel locations [G].
*   **Rays:** Defined by camera intrinsics and extrinsics, mapping 2D pixel coordinates to 3D rays [G].

**Parameters:**
*   $\eta$ (or $w$): Scale factor [S3, S4].
*   $\epsilon$ (or $q$): Shift factor [S3, S4].
*   $\lambda_2$: Weight for the monocular depth consistency loss in the total loss function [S4].

**Steps:**
1.  **Obtain Monocular Depth:** Run an off-the-shelf MDE network on the input RGB image to generate $\bar{D}(\mathbf{r})$ [S1, S2].
2.  **Compute Alignment Parameters:** Calculate the scale $\eta$ and shift $\epsilon$ (or $w, q$) that best align the rendered depth $\hat{D}(\mathbf{r})$ with the monocular depth $\bar{D}(\mathbf{r})$ using a closed-form least-squares solution [S3, S4]. These parameters must be computed separately for each training batch because the scale and shift of monocular predictions vary across batches [S3, S4].
    *   The alignment minimizes the error: $\sum_{\mathbf{r}} \| (\eta \hat{D}(\mathbf{r}) + \epsilon) - \bar{D}(\mathbf{r}) \|^2$ [S3].
    *   The closed-form solution for $\eta$ and $\epsilon$ is derived from linear regression [S3, S4].
3.  **Calculate Loss:** Compute the L2 loss between the aligned rendered depth and the monocular depth [S3, S4].
    *   Formula: $\mathcal{L}_{\text{Mono}} = \sum_{\mathbf{r}} \| (\eta \hat{D}(\mathbf{r}) + \epsilon) - \bar{D}(\mathbf{r}) \|^2$ [S3].
    *   Alternatively, using $w$ and $q$: $\mathcal{L}_{\text{depth}} = \sum_{\mathbf{r} \in R} \| (w \hat{D}(\mathbf{r}) + q) - \bar{D}(\mathbf{r}) \|^2$ [S4].
4.  **Integrate into Training:** Add $\mathcal{L}_{\text{Mono}}$ to the total loss function, often weighted by $\lambda_2$ [S4]. In some contexts, this loss replaces the standard sensor-based depth loss $\mathcal{L}_D$ when no sensor data is available [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def monocular_depth_consistency_loss(rendered_depth, monocular_depth):
    """
    Computes the Monocular Depth Consistency Loss.
    
    Args:
        rendered_depth (list of floats): Rendered depth map D_hat(r) for the current batch.
        monocular_depth (list of floats): Monocular depth estimate D_bar(r) from an MDE network.
        
    Returns:
        float: Scalar loss value L_Mono.
        float: Scale parameter eta.
        float: Shift parameter epsilon.
    """
    # Flatten depth maps to 1D lists and filter invalid pixels (depth <= 0)
    d_hat = [d for d in rendered_depth if d > 0]
    d_bar = [d for d in monocular_depth if d > 0]
    
    # Handle edge case: no valid pixels
    if len(d_hat) == 0:
        return 0.0, 1.0, 0.0
        
    N = len(d_hat)
    sum_x = sum(d_hat)
    sum_y = sum(d_bar)
    sum_xy = sum(x * y for x, y in zip(d_hat, d_bar))
    sum_x2 = sum(x * x for x in d_hat)
    
    # Denominator for the closed-form least-squares solution
    denominator = N * sum_x2 - sum_x * sum_x
    
    # Guard against division by zero if all rendered depths are identical
    if denominator == 0:
        eta = 1.0
        epsilon = (sum_y / N) - eta * (sum_x / N)
    else:
        # Closed-form slope (scale) and intercept (shift)
        eta = (N * sum_xy - sum_x * sum_y) / denominator
        epsilon = (sum_y - eta * sum_x) / N
        
    # Compute L2 loss between aligned rendered depth and monocular depth
    loss = sum((eta * x + epsilon - y) ** 2 for x, y in zip(d_hat, d_bar))
    
    return loss, eta, epsilon
```

**Edge Cases and Pitfalls:**
*   **Scale Ambiguity:** Monocular depth estimates are only up-to-scale [S3, S4]. The closed-form alignment handles this, but if the rendered depth is degenerate (e.g., constant value), the denominator in the closed-form least-squares solution becomes zero, requiring a numerical guard [G].
*   **Batch Variance:** The scale and shift parameters $\eta$ and $\epsilon$ vary across batches [S3, S4]. They must be recalculated for each batch and cannot be shared or averaged across batches [S3, S4].
*   **Inaccuracy of MDE:** Off-the-shelf MDE networks can produce noisy or incorrect depth estimates, especially in textureless regions or near occlusions [S1, S5].
*   **Multi-View Inconsistency:** Monocular cues alone do not guarantee multi-view consistency [S4]. Optimization may result in duplicated objects or incorrect geometry if not supplemented with other constraints (e.g., sparse SfM points or photometric consistency) [S4].

## Subtopics

### [Reliable Depth Estimation via Reprojection](7293-reliable-depth-estimation-via-reprojection.md)
Reliable Depth Estimation via Reprojection identifies trustworthy monocular depth estimates by verifying their geometric consistency across views. It solves noisy depth supervision in radiance field optimization by distinguishing between reliable and unreliable depth predictions using intensity-based reprojection errors. It sets itself apart from [Monocular Depth Consistency Loss](4668-monocular-depth-consistency-loss.md) by using explicit geometric reprojection checks rather than direct loss minimization, and from [Depth Supervision Loss (Laug)](8111-depth-supervision-loss-laug.md) by providing reliability masks that enable robust, gradient-stopped supervision.

### [Pseudo-depth Supervised Loss](7487-pseudo-depth-supervised-loss.md)
Pseudo-depth Supervised Loss enforces geometric consistency in neural radiance fields by comparing rendered depth against pseudo-depth targets derived from Structure-from-Motion (SfM) data. Unlike standard photometric losses that only constrain color, this method explicitly constrains the density distribution along rays. It distinguishes itself from sibling methods like [Reliable Depth Estimation via Reprojection](7293-reliable-depth-estimation-via-reprojection.md) by relying on sparse SfM point clouds rather than dense multi-view stereo consistency, making it suitable for scenarios where dense depth priors are unavailable but camera poses are known.

### [Self-Supervised Depth Losses](9374-self-supervised-depth-losses.md)
Self-Supervised Depth Losses are regularization terms used in differentiable volume rendering to prevent spiky or noisy depth maps by enforcing geometric smoothness consistent with the rendered RGB image. Unlike standard L1 depth consistency losses that penalize absolute errors, these losses weight the depth derivatives by image gradients, ensuring that depth changes only occur where the RGB image exhibits texture or edges.

### [Depth Prior Loss](10801-depth-prior-loss.md)
Depth Prior Loss is a regularization term used in differentiable volume rendering to constrain scene geometry by aligning rendered depth estimates with external depth priors, such as monocular predictions or stereo ground truth. It differs from its parent [Monocular Depth Consistency Loss](4668-monocular-depth-consistency-loss.md) by directly minimizing the L2 distance between predicted and prior depth values without an intermediate closed-form scale-shift alignment step, and from siblings like [Reliable Depth Estimation via Reprojection](7293-reliable-depth-estimation-via-reprojection.md) by focusing on direct pixel-wise depth consistency rather than geometric reprojection errors.

### [Patch-level Scale-Shift Alignment](12336-patch-level-scale-shift-alignment.md)
Patch-level Scale-Shift Alignment is a regularization technique that adapts monocular depth estimation (MDE) outputs to a Neural Radiance Field (NeRF) scene by optimizing scale and shift parameters locally per image patch rather than globally per image. It solves the problem of local misalignment errors that arise when a single global transformation fails to account for depth inconsistencies among different objects within the same scene. Unlike its sibling [Monocular Depth Consistency Loss](4668-monocular-depth-consistency-loss.md), which computes a single scale-shift pair for the entire batch or image, this method partitions the depth map into non-overlapping patches to minimize local alignment errors.

### [Depth Warping Loss](17401-depth-warping-loss.md)
Depth Warping Loss enforces photometric consistency between a reference view and nearby source views by warping the source images into the reference view using monocular depth estimates. It solves the problem of supervising depth prediction and scene geometry in the absence of ground-truth depth maps by treating the warped source images as pseudo-targets. It operates alongside related methods such as [Reliable Depth Estimation via Reprojection](7293-reliable-depth-estimation-via-reprojection.md), [Pseudo-depth Supervised Loss](7487-pseudo-depth-supervised-loss.md), [Self-Supervised Depth Losses](9374-self-supervised-depth-losses.md), [Depth Prior Loss](10801-depth-prior-loss.md), and [Patch-level Scale-Shift Alignment](12336-patch-level-scale-shift-alignment.md).

### Scale Alignment of Depth Priors
Scale Alignment of Depth Priors aligns the scale of a predicted monocular depth map with sparse COLMAP depths to enable supervision during NeRF optimization [S5]. It uses a log-space scale factor $\alpha$ computed as the average difference between the log of the predicted depth and the log of the sparse depth: $\alpha (D^i_p, D^i_{Sparse}) = \frac {1}{n} \sum _j(\log D^i_p(j) - \log D^i_{Sparse}(j))$ [S5].

### Geometric Consistency Loss
Geometric Consistency Loss $L_{gs}$ maximizes similarity between a training viewpoint and a randomly generated virtual viewpoint to address depth ambiguity from monocular video [S6]. It renders a virtual camera image, extracts features using a pre-trained network (e.g., VGG-16), and samples feature vectors from intersection areas to compare corresponding points, increasing similarity for matching points and decreasing it for contrasting points [S6].

### Weight annealing for monocular geometric cues
Weight annealing for monocular geometric cues is a training strategy that gradually reduces the influence of monocular geometric cues during optimization to compensate for predictor imperfections and scale ambiguity [S4]. It initializes loss weights $\lambda_2$ (monocular depth consistency) and $\lambda_3$ (monocular normal consistency) to their starting values and exponentially anneals them to 0 during the first 200 epochs [S4]. A pitfall is that monocular depth cues are only up-to-scale and do not guarantee multi-view consistency, which can cause the reconstructed mesh to duplicate the object in front of each camera frustum; this is handled by incorporating explicit multi-view constraints such as sparse point clouds from COLMAP [S4].

### Dynamic Monocular Depth Loss
Dynamic Monocular Depth Loss calculates a scale- and shift-invariant loss between the rendered depth and a pre-calculated depth map using MiDaSv2.1 [S2]. It enforces the depth order from multiple pixels of the same frame to match the order of the monocular depth map, addressing issues with pure rotating cameras [S2].

### Depth Rendering Consistency Loss
Depth Rendering Consistency Loss enforces consistency between depth predicted by the backbone branch and depth integrated from the auxiliary rendering branch's density estimates [S7]. It converts the density estimate to a depth map $\hat{z}(\mathbf{r})$ by integrating sampled points $t_k$ along the ray using rendering weights $w_k$: $\hat{z}(\mathbf{r}) = \sum_{k=1}^K w_k t_k$, and minimizes the Smooth-L1 difference between this integrated depth and the backbone prediction $z_{\mathbf{p}}$ [S7].

## Operating characteristics
*   **Time Complexity:** The loss computation involves a closed-form least-squares solution, which is $O(N)$ where $N$ is the number of valid pixels in the batch [S3, S4].
*   **Memory Complexity:** Requires storing the rendered depth map and the monocular depth estimate for the current batch [S2].
*   **Measured Performance:** Improves novel view synthesis results significantly when used with monocular geometric cues [S4]. It is effective in challenging scenarios such as endoscopic sequences where sensor depth is unavailable [S3].
*   **Scaling:** Scales linearly with the number of pixels and batches [S3, S4]. The per-batch calculation of scale and shift parameters ensures robustness but requires recomputation for each batch [S3, S4].
*   **Strengths:** Provides dense geometric supervision in the absence of sensor data [S1, S3]. Handles scale ambiguity via closed-form alignment [S3, S4].
*   **Limitations:** Relies on the accuracy of the off-the-shelf MDE network [S1, S5]. Monocular cues alone do not enforce multi-view consistency, potentially leading to artifacts like duplicated objects if not combined with other constraints (e.g., photometric consistency or sparse SfM points) [S4]. The quality of the MDE prior can degrade if not properly adapted or guided [S5].
*   **When to Use:** When no sensor depth data is available, and camera poses are known or estimated [S1, S3]. Suitable for endoscopic sequences, indoor scenes with sparse SfM points, or dynamic scenes where monocular cues provide valuable regularization [S1, S2, S3].
*   **When Not to Use:** When high-accuracy multi-view consistency is critical and monocular cues are insufficient (e.g., textureless environments) [S4]. When the MDE network is known to be inaccurate for the specific domain [S5].

## Background
Monocular Depth Consistency Loss originated from the need to regularize neural radiance fields and implicit surface reconstructions using monocular geometric cues when ground-truth depth is unavailable [S1, S3, S4]. It was introduced in works such as "Efficient Deformable Tissue Reconstruction via Orthogonal Neural Plane" (Forplane) [S3], "MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction" [S4], and "DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing" [S1]. The method leverages advances in off-the-shelf monocular depth estimation networks (e.g., ZoeDepth, DepthAnything, MiDaS) to provide dense per-pixel depth priors [S1]. It addresses the scale ambiguity of these priors by aligning them with the scene using sparse SfM points or closed-form least-squares solutions per batch [S1, S3, S4]. The method has been applied to endoscopic sequences [S3], dynamic radiance fields [S2], and indoor multi-view stereo optimization [S5].

## Sources
[S1] DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing, https://doi.org/10.1109/wacv61041.2025.00241, fetched 2026-10-26
[S2] Robust Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00010, fetched 2026-10-26
[S3] Efficient Deformable Tissue Reconstruction via Orthogonal Neural Plane, https://doi.org/10.1109/tmi.2024.3388559, fetched 2026-10-26
[S4] MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction, https://doi.org/10.52202/068431-1814, fetched 2026-10-26
[S5] Depth-Guided Optimization of Neural Radiance Fields for Indoor Multi-View Stereo, https://doi.org/10.1109/tpami.2023.3263464, fetched 2026-10-27
[S6] Relightable and Dynamic Gaussian Avatar Reconstruction from Monocular Video, https://doi.org/10.1145/3746027.3754851, fetched 2026-11-06
[S7] RC-MVSNet: Unsupervised Multi-View Stereo with Neural Rendering, https://doi.org/10.1007/978-3-031-19821-2_38, fetched 2026-10-30
