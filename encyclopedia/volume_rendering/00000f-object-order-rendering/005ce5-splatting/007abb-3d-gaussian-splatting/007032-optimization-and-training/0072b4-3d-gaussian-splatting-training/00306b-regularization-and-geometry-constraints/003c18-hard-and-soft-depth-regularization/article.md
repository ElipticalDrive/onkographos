# Hard and Soft Depth Regularization

## Overview
Hard and Soft Depth Regularization is a training strategy for 3D Gaussian Splatting that prevents detail loss and blurred appearance by constraining geometry updates to spatial reshaping (movement of centers) rather than deforming Gaussian shapes [S1]. It sets itself apart from standard depth regularization methods, which often force anisotropic Gaussian primitives to fit smooth monocular depth estimates, by decoupling the optimization of center positions and opacities through two distinct rendered depth maps [S1]. This approach balances the fitting of complex color appearance with smooth coarse depth supervision, addressing the sensitivity of Gaussian radiance fields to small depth errors [S1].

## How it works
**Inputs:**
*   Current set of 3D Gaussians, each defined by center position $\mu$, scale $s$, rotation quaternion $q$, opacity $\alpha$, and spherical harmonic coefficients for color [S1, G].
*   A monocular depth map $D_{\text{mono}}$ corresponding to a training view [S1].
*   Camera parameters for the training view [G].

**Outputs:**
*   Updated center positions $\mu$ and opacities $\alpha$ for the Gaussians [S1].
*   Scale $s$ and rotation $q$ remain unchanged during this specific regularization step [S1].

**Data Structures:**
*   **Gaussian State:** A list of objects or parallel arrays storing $\mu \in \mathbb{R}^3$, $s \in \mathbb{R}^3$, $q \in \mathbb{R}^4$, $\alpha \in [0,1]$ [G].
*   **Depth Maps:** Two rendered depth maps, $D_{\text{hard}}$ and $D_{\text{soft}}$, generated from the current Gaussian state [S1].

**Parameters:**
*   Learning rate for position updates: $\eta_\mu$ [G].
*   Learning rate for opacity updates: $\eta_\alpha$ [G].
*   Depth loss weight: $\lambda_{\text{depth}}$ [G].

**Steps:**
1.  **Freeze Shape Parameters:** During the depth regularization step, fix the scale $s$ and rotation $q$ of all Gaussians. Do not compute gradients for these parameters with respect to the depth loss [S1].
2.  **Render Hard Depth Map ($D_{\text{hard}}$):** Render a depth map using standard alpha-blending accumulation to represent the "hard" surface location, used to supervise center positions [S1]. For a pixel $p$, the depth is computed as the weighted sum of the depths of all splatted Gaussians $g$:
    $$ D_{\text{hard}}(p) = \sum_{g \in \text{pixels}(p)} \alpha_g \tau_g d_g $$
    where $d_g$ is the depth of the Gaussian center projected to the view, $\alpha_g$ is the opacity, and $\tau_g = \prod_{j=1}^{g-1} (1 - \alpha_j)$ is the transmittance [G, standard 3DGS].
3.  **Render Soft Depth Map ($D_{\text{soft}}$):** Render a second distinct depth map to supervise opacity adjustments [S1]. The sources do not specify the exact mathematical formulation for this map, only that it is rendered to compute gradients for opacities [S1].
4.  **Compute Position Loss ($L_{\text{hard}}$):** Calculate the loss between $D_{\text{hard}}$ and the ground truth monocular depth $D_{\text{mono}}$ [S1]. This loss is used to compute gradients that update only the center positions $\mu$ [S1].
5.  **Compute Opacity Loss ($L_{\text{soft}}$):** Calculate the loss between $D_{\text{soft}}$ and $D_{\text{mono}}$ [S1]. This loss is used to compute gradients that update only the opacities $\alpha$ [S1].
6.  **Update Parameters:** Apply the gradients independently:
    *   $\mu \leftarrow \mu - \eta_\mu \nabla_\mu L_{\text{hard}}$ [S1].
    *   $\alpha \leftarrow \alpha - \eta_\alpha \nabla_\alpha L_{\text{soft}}$ [S1].
    *   $s$ and $q$ remain unchanged [S1].

**Pitfalls:**
*   Applying depth regularization directly to NeRF-style MLPs or un-frozen Gaussian shapes forces the primitive geometry to conform to smooth monocular depth estimates, which conflicts with complex color appearance and causes detail loss [S1].
*   Gaussian radiance fields are more sensitive to small depth errors than NeRFs, which may result in a noisy distribution of primitives and failures in regions with complex textures [S1].

## Subtopics

### [Global-Local Depth Normalization](9179-global-local-depth-normalization.md)
Global-Local Depth Normalization is a depth regularization technique for 3D Gaussian Splatting that prevents scale-invariant losses from overlooking minor depth variations, thereby improving detailed geometry reshaping in texture-rich regions. It sets itself apart from standard scale-invariant losses by combining global scale preservation with local scale amplification, addressing the issue where existing methods align depth maps to a fixed global scale and ignore small local errors. It builds on [Hard and Soft Depth Regularization](9178-hard-and-soft-depth-regularization.md) and differs from siblings [Depth Reinitialization](9233-depth-reinitialization.md), [Position Regularization](11049-position-regularization.md), and [Coherent 3D Gaussian Optimization](14045-coherent-3d-gaussian-optimization.md) by explicitly decoupling absolute scale maintenance from local error amplification during gradient computation.

### [Depth Reinitialization](9233-depth-reinitialization.md)
Depth Reinitialization is a regularization strategy that alleviates 'overlapping' and 'under-reconstruction' artifacts in 3D Gaussian Splatting by leveraging dense depth information to reorganize the spatial distribution of Gaussians. It sets itself apart from sibling methods by rejecting standard alpha-blended depth maps in favor of geometric mid-point depths to generate clean, artifact-free point clouds for reinitialization.

### [Isotropic Regularization](10092-isotropic-regularization.md)
Isotropic Regularization is a geometric constraint used in continuous SLAM-based Gaussian Splatting to prevent the formation of highly elongated Gaussian primitives along the viewing ray direction. Standard differentiable rasterization imposes no constraint on Gaussian scaling along the viewing ray, which causes artifacts and tracking instability in continuous SLAM scenarios where viewpoints are not carefully selected. The method explicitly penalizes scale anisotropy to encourage spherical primitives, distinguishing it from parent strategies that enforce depth consistency or position constraints.

### [Position Regularization](11049-position-regularization.md)
Position Regularization prevents floating artifacts and dramatic geometry shifts in 3D Gaussian Splatting by constraining Gaussian centers to remain close to a reference surface or their initial positions. It operates as a geometric prior constraint, distinct from depth-consistency methods in its parent category [9178-hard-and-soft-depth-regularization.md].

### [Coherent 3D Gaussian Optimization](14045-coherent-3d-gaussian-optimization.md)
Coherent 3D Gaussian Optimization is a regularization strategy for 3D Gaussian Splatting that enforces spatial coherence in Gaussian positions and opacities during training, specifically addressing artifacts in sparse-view novel view synthesis. It sets itself apart from standard 3DGS by replacing independent per-pixel residual updates with a learned implicit decoder that produces smooth, coherent residual fields for depth and opacity, supplemented by multiview total variation and optical flow constraints. This prevents the "semi-transparent" artifacts and detail loss common when optimizing Gaussians against sparse input views.

### [Near-Far Regularization](21604-near-far-regularization.md)
Near-Far Regularization ($R_{nf}$) is a geometric constraint applied during 3D Gaussian Splatting optimization to enforce robust 3D structure reconstruction by ensuring Gaussians aggregate tightly at object surfaces. It differs from sibling methods like [Depth Reinitialization](9233-depth-reinitialization.md) or [Position Regularization](11049-position-regularization.md) by explicitly minimizing the distance between the weighted depths of the nearest and farthest significant Gaussians on each ray, rather than merely moving centers or reinitializing positions.

### Geometric Regularization via Bilateral Filter
Geometric Regularization via Bilateral Filter is a regularization loss that enforces coherent motion by grouping Gaussians in image space using a bilateral filter approach, avoiding the dampening of independent motion caused by spatial KNN [S2]. It sets itself apart from sibling methods by implicitly grouping Gaussians based on color, depth, and spatial distance in image space rather than 3D spatial proximity [S2].

**Steps:**
1.  For a training image $I$ at time $t_I$, sample another time $t'$ [S2].
2.  Compute the 6D screw-axis representation of the transformation between $t_I$ and $t'$ for each Gaussian [S2].
3.  Blend these screw-axis vectors to form an image, similar to blending color [S2].
4.  For each pixel $p$, compute the geometric loss as the weighted sum of squared distances between the screw-axis representations of neighboring pixels $p'$ [S2].

**Formula:**
The geometric loss is:
$$ \mathcal{L}_{\text{geo}} = \sum_{p' \in \mathcal{N}(p)} k_{c,c'} k_{d,d'} k_{p,p'} \|s_p - s_{p'}\|^2 $$
where $k_{c,c'}$ is color similarity, $k_{d,d'}$ is depth similarity, $k_{p,p'}$ is spatial distance weight, and $s_p, s_{p'}$ are screw-axis representations [S2].

**Pitfall:**
Unlike standard bilateral filters, the loss is not divided by the sum of weights because the goal is comparison, not energy conservation [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method adds the cost of rendering two additional depth maps per training step, which is comparable to the standard forward pass of 3D Gaussian Splatting [G]. The gradient computation is linear in the number of pixels and splatted Gaussians [G].
*   **Memory Complexity:** Not given in the sources. Requires storing two additional depth maps per view during training, which is negligible compared to the Gaussian attribute storage [G].
*   **Strengths:** Prevents the blurring and detail loss associated with forcing Gaussian shapes to fit smooth depth [S1]. Balances coarse depth fitting with fine color appearance [S1].
*   **Limitations:** Requires careful tuning of learning rates for positions and opacities [G]. Sensitive to noise in monocular depth estimates [S1].
*   **When to use:** When training 3D Gaussian Splatting with sparse views or monocular depth supervision, especially in texture-rich regions where shape deformation leads to artifacts [S1].
*   **When not to use:** When dense multi-view stereo depth is available, as the explicit depth regularization may be redundant or conflict with geometric consistency from multiple views [G].

## Background
Hard and Soft Depth Regularization was proposed in the context of optimizing sparse-view 3D Gaussian Radiance Fields, specifically in the DNGaussian method [S1]. It addresses the limitation of existing depth regularization strategies for NeRFs, which create geometry conflicts in Gaussian fields by forcing primitive shapes to fit smooth monocular depth [S1]. The method recognizes that the basis of scene geometry lies in the position of Gaussian primitives rather than their shape, and thus freezes shape parameters during depth regularization [S1].

## Sources
[S1] DNGaussian: Optimizing Sparse-View 3D Gaussian Radiance Fields with Global-Local Depth Normalization, https://doi.org/10.1109/cvpr52733.2024.01963, fetched 2026-10-26
[S2] Adaptive Spatio‐Temporal 3D Gaussian Splatting for Scenes with Oscillatory Motion, https://doi.org/10.1111/cgf.70410, fetched 2026-10-26
