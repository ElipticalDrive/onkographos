# Differentiable Rendering
## Overview
Differentiable rendering in the context of splatting refers to rendering pipelines where the image synthesis process is formulated as a differentiable function of scene parameters (such as primitive positions, covariances, colors, and opacities) and camera parameters, enabling gradient-based optimization via backpropagation [S2][S5, unofficial]. It solves the problem of training explicit volumetric or point-based representations (like 3D Gaussians) directly from 2D image observations by propagating photometric losses from the rendered image back to the 3D primitives [S2][S5, unofficial]. Unlike standard rendering which produces a static image, differentiable splatting allows for the optimization of per-view features and depth to correct reconstruction errors, distinguishing it from fixed-geometry methods [S2]. It sets itself apart from neural radiance fields (NeRFs) by maintaining explicit geometric primitives that are rasterized, offering a balance between the stability of explicit geometry and the flexibility of neural optimization [S2].

## How it works
The method varies by specific implementation (e.g., bi-directional EWA, Fourier primitives, or hardware-aligned mobile splatting), but the core mechanism involves projecting 3D primitives to 2D, compositing them, and computing gradients [S2][S4][S5, unofficial].

### Inputs and Outputs
*   **Inputs:** A set of 3D primitives (e.g., Gaussians defined by mean $\mu$, covariance $\Sigma$, color $c$, opacity $\alpha$), camera parameters (view/projection matrices), and input images for supervision [G].
*   **Outputs:** A rendered image and the gradients of the loss with respect to the primitive parameters and camera poses [G].

### Data Structures
*   **Primitive Buffer:** Stores attributes for each primitive $k$: position $\mathbf{p}_k$, covariance matrix $\mathbf{\Sigma}_k$ (or eigenvalues/vectors), color $\mathbf{c}_k$, and opacity $\alpha_k$ [S2][S5, unofficial].
*   **Splat Buffer:** For each pixel, stores a list of overlapping splats, sorted by depth, containing projected attributes (2D covariance, color, opacity) [S2].
*   **Compositing State:** In hardware-aligned implementations, a state tuple $S = (\text{id}, C_{\text{in}}, \alpha)$ is maintained to track intermediate blending results without full cache maintenance [S5, unofficial].

### Numbered Steps

1.  **Camera Selection:** Select a subset of input views $V_{\text{sel}}$ to reproject into the novel view space. This is often done using the K-Maximum coverage algorithm to maximize pixel coverage [S2].
2.  **Reprojection and Splatting:**
    *   Transform 3D primitives to screen space [G].
    *   For **Bi-directional EWA** [S2]: Compute the 2D covariance of the projected Gaussian by applying the inverse Jacobian of the transformation from input view to 3D, followed by the forward Jacobian from 3D to the novel view. This yields an anisotropic 2D Gaussian $G$ for each pixel [S2].
    *   For **Fourier Primitives** [S4]: For each pixel $j$ with polar coordinates $(\rho_j, \theta_j)$ in the tangent plane of primitive $i$, compute the signed distance to the boundary:
        $$ \varphi_j = \rho_j - r_i(\theta_j) $$
        Discard points with $\varphi_j \ge 0$. Compute per-pixel opacity:
        $$ \alpha_{i,j} = o_i \cdot \max\left(0, \frac{r_i(\theta_j) - \rho_j}{r_i(\theta_j)}\right)^{\sigma_i} $$
    *   For **Standard EWA** [S2]: Limit the support of $G$ by stopping if accumulated alpha reaches one grayscale level or if spatial decay exceeds cutoff. Remove top 3% outliers with highest variance, choose highest remaining variance $\sigma_{\max}$, and define cutoff radius $r = \lfloor 3 \sigma_{\max} \rfloor$ [S2]. Maintain at most $k_d = 150$ front-most splat contributions per pixel [S2].
3.  **Probabilistic Depth Testing:** Resolve depth conflicts between overlapping splats from different input views using a probabilistic depth test based on the distribution of depths from each reprojected view [S2].
4.  **Alpha Blending (Compositing):** Accumulate colors via front-to-back compositing [S2]. For a novel-view pixel $v$, let $N_n$ be the depth-ordered set of splats from input view $n$ overlapping $v$ [S2]. The color $c_n$ is:
    $$ c_n = \sum_{i \in N_n} c_{n,i} \alpha_{n,i} \prod_{j=1}^{i-1} (1 - \alpha_{n,j}) $$
    where $c_{n,i}$ and $\alpha_{n,i}$ are the color and opacity of the $i$-th splat [S2].
5.  **Backpropagation (Gradient Computation):** Compute gradients of the loss with respect to primitive parameters [G].
    *   Gradient of color $c_n$ with respect to color attribute $c_{n,i}$:
        $$ \frac{\partial c_n}{\partial c_{n,i}} = \alpha_{n,i} \prod_{j=1}^{i-1} (1 - \alpha_{n,j}) $$
    *   Gradient of color $c_n$ with respect to opacity $\alpha_{n,i}$:
        $$ \frac{\partial c_n}{\partial \alpha_{n,i}} = c_{n,i} \prod_{j=1}^{i-1} (1 - \alpha_{n,j}) - \sum_{l=i+1}^{|N_n|} c_{n,l} \alpha_{n,l} \prod_{j=1}^{l-1} (1 - \alpha_{n,j}) $$
    *   For **Hardware-Aligned Splatting** [S5, unofficial]: Unroll alpha-compositing with state $S$, replay valid interactions, reset only valid-entry counters, and map gradients to canonical parameters ($\mu, \Sigma, c, \alpha$) using index-mapped gradient scattering.
    *   For **Fourier Primitives** [S4]: Use a straight-through estimator (STE) to decouple forward and backward passes, as the hard clamp in the forward pass creates a zero-gradient region outside the boundary.

### Parameters
*   **Uncertainty $U$:** A multiplicative factor on the covariance matrix of $G$ to model reprojection error, initialized to $0.5$ [S2].
*   **Cutoff Radius:** $r = \lfloor 3 \sigma_{\max} \rfloor$ [S2].
*   **Max Splats per Pixel:** $k_d = 150$ [S2].
*   **Gamma Correction:** $\gamma = 1/2.2$ is often applied by design in some pipelines (e.g., ADOP) [S1].

### Edge Cases and Pitfalls
*   **Holes in Point Clouds:** If holes occur during point-cloud generation, the rendered result shows vacancies because the method relies on dense reconstruction [S1].
*   **Local Optima:** Training can be unstable if the optimizer gets stuck in local optima, resulting in imperfect color [S1].
*   **Inaccurate Geometry:** When reprojecting from views with inaccurate geometry, it is difficult to determine which view contains correct information [S2].
*   **Gradient Vanishing:** In Fourier splatting, the hard clamp at the boundary causes gradients to vanish outside the primitive, leading to shape inflation during optimization [S4].
*   **Mobile Memory Constraints:** Standard differentiable splatting requires readback and full-cache maintenance, which is prohibitively expensive on mobile GPUs [S5, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Primitive:
    def __init__(self, mu, cov, color, alpha, depth):
        self.mu = mu          # 3D mean position
        self.cov = cov        # 3D covariance matrix (3x3)
        self.color = color    # RGB
        self.alpha = alpha    # Opacity
        self.depth = depth    # Depth for sorting

class Splat:
    def __init__(self, pixel, alpha, color, depth, cov_2d):
        self.pixel = pixel    # (x, y)
        self.alpha = alpha
        self.color = color
        self.depth = depth
        self.cov_2d = cov_2d  # 2D covariance matrix (2x2)

def project_to_screen(prim, jac_inv, jac_fwd):
    # Computes 2D covariance G using inverse Jacobian from input view to 3D,
    # then forward Jacobian from 3D to novel view [S2].
    # G_2d = J_fwd @ (J_inv @ Sigma_3d @ J_inv^T) @ J_fwd^T
    temp = [[0.0, 0.0], [0.0, 0.0]]
    for r in range(2):
        for c in range(2):
            for k in range(2):
                temp[r][c] += jac_inv[r][k] * prim.cov[k][c]
    G_2d = [[0.0, 0.0], [0.0, 0.0]]
    for r in range(2):
        for c in range(2):
            for k in range(2):
                G_2d[r][c] += jac_fwd[r][k] * temp[k][c]
    return G_2d

def compute_opacity_gaussian(G_2d, pixel, center):
    dx = pixel[0] - center[0]
    dy = pixel[1] - center[1]
    # Quadratic form for anisotropic Gaussian
    inv_det = G_2d[0][0] * G_2d[1][1] - G_2d[0][1] * G_2d[1][0]
    if inv_det <= 1e-6:
        return 0.0
    inv_cov = [[G_2d[1][1]/inv_det, -G_2d[0][1]/inv_det],
               [-G_2d[1][0]/inv_det, G_2d[0][0]/inv_det]]
    dist_sq = dx * (inv_cov[0][0]*dx + inv_cov[0][1]*dy) + dy * (inv_cov[1][0]*dx + inv_cov[1][1]*dy)
    return math.exp(-0.5 * dist_sq)

def differentiable_splat_forward(primitives, views, target_view):
    # 1. Camera Selection: K-Maximum coverage algorithm [S2]
    # Note: Algorithm details not provided in sources; placeholder for greedy coverage selection.
    selected_views = views[:3] 
    
    # 2. Reprojection and Splatting
    splat_list = []
    # Remove outliers (top 3% highest variance) and find sigma_max [S2]
    variances = [prim.cov[0][0] + prim.cov[1][1] for prim in primitives]
    variances.sort(reverse=True)
    cutoff_idx = max(1, int(len(variances) * 0.03))
    sigma_max = variances[cutoff_idx] if len(variances) > cutoff_idx else variances[0]
    cutoff_r = math.floor(3 * sigma_max)
    
    for view in selected_views:
        for prim in view.primitives:
            G_2d = project_to_screen(prim, view.jac_inv, view.jac_fwd)
            # Limit support based on cutoff radius [S2]
            if math.sqrt(G_2d[0][0]) > cutoff_r:
                continue
            for px in range(target_view.width):
                for py in range(target_view.height):
                    alpha = compute_opacity_gaussian(G_2d, (px, py), prim.mu[:2])
                    if alpha > 1e-4:
                        splat_list.append(Splat((px, py), alpha, prim.color, prim.depth, G_2d))
                        
    # 3. Sort splats by depth and limit to k_d = 150 per pixel [S2]
    splat_list.sort(key=lambda s: s.depth)
    pixel_splats = {}
    for s in splat_list:
        key = s.pixel
        if key not in pixel_splats:
            pixel_splats[key] = []
        if len(pixel_splats[key]) < 150:
            pixel_splats[key].append(s)
            
    # 4. Compositing (Front-to-Back Alpha Blending) [S2]
    image = [[0.0, 0.0, 0.0] for _ in range(target_view.width * target_view.height)]
    transmittance = [1.0] * (target_view.width * target_view.height)
    alpha_accum = [0.0] * (target_view.width * target_view.height)
    
    for s in splat_list:
        idx = s.pixel[1] * target_view.width + s.pixel[0]
        if alpha_accum[idx] >= 1.0: # Stop if accumulated alpha reaches one grayscale level [S2]
            continue
        T = transmittance[idx]
        for c in range(3):
            image[idx][c] += s.color[c] * s.alpha * T
        transmittance[idx] *= (1.0 - s.alpha)
        alpha_accum[idx] += s.alpha
        
    return image, pixel_splats

def differentiable_splat_backward(loss_grad, image, pixel_splats, primitives):
    # Compute gradients for alpha blending [S2]
    # dC_n/dC_{n,i} = alpha_{n,i} * prod(1 - alpha_{n,j})
    # dC_n/dAlpha_{n,i} = C_{n,i} * prod(1 - alpha_{n,j}) - sum_{l=i+1}^{|N_n|} C_{n,l} alpha_{n,l} prod(1 - alpha_{n,j})
    for pixel, splats in pixel_splats.items():
        idx = pixel[1] * target_view.width + pixel[0]
        prod_term = 1.0
        sum_term = 0.0
        for i, s in enumerate(splats):
            # Gradient w.r.t color
            dC_dC_i = s.alpha * prod_term
            # Gradient w.r.t opacity
            dC_dAlpha_i = s.color[0] * prod_term - sum_term # Simplified for one channel
            # Apply gradients to primitives (simplified update)
            s.primitive.color = [c - lr * dC_dC_i for c in s.primitive.color]
            s.primitive.alpha -= lr * dC_dAlpha_i
            prod_term *= (1.0 - s.alpha)
            sum_term += s.color[0] * s.alpha * prod_term
    return primitives
```

## Subtopics

### [Differentiable Forward Warping with Average Splatting](8921-differentiable-forward-warping-with-average-splatting.md)
Synthesizes dynamic scenes by warping a canonical volumetric representation from a reference time step to a target time step using estimated deformation flows. It solves the "many-to-one" mapping issue (e.g., when an object shrinks) by fusing contributions using a weighted average via a trilinear kernel. Unlike standard forward warping which may leave holes in expansion cases, this method addresses density accumulation conflicts, often paired with an inpaint network.

### [Learning and Training Methods](9068-learning-and-training-methods.md)
Encompasses optimization strategies to train differentiable volume rendering systems (like 3D Gaussian Splatting) from image data [G]. It solves the problem of converging scene representations by propagating gradients from photometric and perceptual losses back through the differentiable rasterizer [G]. It distinguishes itself by covering diverse constraints such as pose-free initialization, multi-view neural fusion, and model-size control [G].

### [Differentiable Robot Rendering (Dr. Robot)](15698-differentiable-robot-rendering-dr-robot.md)
Models a robot's visual appearance as a differentiable function of its control parameters (pose) for gradient-based robotic control. It integrates kinematics-aware deformation with 3D Gaussian Splatting, using Linear Blend Skinning (LBS) as a geometric prior, which is effective for robots with long arms and many chained joints where pure neural deformation is infeasible.

### SeqAffordSplat
Performs sequential affordance reasoning on the 3DGS representation, where rendered feature fields encode interaction probabilities over time [S3, unofficial].

### Differentiable Rendering (Forward Pass)
Specifically for Fourier primitives, this forward pass computes signed distance to boundary $\varphi_j = \rho_j - r_i(\theta_j)$ and opacity $\alpha_{i,j} = o_i \cdot \max(0, \frac{r_i(\theta_j) - \rho_j}{r_i(\theta_j)})^{\sigma_i}$, discarding points outside the primitive [S4].

### Hardware-Aligned Splatting
A mobile-native differentiable renderer that unrolls alpha-compositing, replays valid interactions, and scatters gradients to canonical parameters while matching numerical reference precision within mobile memory bounds [S5, unofficial]. It differs from standard 3DGS by avoiding readback and full-cache maintenance [S5, unofficial].

### Composition with 4D Gaussians
A technique to perform editing in 4D Gaussians by predicting deformed 3D Gaussians in the same space, projected to viewpoints via differential rendering [S6]. A pitfall is the need for a more compact algorithm to handle urban-scale reconstruction due to heavy querying of Gaussian deformation fields [S6].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Bi-directional EWA splatting outperforms previous methods in quality and speed in most tested scenes [S2]. Fourier splatting uses generalized Fourier encoded primitives [S4].
*   **Strengths:** Explicit geometry allows for easy editing and integration with standard graphics pipelines [S2]. Per-view optimization corrects reconstruction errors [S2].
*   **Limitations:** Sensitive to initial reconstruction quality (holes lead to vacancies) [S1]. Training can be unstable [S1]. Mobile deployment requires specialized hardware-aligned operators [S5, unofficial].

## Background
Differentiable rendering has evolved from neural radiance fields (NeRFs) to explicit point-based and Gaussian splatting methods [S2][S6]. Early work by Yifan et al. [YSW* 19] introduced forward EWA point splatting in a differentiable pipeline [S2]. Kopanas et al. extended this to bi-directional EWA splatting, allowing per-view optimization [S2]. ADOP (Approximate Differentiable One-Pixel Point Rendering) used dense point clouds for novel view synthesis [S1]. Recent developments include Fourier Splatting for generalized primitives [S4], hardware-aligned splatting for mobile devices [S5, unofficial], and 4D Gaussian Splatting for dynamic scenes [S6].

## Sources
[S1] HDR-Plenoxels: Self-Calibrating High Dynamic Range Radiance Fields, https://doi.org/10.1007/978-3-031-19824-3_23, fetched 2026-10-26
[S2] Point-Based Neural Rendering with Per-View Optimization, https://www.youtube.com/watch?v=TupOewenSAk, fetched 2026-10-31
[S3] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S4] Fourier Splatting: Generalized Fourier encoded primitives for scalable radiance fields, https://doi.org/10.48550/arXiv.2603.19834, fetched 2026-10-30
[S5] PocketGS: High-Fidelity On-Device Training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2601.17354, fetched 2026-10-26 (unofficial)
[S6] 4D Gaussian Splatting for Real-Time Dynamic Scene Rendering, https://doi.org/10.1109/cvpr52733.2024.01920, fetched 2026-10-26
