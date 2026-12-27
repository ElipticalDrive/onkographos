# Adaptive Spatio-Temporal 3D Gaussian Splatting

Also called: AST-3DGS

## Overview
Adaptive Spatio-Temporal 3D Gaussian Splatting (AST-3DGS) is a method for reconstructing dynamic scenes from monocular video using an explicit representation of 3D Gaussians [S1]. It solves the problem of efficiently capturing spatially variable non-rigid motion (e.g., foliage) while maintaining memory efficiency and fast rendering [S1]. It sets itself apart from static 3D Gaussian Splatting by introducing adaptive spatio-temporal densification and piecewise spline-based motion representation, and from other dynamic methods by using error moments to guide splitting rather than gradient magnitude or fixed thresholds [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A monocular video sequence $\mathcal{I}$ of $N$ calibrated images, each with a unique timestamp $t_I \in [0,1]$ [S1]. Calibration is typically performed using Structure-from-Motion (SfM) [S1].
*   **Output:** A set of 3D Gaussian primitives representing the dynamic scene, including their canonical parameters and temporal deformation data [S1].

**Data Structures:**
Each Gaussian primitive $g$ stores the following parameters:
*   **Canonical Space:** Base center $\mu_g$, base covariance $\Sigma_g$, opacity $o_g$, and per-color-channel spherical harmonics coefficients [S1].
*   **Temporal Data:** A sequence of $n_g$ keyframes $t^i_g$ (where $0 \le i < n_g$) [S1]. For each keyframe, a translation $\Delta\mu^i_g$ and a rotation quaternion $q^i_g$ [S1].
*   **Initialization:** Gaussians are initialized from SfM points with $n_g=1$ keyframe, where $t^0_g = 0$ [S1].

**Motion Representation:**
The position and covariance of a Gaussian at time $t$ are derived from the canonical space by applying displacements [S1]:
$$ \mu_g(t) = \mu_g + \Delta\mu_g(t) $$
$$ \Sigma_g(t) = R_g(t)\Sigma_g R_g^T(t) $$
where $R_g(t)$ is the rotation matrix corresponding to $q_g(t)$ [S1].

The translation $\Delta\mu_g(t)$ is computed using linear interpolation (lerp) between keyframe translations:
$$ \Delta\mu_g(t) = \begin{cases} \Delta\mu_g^0, & t < t_g^0 \\ \operatorname{lerp}\left(\Delta\mu_g^i, \Delta\mu_g^{i+1}, \frac{t-t_g^i}{t_g^{i+1}-t_g^i}\right), & \exists i: t_g^i \le t < t_g^{i+1} \\ \Delta\mu_g^{n_g}, & t > t_g^{n_g} \end{cases} $$
The rotation $q_g(t)$ is computed similarly using spherical linear interpolation (slerp) [S1].

**Rendering:**
For a view $I$, the Gaussian is transformed to viewspace [S1]. The covariance is projected using the affine approximation of perspective projection [S1]:
$$ \Sigma'_{g,I} = A_{g,I}\Sigma_g A_{g,I}^T $$
$$ A_{g,I} = J_{g,I}W_I R_g(t_I) $$
where $W_I$ is the camera rotation matrix and $J_{g,I}$ is the Jacobian of the perspective projection at the Gaussian's center [S1].

**Optimization and Loss:**
The total loss function is:
$$ \mathcal{L} = \mathcal{L}_{\text{photo}} + \lambda_{\text{geo}} \mathcal{L}_{\text{geo}} + \lambda_{\text{vel}} \mathcal{L}_{\text{vel}} $$
where $\mathcal{L}_{\text{photo}}$ is the photometric reconstruction loss, $\mathcal{L}_{\text{geo}}$ is the geometric loss, and $\mathcal{L}_{\text{vel}}$ is the total velocity distortion loss averaged over all pixels of an image [S1]. The weights are $\lambda_{\text{geo}} = \lambda_{\text{vel}} = 15$ [S1].

**Adaptive Spatio-Temporal Densification:**
Densification is guided by error moments rather than gradients [S1].

1.  **Error Distribution:** For each pixel $p$ in image $I$, compute the pixel error $e_p$ using L1 loss (not total photometric loss) [S1]. Distribute this error to Gaussian $g$ using the weight $w_{g,p} = a_{g,p}T_{g,p}$ (where $a_{g,p}$ is opacity and $T_{g,p}$ is transmittance):
    $$ e_{g,p} = e_p w_{g,p} $$
    The error for Gaussian $g$ in view $I$ is $e_{g,I} = \sum_{p \in I} e_{g,p}$ and the weight is $w_{g,I} = \sum_{p \in I} w_{g,p}$ [S1].
    The final Gaussian error $e_g$ is the weighted average over all relevant views $\mathcal{I}$:
    $$ e_g = \frac{\sum_{I \in \mathcal{I}} e_{g,I} w_{g,I}}{\sum_{I \in \mathcal{I}} w_{g,I}} $$
    This approach incorporates occlusion information and avoids redundant densification from outlier view errors, unlike methods that take the maximum error over views [S1].

2.  **Error Moments:** Compute the 2D first moment $\mathbf{r}_{g,I}$ (center) and second moment $\mathbf{S}_{g,I}$ (spread) of the projected error distribution for each view [S1]:
    $$ \mathbf{r}_{g,I} = \frac{\sum_{p \in I} \mathbf{r}_p e_{g,p}}{e_{g,I}} $$
    $$ \mathbf{S}_{g,I} = \frac{\sum_{p \in I} \mathbf{r}_p \mathbf{r}_p^T e_{g,p}}{e_{g,I}} - \mathbf{r}_{g,I}\mathbf{r}_{g,I}^T $$
    These moments are combined across views to form 3D moments $\mathbf{r}_g$ and $\mathbf{S}_g$ [S1]. The centered second moment is $\mathbf{S}_g^c = \mathbf{S}_g - \mathbf{r}_g \mathbf{r}_g^T$ [S1].

3.  **Clamping:** The computed moments are clamped based on the shape of the Gaussian to make the process more robust [S1].

4.  **Spatial Splitting:** If $e_g > \tau_{\text{space}}$, the Gaussian is split into two using a plane passing through its center [S1]. The plane's normal is determined by the error moments, not the Gaussian's longest axis:
    $$ \mathbf{n} = \frac{(\mathbf{S}_g^c)^{-1} \mathbf{r}_g}{\left\| (\mathbf{S}_g^c)^{-1} \mathbf{r}_g \right\|} $$
    This orientation better separates regions of high error compared to methods using the Gaussian's longest axis [S1].

5.  **Temporal Densification:** New keyframes are added to existing Gaussians to capture motion more accurately [S1]. This is performed by analyzing the motion and adding keyframes where necessary, rather than optimizing keyframe times [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import copy

def lerp(a, b, t):
    return a + t * (b - a)

def slerp(q1, q2, t):
    dot = sum(a * b for a, b in zip(q1, q2))
    if dot < 0:
        q2 = [-x for x in q2]
        dot = -dot
    if dot > 0.9995:
        return [q1[i] + t * (q2[i] - q1[i]) for i in range(4)]
    theta = math.acos(dot)
    s1 = math.sin((1 - t) * theta) / math.sin(theta)
    s2 = math.sin(t * theta) / math.sin(theta)
    return [q1[i] * s1 + q2[i] * s2 for i in range(4)]

def outer_product(v1, v2):
    return [[v1[i] * v2[j] for j in range(len(v2))] for i in range(len(v1))]

def is_inside_bounding_box(pixel, gaussian):
    return (pixel.x >= gaussian.min_x and pixel.x <= gaussian.max_x and
            pixel.y >= gaussian.min_y and pixel.y <= gaussian.max_y)

def inverse_2x2(M):
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return [[M[1][1]/det, -M[0][1]/det], [-M[1][0]/det, M[0][0]/det]]

def matrix_vector_multiply(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]

def compute_gaussian_error(gaussians, images):
    for g in gaussians:
        total_weighted_error = 0.0
        total_weight = 0.0
        r_g = [0.0, 0.0]
        S_g = [[0.0, 0.0], [0.0, 0.0]]

        for I in images:
            e_g_I = 0.0
            w_g_I = 0.0
            r_g_I = [0.0, 0.0]
            S_g_I = [[0.0, 0.0], [0.0, 0.0]]

            for p in I.pixels:
                if not is_inside_bounding_box(p, g):
                    continue
                w_g_p = g.opacity * p.transmittance
                e_g_p = abs(p.rendered_color - p.input_color) * w_g_p
                e_g_I += e_g_p
                w_g_I += w_g_p
                r_p = [p.x, p.y]

                r_g_I[0] += r_p[0] * e_g_p
                r_g_I[1] += r_p[1] * e_g_p
                S_g_I[0][0] += r_p[0] * r_p[0] * e_g_p
                S_g_I[0][1] += r_p[0] * r_p[1] * e_g_p
                S_g_I[1][0] += r_p[1] * r_p[0] * e_g_p
                S_g_I[1][1] += r_p[1] * r_p[1] * e_g_p

            if e_g_I > 1e-8:
                r_g_I[0] /= e_g_I
                r_g_I[1] /= e_g_I
                S_g_I[0][0] = S_g_I[0][0] / e_g_I - r_g_I[0] ** 2
                S_g_I[0][1] = S_g_I[0][1] / e_g_I - r_g_I[0] * r_g_I[1]
                S_g_I[1][0] = S_g_I[1][0] / e_g_I - r_g_I[1] * r_g_I[0]
                S_g_I[1][1] = S_g_I[1][1] / e_g_I - r_g_I[1] ** 2

            total_weighted_error += e_g_I * w_g_I
            total_weight += w_g_I
            r_g[0] += r_g_I[0] * w_g_I
            r_g[1] += r_g_I[1] * w_g_I
            S_g[0][0] += S_g_I[0][0] * w_g_I
            S_g[0][1] += S_g_I[0][1] * w_g_I
            S_g[1][0] += S_g_I[1][0] * w_g_I
            S_g[1][1] += S_g_I[1][1] * w_g_I

        if total_weight > 0:
            g.error = total_weighted_error / total_weight
            r_g[0] /= total_weight
            r_g[1] /= total_weight
            S_g[0][0] /= total_weight
            S_g[0][1] /= total_weight
            S_g[1][0] /= total_weight
            S_g[1][1] /= total_weight
            # Clamp moments based on Gaussian shape [S1]
            g.r = r_g
            g.S = S_g
            g.S_c = [[S_g[i][j] - r_g[i] * r_g[j] for j in range(2)] for i in range(2)]

def split_gaussian(gaussian, threshold):
    if gaussian.error > threshold:
        inv_S_c = inverse_2x2(gaussian.S_c)
        n = matrix_vector_multiply(inv_S_c, gaussian.r)
        norm = math.sqrt(sum(x**2 for x in n))
        n = [x / norm for x in n]
        # Split Gaussian using plane through center with normal n [S1]
        # Place new Gaussians on either side to minimize difference with original [S1]
        g1 = copy.deepcopy(gaussian)
        g2 = copy.deepcopy(gaussian)
        # Adjust centers and covariances based on plane projection [S1]
        return [g1, g2]
    return None

def interpolate_motion(gaussian, time_t):
    keyframes = gaussian.keyframes
    if time_t <= keyframes[0].t:
        return keyframes[0].delta_mu, keyframes[0].q
    if time_t >= keyframes[-1].t:
        return keyframes[-1].delta_mu, keyframes[-1].q

    i = find_interval(keyframes, time_t)
    t_i = keyframes[i].t
    t_i1 = keyframes[i+1].t
    alpha = (time_t - t_i) / (t_i1 - t_i)
    delta_mu = lerp(keyframes[i].delta_mu, keyframes[i+1].delta_mu, alpha)
    q = slerp(keyframes[i].q, keyframes[i+1].q, alpha)
    return delta_mu, q

def find_interval(keyframes, time_t):
    for i in range(len(keyframes) - 1):
        if keyframes[i].t <= time_t < keyframes[i+1].t:
            return i
    return len(keyframes) - 2
```

## Subtopics

### [Gaussian Frosting Layer Creation](12579-gaussian-frosting-layer-creation.md)
Gaussian Frosting Layer Creation defines a volumetric layer around a base surface mesh extracted from 3D Gaussian Splatting to represent fuzzy or translucent materials (e.g., hair, grass) that standard surface extraction misses.

### [Dual-Domain Deformation Model](12804-dual-domain-deformation-model.md)
The Dual-Domain Deformation Model (DDDM) represents temporal dynamics of 3D Gaussian particles by explicitly fitting attribute residuals to time-dependent curves, eliminating per-frame models or implicit neural fields. It sets itself apart from siblings like [KNN Rigid Loss](12815-knn-rigid-loss.md) by focusing on parametric fitting of individual Gaussian attributes rather than spatial consistency constraints, and from [Adaptive Spatio-Temporal 3D Gaussian Splatting](9535-adaptive-spatio-temporal-3d-gaussian-splatting.md) by introducing a specific dual-domain fitting strategy for attribute deformation.

### [Multi-View Constraint](14458-multi-view-constraint.md)
Multi-View Constraint is a regularization technique that enforces color consistency between reference and neighborhood views using patch matching and homography warping to improve geometry reconstruction in textureless regions where standard 3D Gaussian Splatting (3DGS) struggles.

### [Rendering-Guided Regularization for SLAM](15093-rendering-guided-regularization-for-slam.md)
This method introduces a regularization term to the mapping loss in 3D Gaussian Splatting SLAM to prevent the model from "forgetting" previously observed geometry when optimizing for the current frame. Unlike original 3D Gaussian Splatting which requires queuing all frames for random selection, this approach allows the use of a small keyframe buffer, making it suitable for online continual mapping.

### [Ambiguous Gaussians Removal](19220-ambiguous-gaussians-removal.md)
Ambiguous Gaussians Removal is a post-processing strategy within SA3D-GS designed to eliminate 3D Gaussians located at the borders of two objects that share similar colors, such as reflective metal surfaces. It addresses the artifact generation inherent in 3D Gaussian Splatting (3D-GS), where the RGB-fitting optimization goal causes the model to merge adjacent objects with similar colors into a single or few Gaussians. Unlike sibling methods that rely on complex segmentation decoders, this method acts as a lightweight supplementary phase that bypasses SAM decoders, cross-view self-prompting, and IoU computations to achieve negligible additional time cost.

### [Normal Supervision and Reconstruction](19339-normal-supervision-and-reconstruction.md)
This family of methods addresses the geometric ambiguity and noisy surface normals inherent in standard 3D Gaussian Splatting (3DGS), which lacks explicit geometric constraints and often produces "floating" artifacts or imprecise meshes. By incorporating normal supervision—derived from SDF gradients, monocular priors, or photometric stereo models—these methods enforce surface-aligned geometry, enabling high-quality mesh extraction and robust reconstruction in textureless or challenging regions.

### Dynamic Gaussian Deformation with Local Linearity
Uses an MLP that takes time $t$ and canonical 3D position $\mathbf{x}_k$ as input to output position offsets $\delta\mathbf{x}_k$ [S2]. Gaussians are deformed from a canonical space [S2]. Deformations are computed only for integer time steps, and local linearity at intermediate fractional time steps is ensured by linearly interpolating positions from the two nearest integer timesteps: $\mathbf{x}_j = (i_2 - j)\mathbf{x}_{i_1} + (j - i_1)\mathbf{x}_{i_2}$ [S2].

### Regularized Optimization for Continuous Mapping
An optimization technique adding a regularization term to prevent Gaussian parameters from overfitting to the latest frame, which causes degradation of reconstruction quality for previously visited areas (the 'forgetting' problem) [S3]. Unlike prior work which maintains a keyframe buffer and optimizes selected previous frames together with the current frame (leading to longer processing times), this method adds a regularization term to avoid optimizing multiple frames, suitable for online continual mapping [S3].

### 3DGSR Training Objective and Loss Function
The training objective is $L = L_c + \alpha_1 L_{vd} + \alpha_2 L_{vn} + \alpha_3 L_a + \alpha_4 L_{eik}$, where $L_c$ is color loss, $L_{vd}$ is volumetric depth loss, $L_{vn}$ is volumetric normal loss, $L_a$ is alignment loss, and $L_{eik}$ is the Eikonal loss [S4]. The Eikonal loss is $L_{eik} = \mathbb{E}_x [\|\nabla f - 1\|_2^2]$, penalizing deviation of the SDF gradient magnitude from unit length [S4]. Parameters: $\alpha_1 = 1.0$, $\alpha_3 = 0.0001$, total iterations 30,000, hardware NVIDIA RTX 3090 [S4].

### Volumetric Depth and Normal Rendering for Implicit Surface Supervision
Accumulates depth and normal values along a cast ray to provide dense supervision for the implicit SDF field, eliminating floating artifacts in free space [S4]. The volumetric depth loss is $L_{vd} = \sum_{\mathbf{r} \in R} \|D(\mathbf{r}) - \tilde{D}(\mathbf{r})\|_2^2$ and normal loss is $L_{vn} = \sum_{\mathbf{r} \in R} \|N(\mathbf{r}) - \tilde{N}(\mathbf{r})\|_1 + \|1 - N(\mathbf{r}) \cdot \tilde{N}(\mathbf{r})\|_1$ [S4]. $N=1024$ rays are sampled per step [S4]. This removes noisy SDF distributions with negative values floating in free space [S4].

## Operating characteristics
*   **Time and Memory Complexity:** The method maintains memory efficiency through adaptive spatio-temporal densification [S1]. It allows for fast optimization and rendering [S1].
*   **Measured Performance:** Evaluated on the AmbientGaussians dataset [S1]. Evaluation metrics include PSNR, SSIM, LPIPS, and VMAF [S1].
*   **Hardware:** Experiments conducted on NVIDIA A100 GPU with 40GB VRAM [S1].
*   **Strengths:** Memory efficient, fast optimization and rendering, handles large scenes with complex visibility better than 4D-GS densification threshold tuning [S1]. Uses weighted average error to incorporate occlusion and avoid redundant densification [S1].
*   **Limitations:** Requires calibrated images (SfM) [S1].

## Background
AST-3DGS was introduced to enable the reconstruction of dynamic scenes from monocular video using an explicit representation [S1]. It addresses the impracticality of previous methods that required manual clicking on dynamic elements for segmentation [S1]. The method builds on 3D Gaussian Splatting [KKLD23] and Structure-from-Motion [SF16] [S1]. It draws inspiration from VET [FRF*23] and NeAT [RWL*22] for error distribution, and uses splitting algorithms from [FCC*24] [S1].

## Sources
[S1] Adaptive Spatio‐Temporal 3D Gaussian Splatting for Scenes with Oscillatory Motion, https://doi.org/10.1111/cgf.70410, fetched 2026-10-26
[S2] Time of the Flight of the Gaussians: Optimizing Depth Indirectly in Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52734.2025.01958, fetched 2026-10-26
[S3] High-Fidelity SLAM Using Gaussian Splatting with Rendering-Guided Densification and Regularized Optimization, https://core.ac.uk/download/685139838.pdf, fetched 2026-10-31
[S4] 3DGSR: Implicit Surface Reconstruction with 3D Gaussian Splatting, https://doi.org/10.1145/3687952, fetched 2026-10-26
