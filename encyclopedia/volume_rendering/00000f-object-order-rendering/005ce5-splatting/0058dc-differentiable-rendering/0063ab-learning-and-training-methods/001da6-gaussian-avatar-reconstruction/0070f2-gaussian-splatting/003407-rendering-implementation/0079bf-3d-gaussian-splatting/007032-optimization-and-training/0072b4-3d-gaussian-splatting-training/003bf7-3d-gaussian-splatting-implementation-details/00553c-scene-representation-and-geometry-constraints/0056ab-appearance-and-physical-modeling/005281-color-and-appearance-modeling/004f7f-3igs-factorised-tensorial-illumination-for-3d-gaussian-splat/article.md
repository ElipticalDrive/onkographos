# 3iGS (Factorised Tensorial Illumination for 3D Gaussian Splatting)
## Overview
3iGS enhances 3D Gaussian Splatting (3DGS) by modeling outgoing radiance as a function of a continuous local illumination field and individual Gaussian BRDF attributes, rather than optimizing outgoing radiance in isolation [S1]. It solves the problem of inaccurate specular view-dependent effects in reflective scenes by decoupling diffuse color from view-dependent specular highlights, which are computed via a neural network conditioned on the local lighting [S1]. Unlike vanilla 3DGS, which uses fixed spherical harmonics for view-dependent color lacking physical interpretability, 3iGS provides a physically grounded representation by explicitly modeling the incident illumination field and material properties [S1].
## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of 3D Gaussians initialized from SfM points or random initialization, each with mean $\mu_i$, opacity $\alpha_i$, anisotropic covariance $\Sigma_i$, and initial appearance features [S1].
*   **Outputs:** A rendered image $\hat{\mathbf{C}}$ for a given camera view, and optimized parameters for the scene representation [S1].

**Data Structures:**
1.  **3D Gaussian Attributes:**
    *   $\mu_i \in \mathbb{R}^3$: Mean coordinates [S1].
    *   $\alpha_i \in \mathbb{R}$: Opacity [S1].
    *   $S_i \in \mathbb{R}^3$: Scaling vector (diagonal of scaling matrix) [S1].
    *   $R_i \in \mathbb{R}^{3 \times 3}$: Rotation matrix (unit quaternion) [S1].
    *   $\mathbf{c}_{d,i} \in \mathbb{R}^3$: Diffuse color (constant) [S1].
    *   $\rho_i$: BRDF features, implemented by repurposing the 16×3 SH coefficients from base 3DGS as BRDF feature channels, plus 4 additional parameters for base color and roughness used for Integrated Directional Encoding (IDE) [S1].
2.  **Factorised Tensorial Illumination Grid ($\mathcal{G}_l$):**
    *   A 3D grid of resolution $150^3$ voxels (coarse resolution) [S1].
    *   Represented using Vector-Matrix (VM) factorisation to reduce memory footprint, using 87.5% less voxels than TensoRF on synthetic datasets [S1].
    *   Parameters: Feature tensors $\mathbf{A}_{L,r}^X, \mathbf{A}_{L,r}^Y, \mathbf{A}_{L,r}^Z$ and feature vectors $\mathbf{b}_{3r-2}, \mathbf{b}_{3r-1}, \mathbf{b}_{3r}$ for rank $R_L$ [S1].

**Numbered Steps:**

1.  **Covariance Transformation:**
    For each Gaussian $i$, compute the 3D covariance matrix $\Sigma_i$ from the learned scaling $S_i$ and rotation $R_i$:
    $$ \mathbf{\Sigma}_i = \mathbf{R}_i \mathbf{S}_i \mathbf{S}_i^T \mathbf{R}_i^T $$
    Transform $\Sigma_i$ to 2D screen space for rasterization using the viewing transformation $W$ and the affine approximation of the projective transformation $J$:
    $$ \mathbf{\Sigma}'_i = \mathbf{J} \mathbf{W} \mathbf{\Sigma}_i \mathbf{W}^T \mathbf{J}^T $$
    [S1]

2.  **Illumination Query:**
    For each Gaussian $i$, query the continuous local illumination field $\mathcal{G}_l$ using its mean coordinate $\mathbf{x}_i$ (which is $\mu_i$) to obtain the incoming illumination $L_i$:
    $$ \mathcal{G}_l : \{ \mathbf{x}_i \} \mapsto L_i $$
    The grid $\mathcal{G}_l$ is evaluated using the factorised tensor representation:
    $$ \mathcal{G}_l = \sum_{r=1}^{R_L} \mathbf{A}_{L,r}^X \circ \mathbf{b}_{3r-2} + \mathbf{A}_{L,r}^Y \circ \mathbf{b}_{3r-1} + \mathbf{A}_{L,r}^Z \circ \mathbf{b}_{3r} $$
    where $\circ$ denotes the appropriate tensor operation (typically outer product or contraction depending on dimension alignment) [S1].

3.  **Shading (Specular Color Computation):**
    Compute the specular color $\mathbf{c}_{s,i}$ for viewing direction $\omega_o$ using a neural network $\mathcal{F}$:
    $$ \mathcal{F} : \{ \rho_i, L_i, \omega_o \} \mapsto \mathbf{c}_{s,i} $$
    The network $\mathcal{F}$ takes the Gaussian's BRDF features $\rho_i$, the queried illumination $L_i$, and the viewing direction $\omega_o$ (encoded via Integrated Directional Encoding) as input [S1].

4.  **Radiance Assembly:**
    Compute the total outgoing radiance $\mathbf{c}_i(\omega_o)$ by linearly adding the diffuse color $\mathbf{c}_{d,i}$ and the specular color $\mathbf{c}_{s,i}$:
    $$ \mathbf{c}_i(\omega_o) = \mathbf{c}_{d,i} + \mathbf{c}_{s,i} $$
    [S1]

5.  **Rasterization:**
    Render the scene using the standard 3DGS alpha-blending pipeline [S1]. For a pixel $u$, the color $\hat{\mathbf{C}}$ is the sum of $N$ ordered Gaussians:
    $$ \hat{\mathbf{C}} = \sum_{i \in N} T_i g_i(\mathbf{u} | \mu'_i, \mathbf{\Sigma}'_i) \alpha_i \mathbf{c}_i(\omega_o) $$
    $$ T_i = \prod_{j=1}^{i-1} (1 - g_j(\mathbf{u} | \mu'_j, \mathbf{\Sigma}'_j) \alpha_j) $$
    where $g_i$ is the 2D Gaussian kernel evaluated at pixel $u$ [S1].

6.  **Optimization Training Strategy:**
    *   **Phase 1 (Iterations 0–3,000):** Train the model using only the diffuse color $\mathbf{c}_{d,i}$ [S1].
    *   **Phase 2 (Iterations 3,000–30,000):** Add the specular color $\mathbf{c}_{s,i}$ to the radiance calculation [S1].
    *   **Grid Boundary Management:** Define an initial boundary encapsulating the scene bounding box for the illumination grid [S1]. Midway through training, shrink the illumination grid to fit the Gaussians and resample the grid with the same number of voxels to maintain resolution while focusing on the occupied space [S1].
    *   **Loss Function:** Minimize the combined L1 and D-SSIM loss:
        $$ \mathcal{L} = (1 - \lambda)\mathcal{L}_1 + \lambda \mathcal{L}_{\text{D-SSIM}} $$
        with $\lambda = 0.2$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def mat_transpose(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]

def mat_inv_2x2(M):
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return [[M[1][1] / det, -M[0][1] / det], [-M[1][0] / det, M[0][0] / det]]

def integrated_directional_encoding(view_dir):
    # Maps viewing direction to a feature vector for the neural renderer [G]
    return view_dir

def compute_2d_gaussian(mu_2d, Sigma_inv, width, height):
    weights = [[0.0] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            dx, dy = x - mu_2d[0], y - mu_2d[1]
            v = [dx, dy]
            quad = sum(v[i] * sum(Sigma_inv[i][k] * v[k] for k in range(2)) for i in range(2))
            weights[y][x] = math.exp(-0.5 * quad)
    return weights

def render_3igs(gaussians, camera, illumination_grid, shading_net, width, height):
    W = camera.view_matrix
    J = camera.affine_approximation
    transformed = []
    for g in gaussians:
        S_mat = [[g.S[0] if i==j else 0.0 for j in range(3)] for i in range(3)]
        Sigma = mat_mul(mat_mul(g.R, S_mat), mat_transpose(g.R))
        Sigma_prime = mat_mul(mat_mul(J, mat_mul(W, Sigma)), mat_mul(W, mat_transpose(J)))
        mu_prime = mat_mul(J, mat_mul(W, [g.mu[0], g.mu[1], g.mu[2]]))
        Sigma_inv_2d = mat_inv_2x2([[Sigma_prime[0][0], Sigma_prime[0][1]], [Sigma_prime[1][0], Sigma_prime[1][1]]])
        transformed.append({'mu': mu_prime, 'Sigma_inv': Sigma_inv_2d, 'alpha': g.alpha, 'c_d': g.c_d, 'rho': g.rho})
    transformed.sort(key=lambda g: g['mu'][2])

    image = [[0.0, 0.0, 0.0] for _ in range(height)]
    transmittance = [[1.0] * width for _ in range(height)]

    for g in transformed:
        g_2d = compute_2d_gaussian(g['mu'][:2], g['Sigma_inv'], width, height)
        L_i = illumination_grid.query(g['mu'])
        view_dir = [-g['mu'][0], -g['mu'][1], -g['mu'][2]]
        norm = math.sqrt(sum(v*v for v in view_dir))
        view_dir = [v/norm for v in view_dir]
        ide_encoded = integrated_directional_encoding(view_dir)
        c_s = shading_net(g['rho'], L_i, ide_encoded)
        c_total = [g['c_d'][i] + c_s[i] for i in range(3)]

        for y in range(height):
            for x in range(width):
                if transmittance[y][x] < 1e-5:
                    continue
                weight = g_2d[y][x]
                if weight < 1e-5:
                    continue
                alpha_blend = weight * g['alpha']
                contribution = alpha_blend * transmittance[y][x]
                for c in range(3):
                    image[y][x][c] += contribution * c_total[c]
                transmittance[y][x] *= (1.0 - alpha_blend)
    return image

def train_3igs(gaussians, illumination_grid, shading_net, dataset, iterations=30000):
    params = gaussians + illumination_grid + shading_net
    for step in range(iterations):
        camera, gt_image = dataset.sample()
        pred_image = render_3igs(gaussians, camera, illumination_grid, shading_net, dataset.width, dataset.height)
        loss_l1 = sum(sum(abs(pred_image[y][x][c] - gt_image[y][x][c]) for c in range(3) for x in range(dataset.width)) for y in range(dataset.height))
        # D-SSIM loss computation [G]
        loss_dssim = 0.0
        loss = 0.8 * loss_l1 + 0.2 * loss_dssim
        # Backpropagation and parameter update [G]
        for p in params:
            p -= 0.001 * p.grad
            p.grad = None
        if step == iterations // 2:
            # Resample grid to fit Gaussians while keeping voxel count [S1]
            pass
```
## Subtopics

### [Physically-Based 3D Gaussian Splatting](16738-physically-based-3d-gaussian-splatting.md)
Physically-Based 3D Gaussian Splatting (PBR 3DGS) replaces view-dependent spherical harmonics with a physical Bidirectional Reflectance Distribution Function (BRDF) to enable inverse rendering and relighting [16738-physically-based-3d-gaussian-splatting.md]. It differs from 3iGS by explicitly modeling albedo, roughness, and metalness for physical interpretability, whereas 3iGS uses a neural network to map BRDF features and local illumination to specular color without enforcing strict physical material constraints [16738-physically-based-3d-gaussian-splatting.md].

### [Variational Quantum Circuit (VQC) for View-Dependent Encoding](17531-variational-quantum-circuit-vqc-for-view-dependent-encoding.md)
This method replaces classical Spherical Harmonics with a Variational Quantum Circuit (VQC) to model view-dependent radiance, targeting high-frequency specular effects and reducing floaters [17531-variational-quantum-circuit-vqc-for-view-dependent-encoding.md]. It differs from 3iGS by using quantum-inspired entanglement and Bloch sphere mapping for directional encoding, rather than factorised tensor illumination grids and neural shading networks [17531-variational-quantum-circuit-vqc-for-view-dependent-encoding.md].

### [Appearance-Aware 3D Gaussian Splatting](18281-appearance-aware-3d-gaussian-splatting.md)
AAGS reconstructs static scenes from unconstrained photo collections by decoupling intrinsic properties from extrinsic appearance conditions and removing transient objects using a lightweight 2D visibility mask [18281-appearance-aware-3d-gaussian-splatting.md]. It differs from 3iGS by focusing on transient removal and appearance conditioning for in-the-wild images, rather than modeling local illumination fields for specular effects [18281-appearance-aware-3d-gaussian-splatting.md].

### [Intrinsic Decomposition of 3D Gaussian Splats](19245-intrinsic-decomposition-of-3d-gaussian-splats.md)
This method decomposes the radiance field into three independent sets of Gaussians: albedo, shading, and view-dependent residual [19245-intrinsic-decomposition-of-3d-gaussian-splats.md]. It differs from 3iGS by using separate Gaussian layers for intrinsic components to allow independent editing of albedo and lighting, whereas 3iGS uses a single set of Gaussians with a coupled illumination field and BRDF features [19245-intrinsic-decomposition-of-3d-gaussian-splats.md].

### LE3D
LE3D is a method for HDR view synthesis from noisy RAW images that replaces spherical harmonics with a Color MLP and uses Cone Scatter Initialization [S1]. It differs from 3iGS by focusing on RAW input handling and nighttime scene reconstruction, rather than factorised tensorial illumination modeling for general specular effects [S1].

### GLO appearance modelling
GLO appearance modelling is an appearance modelling technique that improves reconstruction quality when used with distractor suppression methods [S2]. It is defined by equation (12) in the source text [S2].

### Shared Representation Finetuning
Shared Representation Finetuning is a finetuning step where a shared template representation is optimized using gradients flowing from multiple instances, allowing shared geometry but individual appearance parameters to handle multi-illumination conditions [S3]. It optimizes a shared representation for all instances using common geometry but individual appearance parameters, where each instance is seen from different viewpoints in input images during optimization and gradients flow from each instance to the template via rendering loss [S3]. It represents appearance variation with spherical harmonics offsets, as lighting variations between instances in the same scene are less severe than global illumination changes [S3].

## Operating characteristics
*   **Time Complexity:** Rendering speed is comparable to 3DGS because the illumination field is pre-calculated and stored in the factorised tensor grid, allowing fast evaluation [S1]. The neural shading network adds a small constant overhead per Gaussian, but the factorised grid avoids expensive ray tracing [S1].
*   **Memory Complexity:** The illumination grid uses a coarse resolution of $150^3$ voxels, which is 87.5% less than TensoRF on synthetic datasets [S1]. The compact representation has a low memory footprint compared to the number of optimized Gaussians, which is often an order of magnitude higher [S1].
*   **Performance:** On the Shiny Blender dataset, 3iGS achieves an average PSNR of 27.51, SSIM of 0.930, and LPIPS of 0.045, matching or surpassing other rasterization techniques [S1].
*   **Strengths:** Significantly enhances rendering quality of specular view-dependent effects in scenes with reflective surfaces [S1]. Maintains rapid training and rendering speeds [S1].
*   **Limitations:** Requires careful tuning of the training schedule (diffuse-only phase) and grid boundary management [S1]. The neural network $\mathcal{F}$ adds complexity to the shading pipeline compared to direct SH evaluation [S1].
*   **When to use:** Scenes with reflective surfaces where surface colours change dramatically across viewing angles [S1].
*   **When not to use:** Scenes with simple Lambertian materials where the overhead of the illumination field and neural shading is unnecessary [S1].
## Background
3iGS was introduced by Z.J. Tang and T.J. Cham in the paper "3iGS: Factorised Tensorial Illumination for 3D Gaussian Splatting" [S1]. It addresses the limitations of vanilla 3DGS, which optimizes outgoing radiance in isolation without accounting for adjacent Gaussians or scene lighting conditions, leading to poor view-dependent effects [S1]. The method is inspired by conventional computer graphics engines that use baking techniques for fast rendering [S1]. It builds on the 3D Gaussian Splatting representation [15421-scene-representation-and-geometry-constraints.md] and the Tensorial Factorisation representation from TensoRF [S1].
## Sources
[S1] 3iGS: Factorised Tensorial Illumination for 3D Gaussian Splatting, https://core.ac.uk/works/391741134, fetched 2026-10-29
[S2] SpotLessSplats: Ignoring Distractors in 3D Gaussian Splatting, https://doi.org/10.1145/3727143, fetched 2026-10-27
[S3] Splat and Replace: 3D Reconstruction with Repetitive Elements, https://doi.org/10.1145/3721238.3730727, fetched 2026-10-26
