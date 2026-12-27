# NeuS

Also called: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction, NeuS Volume Rendering, NeuS, Neural Scene Representation with SDF and Volumetric Rendering, SDF-based Neural Volume Rendering, SDF-based volume rendering (NeuS/VolSDF formulation), VolSDF, Volume Rendering of Neural Implicit Surfaces

## Overview
NeuS is a neural inverse rendering method that reconstructs high-fidelity 3D surfaces from multi-view RGB images by optimizing a Signed Distance Function (SDF) via differentiable volume rendering [S2, unofficial]. It solves the problem of geometric bias inherent in standard NeRF-based density representations by mapping SDF values to volume density using a probability distribution derivative, ensuring the surface is explicitly defined as the zero-level set of the SDF [S2, unofficial]. Unlike [Surface NeRF](7385-surface-nerf.md) which uses occupancy networks, NeuS provides a continuous, well-defined surface geometry that converges to zero error faster than naive SDF-volume rendering approaches [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $K$ posed RGB images $\{I_k\}$ with known camera parameters (origin $\mathbf{o}_k$, direction $\mathbf{v}_k$) [S2, unofficial].
*   **Output:** A trained SDF network $f(\mathbf{x})$ and color network $c(\mathbf{x}, \mathbf{v})$, from which a mesh $\mathcal{S}$ is extracted via Marching Cubes [S3].

**Data Structures:**
1.  **SDF Network ($f$):** An MLP mapping $\mathbb{R}^3 \to \mathbb{R}$ [S2, unofficial].
    *   Architecture: 8 hidden layers, hidden size 256 [S2, unofficial].
    *   Activation: Softplus with $\beta=100$ (replacing ReLU) [S2, unofficial].
    *   Skip connection: Input concatenated to output of 4th layer [S2, unofficial].
    *   Output: Scalar SDF value $f(\mathbf{x})$ and a 256-dimensional geometric feature vector $\mathbf{f}_{geo}$ [S2, unofficial][S11].
2.  **Color Network ($c$):** An MLP mapping $(\mathbb{R}^3, \mathbb{R}^3, \mathbb{R}^3, \mathbb{R}^{256}) \to \mathbb{R}^3$ [S2, unofficial].
    *   Architecture: 4 hidden layers, hidden size 256 [S2, unofficial].
    *   Inputs: Position $\mathbf{p}$, view direction $\mathbf{v}$, normal $\mathbf{n} = \nabla f(\mathbf{p})$, and feature $\mathbf{f}_{geo}$ [S2, unofficial].
    *   Positional Encoding: 6 frequencies for $\mathbf{p}$, 4 frequencies for $\mathbf{v}$ [S2, unofficial].
3.  **Training Parameters:**
    *   Sharpness parameter $s$: A single learnable scalar controlling the S-density width [S2, unofficial].
    *   Eikonal weight $\beta_{eik}$: Weight for the Eikonal loss term [S8].

**Numbered Steps:**

1.  **Ray Sampling:** For each pixel, define ray $\mathbf{p}(t) = \mathbf{o} + t\mathbf{v}$ [S2, unofficial].
    *   Uniformly sample 64 points along the ray [S2, unofficial].
    *   Perform 4 iterations of importance sampling, adding 16 points per iteration, totaling 128 points [S2, unofficial].
    *   (Optional) For 'w/o mask' settings, sample 32 extra points outside the bounding sphere [S2, unofficial].

2.  **SDF and Gradient Evaluation:** For each sample point $\mathbf{p}_i$:
    *   Compute SDF value $d_i = f(\mathbf{p}_i)$ [S2, unofficial].
    *   Compute gradient $\nabla f(\mathbf{p}_i)$ [G].
    *   Compute normal $\mathbf{n}_i = \nabla f(\mathbf{p}_i) / \|\nabla f(\mathbf{p}_i)\|$ [Parent].

3.  **Alpha Computation (Unbiased Volume Rendering):**
    *   Define the S-density function (derivative of the logistic sigmoid CDF $\Phi_s$):
        $$ \phi_s(x) = \frac{s e^{-sx}}{(1 + e^{-sx})^2} $$
    *   Define the CDF:
        $$ \Phi_s(x) = \frac{1}{1 + e^{-sx}} $$
    *   For interval $[t_i, t_{i+1}]$ with section points $\mathbf{q}_i = \mathbf{p}(t_i)$ and $\mathbf{q}_{i+1} = \mathbf{p}(t_{i+1})$, compute alpha $\alpha_i$:
        $$ \alpha_i = \max\left( \frac{\Phi_s(f(\mathbf{q}_i)) - \Phi_s(f(\mathbf{q}_{i+1}))}{\Phi_s(f(\mathbf{q}_i))}, 0 \right) $$
    *   This formulation ensures the weight function is unbiased in the first-order approximation of the SDF [S2, unofficial].

4.  **Color Computation:**
    *   Compute color $\mathbf{c}_i$ at the midpoint $\mathbf{p}_i = \mathbf{p}((t_i + t_{i+1})/2)$ using the color network $c(\mathbf{p}_i, \mathbf{v}, \mathbf{n}_i, \mathbf{f}_{geo}(\mathbf{p}_i))$ [S2, unofficial].

5.  **Volume Rendering Integral:**
    *   Compute transmittance $T_i = \prod_{j=0}^{i-1} (1 - \alpha_j)$ with $T_0 = 1$ [G].
    *   Compute weight $w_i = T_i \alpha_i$ and accumulate color $C(\mathbf{o}, \mathbf{v}) = \sum_i w_i \mathbf{c}_i$ [S2, unofficial].

6.  **Loss Calculation:**
    *   Photometric Loss $L_{color}$: Huber loss between rendered color $C$ and ground truth image pixel [S8].
    *   Eikonal Loss $L_{eikonal}$: Regularizes $\|\nabla f(\mathbf{x})\| - 1 = 0$ for all sampled points [S8].
    *   Total Loss $L = L_{color} + \beta_{eik} L_{eikonal}$ [S8].

7.  **Optimization:**
    *   Use ADAM optimizer [S2, unofficial].
    *   Learning rate: Warmup from 0 to $5 \times 10^{-4}$ in 5k iterations, then cosine decay to $2.5 \times 10^{-5}$ [S2, unofficial].
    *   Total iterations: 300k [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def NeuS_Render(rays_o, rays_d, s, num_coarse=64, num_fine_iter=4, num_fine_add=16):
    """
    rays_o: list of [x, y, z] camera origins
    rays_d: list of [x, y, z] camera directions
    s: sharpness parameter
    """
    rendered_colors = []
    
    for o, d in zip(rays_o, rays_d):
        # 1. Ray Sampling
        t_samples = [i / (num_coarse - 1) for i in range(num_coarse)]
        # Importance sampling loop (simplified structure)
        for _ in range(num_fine_iter):
            new_t = []
            for i in range(len(t_samples) - 1):
                new_t.append(t_samples[i] + (t_samples[i+1] - t_samples[i]) * math.random())
            t_samples = sorted(t_samples + new_t[:num_fine_add])
            
        points = [[o[j] + d[j] * t for j in range(3)] for t in t_samples]
        
        # 2. SDF and Gradient Evaluation
        sdf_vals = []
        geo_feats = []
        for p in points:
            sdf_val, geo_feat = mlp_sdf_forward(p) 
            sdf_vals.append(sdf_val)
            geo_feats.append(geo_feat)
            
        grad = []
        for i, p in enumerate(points):
            eps = 1e-5
            df_dx = (mlp_sdf_forward([p[0]+eps, p[1], p[2]])[0] - mlp_sdf_forward([p[0]-eps, p[1], p[2]])[0]) / (2*eps)
            df_dy = (mlp_sdf_forward([p[0], p[1]+eps, p[2]])[0] - mlp_sdf_forward([p[0], p[1]-eps, p[2]])[0]) / (2*eps)
            df_dz = (mlp_sdf_forward([p[0], p[1], p[2]+eps])[0] - mlp_sdf_forward([p[0], p[1], p[2]-eps])[0]) / (2*eps)
            grad.append([df_dx, df_dy, df_dz])
            
        normals = []
        for g in grad:
            norm = math.sqrt(g[0]**2 + g[1]**2 + g[2]**2) + 1e-5
            normals.append([g[0]/norm, g[1]/norm, g[2]/norm])
            
        # 3. Alpha Computation
        def phi_s(x, sharpness):
            return 1.0 / (1.0 + math.exp(-sharpness * x))
            
        alphas = []
        for i in range(len(sdf_vals) - 1):
            phi_curr = phi_s(sdf_vals[i], s)
            phi_next = phi_s(sdf_vals[i+1], s)
            # Unbiased alpha computation with numerical stability guard
            alpha = max((phi_curr - phi_next) / (phi_curr + 1e-5), 0.0)
            alphas.append(alpha)
            
        # 4. Color Computation
        colors = []
        for i in range(len(alphas)):
            t_mid = (t_samples[i] + t_samples[i+1]) / 2.0
            p_mid = [o[j] + d[j] * t_mid for j in range(3)]
            _, geo_feat_mid = mlp_sdf_forward(p_mid)
            n_mid = [(normals[i][j] + normals[i+1][j])/2.0 for j in range(3)]
            f_mid = [(geo_feats[i][j] + geo_feats[i+1][j])/2.0 for j in range(256)]
            color = mlp_color_forward(p_mid, d, n_mid, f_mid)
            colors.append(color)
            
        # 5. Volume Rendering
        transmittance = 1.0
        rendered_color = [0.0, 0.0, 0.0]
        for i in range(len(alphas)):
            weight = transmittance * alphas[i]
            rendered_color = [rendered_color[j] + weight * colors[i][j] for j in range(3)]
            transmittance *= (1.0 - alphas[i])
            
        rendered_colors.append(rendered_color)
        
    return rendered_colors

def mlp_sdf_forward(x):
    # 8 hidden layers, size 256, Softplus(100), skip connection from input to 4th layer output
    h = x
    for i in range(8):
        h = [sum(h[k] * w for k in range(len(h))) for w in weights_sdf[i]]
        if i == 3:
            skip = h
        h = [math.log(1 + math.exp(100 * v)) / 100 for v in h]
        if i == 3:
            h = h + skip
    return h[0], h[1:] # SDF value and 256-dim feature

def mlp_color_forward(p, v, n, f_geo):
    # 4 hidden layers, size 256, positional encoding for p and v
    x = p + v + n + f_geo
    h = x
    for i in range(4):
        h = [sum(h[k] * w for k in range(len(h))) for w in weights_color[i]]
        h = [math.log(1 + math.exp(100 * v)) / 100 for v in h]
    return h[:3] # RGB color
```

**Edge Cases and Pitfalls:**
*   **Geometric Bias:** Standard volume rendering applied to SDF-associated density causes inherent geometric errors (bias) in reconstructed surfaces [S2, unofficial].
*   **Numerical Stability:** The denominator in $\alpha$ calculation must be protected against division by zero (add $10^{-5}$) [S13, unofficial].
*   **Spectral Bias:** Random initialization produces axis-aligned artifacts due to positional encoding spectral bias; geometric initialization avoids this [S2, unofficial].
*   **Textureless Regions:** Textureless regions are ambiguous for reconstruction and may fail to be correctly reconstructed [S2, unofficial].
*   **Performance:** Naive combination with Instant-NGP fails to achieve both speed and quality because calculating second-order derivatives for Eikonal loss in CUDA-based MLPs is computationally expensive and prone to instability if approximated via finite differences [S8].

## Subtopics

### [HAME-NeRF](9325-hame-nerf.md)
HAME-NeRF is a two-stage framework for extracting high-fidelity, textured surface meshes from RGB images by defining volume density as a Secant Hyperbolic Function applied to a Signed Distance Function (SDF). It builds on [NeuS](6060-neus.md) by introducing a spatially-varying sharpness parameter $\beta(\mathbf{x})$ learned via an MLP, which enhances flexibility for complex surfaces compared to methods using fixed $\beta$ values. Unlike [NeuS](6060-neus.md) which focuses on differentiable volume rendering for surface representation, HAME-NeRF explicitly optimizes a mesh through differentiable rendering and iterative refinement, achieving superior geometric accuracy and visual quality on synthetic benchmarks compared to NeRF2Mesh.

### [D-NeuS](10217-d-neus.md)
D-NeuS is a volume rendering-based neural implicit surface reconstruction method that recovers fine-level geometric details by extending NeuS with two additional loss functions: a geometry bias loss and a multi-view feature consistency loss. It addresses the ambiguity in geometry and appearance representation inherent in volume rendering by ensuring consistency between the rendered surface points (derived from alpha compositing) and the underlying signed distance field (SDF) zero-crossings. Unlike its parent NeuS, which suffers from geometry bias due to the non-linear transformation of SDF to density, D-NeuS explicitly penalizes this bias and enforces feature consistency on surface points rather than all sampled points, distinguishing it from siblings like HAME-NeRF and NeuS2.

### [NeuS2](10220-neus2.md)
NeuS2 is a fast neural surface reconstruction method for multi-view RGB input that achieves two orders of magnitude improvement in training speed over NeuS without compromising reconstruction quality. It is applicable to both static and dynamic scenes. Unlike its parent NeuS, which relies on standard MLPs and suffers from long training times (e.g., 8 hours for static scenes), NeuS2 uses multi-resolution hash encodings to accelerate training to minutes for static objects and up to 20 seconds per frame for dynamic sequences. It distinguishes itself from siblings like Voxurf and Neuralangelo by being over 3x faster than Voxurf with better geometry, and 100x faster than Neuralangelo, which sacrifices training cost for dense geometry.

### [HF-NeuS](12039-hf-neus.md)
HF-NeuS is a surface reconstruction method that improves upon NeuS by decoupling the signed distance field (SDF) into a low-frequency base component and a high-frequency displacement component. This separation allows the model to capture fine geometric details that are often lost or blurred in standard NeuS implementations, which rely on a single SDF network to represent the entire geometry. It builds on [NeuS](6060-neus.md) by enhancing the geometric representation capacity without changing the fundamental volume rendering pipeline [G].

### [SparseNeus](12040-sparseneus.md)
SparseNeuS is a neural rendering-based method for surface reconstruction from multi-view images that generalizes to new scenes and works with sparse inputs (as few as 2 or 3 images). It improves upon [NeuS](6060-neus.md) by introducing a geometry encoding volume with learnable image features as a hybrid representation, allowing it to recover surfaces in a coarse-to-fine manner without requiring dense views or time-consuming per-scene optimization from scratch. Unlike [NeuS](6060-neus.md), which suffers from distorted and incomplete geometry with only three images due to radiance ambiguity, SparseNeuS produces high-quality, complete meshes by leveraging generalizable priors learned from image features.

### [NeuDA](16970-neuda.md)
NeuDA is a neural implicit surface reconstruction method that uses deformable anchors to encode local geometry, building on the NeuS [6060-neus.md] framework. It distinguishes itself by replacing standard positional encoding with Hierarchical Positional Encoding (HPE) and employing a shallower SDF network (4 layers vs. 8 for NeuS). This design achieves high-fidelity surface reconstruction with lower computational cost and sharper surfaces compared to baselines like NeuS and Instant-NeuS.

### [OmniSDF](18963-omnisdf.md)
OmniSDF is a neural 3D reconstruction method for static indoor and outdoor scenes captured by omnidirectional video with small circular sweep baselines. It estimates geometry as a signed distance field (SDF) within an adaptive spherical binoctree to handle large depth ranges and narrow baselines where traditional ray-crossing methods fail. Unlike its sibling [NeuS](6060-neus.md), which uses a fixed coordinate space, OmniSDF adapts the spatial subdivision dynamically during optimization, allowing it to refine incorrect initial depth estimates and reduce geometry error by 38% compared to fixed binoctree approaches.

## Operating characteristics
*   **Time Complexity:** Training is slow. 300k iterations take ~14-16 hours on a single Nvidia 2080Ti GPU [S2, unofficial]. Rendering a 1600x1200 image takes ~320 seconds in default volume rendering setting, or ~60 seconds with sphere tracing optimization [S2, unofficial].
*   **Memory Complexity:** Requires storing the SDF and Color MLPs (8+4 layers, 256 hidden units) and sampled points along rays [S2, unofficial].
*   **Measured Performance:** On the NeRF Synthetic (Blender) dataset, NeuS achieved PSNR = 28.4 +- 0.8 dB [S3]. On the DTU dataset, it achieved Chamfer distance = 0.62 +- 0.08 mm, the most accurate among compared methods [S3].
*   **Scaling:** Rendering speed is 0.8 +- 0.2 FPS on an A100 GPU at 1080p [S3]. It is slower than NeRF because SDF queries require more network evaluations per ray [S3].
*   **Strengths:** Unbiased surface reconstruction; high-quality geometry; works without foreground mask supervision [S2, unofficial].
*   **Limitations:** Slow training and rendering; struggles with textureless regions; sensitive to initialization artifacts [S2, unofficial].

## Background
NeuS adapts the NeRF pipeline for training neural SDFs from posed images, using a density distribution function to map SDF values to density values [S12]. It shares the core idea of SDF-based volume rendering with VolSDF [S14, unofficial], but uses a logistic sigmoid CDF for alpha computation.

## Sources
[S1] Volume Rendering of Neural Implicit Surfaces, https://doi.org/10.48550/arxiv.2106.12052, fetched 2026-10-26 (unofficial)
[S2] NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction, https://doi.org/10.48550/arxiv.2106.10689, fetched 2026-10-26 (unofficial)
[S3] Neural Rendering Techniques, https://doi.org/10.5281/zenodo.19614729, fetched 2026-10-26
[S4] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S5] Stochastic Signed Distance Processes, https://doi.org/10.48550/arxiv.2606.20856, fetched 2026-10-26 (unofficial)
[S6] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S7] Anti-Aliased Neural Implicit Surfaces with Encoding Level of Detail, https://doi.org/10.1145/3610548.3618197, fetched 2026-10-27
[S8] NeuS2: Fast Learning of Neural Implicit Surfaces for Multi-view Reconstruction, https://doi.org/10.1109/iccv51070.2023.00305, fetched 2026-10-26
[S9] SupeRVol: Super-Resolution Shape and Reflectance Estimation in Inverse Volume Rendering, https://arxiv.org/abs/2212.04968v2, fetched 2026-10-26
[S10] Review of Key Technologies and Application Scenarios of Neural Rendering, https://doi.org/10.54254/2755-2721/2026.36116, fetched 2026-10-26
[S11] PIR: Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization, https://doi.org/10.1109/3dv66043.2025.00055, fetched 2026-10-26
[S12] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
[S13] bennyguo/instant-nsr-pl, https://github.com/bennyguo/instant-nsr-pl, fetched 2026-10-27 (unofficial)
[S14] Volume Rendering of Neural Implicit Surfaces, https://lioryariv.github.io/volsdf/, fetched 2026-10-29 (unofficial)
[S15] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
