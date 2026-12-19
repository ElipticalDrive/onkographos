# NeRFifyMesh


## Overview
NeRFifyMesh is a pipeline for converting textured 3D mesh models into Neural Radiance Fields (NeRFs) by generating a ground-truth point-based radiance field directly from mesh geometry and texture [S1]. It solves the problem of rapid NeRF creation for robotics and simulation by eliminating the need for multi-view image rendering or camera pose supervision during training [S1]. It sets itself apart from [Neural Radiance Fields](4972-neural-radiance-fields.md) and [Instant-NGP](4972-neural-radiance-fields.md) by training from mesh-derived samples without volume rendering optimization, resulting in lower PSNR but superior perceptual similarity (LPIPS) and explicit surface normal prediction [S1].

## How it works
**Inputs:** A textured 3D mesh model $\Omega$ with surface color $c_S$ and vertex normals.
**Outputs:** A trained NeRFifyMesh representation consisting of three networks: color $f_\theta$, normal $f_\phi$, and opacity $\alpha$ (via feature decoder $f_\psi$ and density network $f_\zeta$), along with saved voxel indices $I$.

**Data Structures:**
1.  **Surface Voxel Grids:** $N$ grids $G_1, ..., G_N$. Grid $G_l$ has resolution $R=2^l$.
2.  **Hash Tables:** $H_l$ for each grid level $l$. Stores trainable latent vectors $v_l[i,j,k]$ of dimension 2.
3.  **Default Latent Vector:** $v_{l, default}$ for points outside the surface voxel grid.
4.  **Voxel Indices:** $I=[i,j,k]$ for occupied voxels in each $G_l$, saved with the model to allow reconstruction without the original mesh [S1].

**Numbered Steps:**

1.  **Sampling and Ground Truth Generation:**
    Sample $M$ points (typically 2 million) within the bounding box of mesh $\Omega$. For each point $x=(x,y,z)$, calculate the Signed Distance Function (SDF) value.
    *   Find the nearest point on the mesh surface $S$, denoted $(x', y', z')$.
    *   Assign ground truth color $c_{gt}$ and normal $\vec{n}_{gt}$ based on SDF:
        $$
        c_{gt} = \begin{cases} c_S(x', y', z') & \text{if } SDF < 0 \\ c_S(x, y, z) & \text{if } SDF = 0 \\ 0 & \text{if } SDF > 0 \end{cases}
        $$
        $$
        \vec{n}_{gt} = \begin{cases} \vec{n}_S(x', y', z') & \text{if } SDF < 0 \\ \vec{n}_S(x, y, z) & \text{if } SDF = 0 \\ 0 & \text{if } SDF > 0 \end{cases}
        $$
        Here, $c_S$ is from the texture image and $\vec{n}_S$ is from barycentric interpolation of vertex normals [S1].
    *   Assign ground truth opacity $\alpha_{gt}$:
        $$
        \alpha_{gt}(x, y, z) = \begin{cases} 1 & \text{if } SDF \le 0 \\ 0 & \text{if } SDF > 0 \end{cases}
        $$
    *   [G] Ensure the mesh is watertight and texture coordinates are valid for barycentric interpolation.

2.  **Importance Weighting:**
    Compute weights to modulate influence based on distance from the surface, using threshold parameter $\tau$ (typical value 0.1) [S1]:
    $$
    w_c(x,y,z) = w_{\vec{n}}(x,y,z) = \begin{cases} \exp(-|SDF|/\tau) & \text{if } SDF \le 0 \\ 0 & \text{if } SDF > 0 \end{cases}
    $$
    $$
    w_\alpha(x,y,z) = \begin{cases} \exp(-|SDF|/\tau) & \text{if } SDF \le 0 \\ 1 & \text{if } SDF > 0 \end{cases}
    $$
    This prioritizes interior points close to the surface and ignores external points for color/normal, while treating external points as definite empty space for opacity [S1].

3.  **Network Initialization:**
    *   **Color/Normal Networks:** Initialize $f_\theta$ and $f_\phi$ as SIREN layers (sinusoidal activation).
    *   **Opacity Network:** Initialize $N$ surface voxel grids $G_l$ from mesh surface points. Assign trainable latent vectors $v_l[i,j,k]$ to grid vertices corresponding to occupied voxels. Set $v_{l, default}$ for empty regions [S1].

4.  **Training Loop:**
    For each batch of $B$ samples (typical batch size 4096):
    a.  **Color/Normal Prediction:**
        Apply positional encoding (sine/cosine) to input $x$.
        $$ c_i = f_\theta(\text{PE}(x)) $$
        $$ \vec{n}_i = f_\phi(\text{PE}(x)) $$
    b.  **Opacity Prediction:**
        Query each grid $G_l$ for input $x$:
        *   Calculate indices by multiplying $x$ by grid resolution.
        *   If $x \in G_l$, use corner indices as hash keys to retrieve latent vectors from $H_l$.
        *   If $x \notin G_l$, use $v_{l, default}$.
        *   Perform trilinear interpolation to get $v'_l(x)$.
        *   Concatenate vectors: $V(x) = [v'_1(x), ..., v'_N(x)]$.
        *   Decode features: $F(x) = f_\psi(V(x))$.
        *   Predict opacity: $\alpha_i = f_\zeta([F(x), x])$.
    c.  **Loss Calculation:**
        *   Color Loss: $L_c = \frac{1}{n} \sum_{i=1}^n w_{c,i} (c_i - c_{gt,i})^2$
        *   Normal Loss: $L_{\vec{n}} = \frac{1}{n} \sum_{i=1}^n w_{\vec{n},i} (1 - \cos \delta_i)^2$, where $\cos \delta_i = \vec{n}_{gt,i} \cdot \vec{n}_i$
        *   Opacity Loss: $L_\alpha = \lambda_1 L_{BCE} + \lambda_2 L_{reg}$
            $$ L_{BCE} = -\frac{1}{n} \sum_{i=1}^n w_{\alpha,i} [\alpha_{gt,i} \log \alpha_i + (1-\alpha_{gt,i}) \log(1-\alpha_i)] $$
            $$ L_{reg} = \sum_{l=1}^N \|v_l\|^2 $$
    d.  **Optimization:**
        Update parameters using gradient descent. Total iterations: 300,000 [S1].

5.  **Rendering:**
    For a camera ray $r$, sample points $\{t_i\}_{i=1}^M$ with interval $\delta_i = t_{i+1} - t_i$.
    Compute accumulated transmittance:
    $$ T_i = \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    Compute final pixel color:
    $$ \hat{C}(r) \approx \sum_{i=1}^M T_i \alpha_i c_i $$
    [G] Normals $\vec{n}_i$ can be used for view-dependent shading (e.g., Blinn-Phong) during rendering [S1].

6.  **Model Saving:**
    Save the trained networks and the voxel indices $I$ for each grid level $G_l$ [S1].

**Parameters:**
*   $\tau$: Threshold for weight decay (0.1) [S1].
*   $N$: Number of grid levels (Not given in the sources).
*   Training Iterations: 300,000 [S1].
*   Batch Size: 4096 [S1].
*   Samples per Mesh: 2 million [S1].

**Assumptions:**
1.  Mesh appearance is view-independent (view-direction parameters $\phi, \theta$ omitted) [S1].
2.  Meshes are opaque (binary opacity) [S1].

**Pitfalls:**
*   Internal mesh points must have defined colors to prevent unpredictable rendering if rays bypass the surface [S1].
*   External points have zero opacity; their color/normal weights are zero, but opacity weight is 1 to enforce empty space [S1].

## Subtopics

### NeRF Surface Structure Attachment to Mesh
A method to attach realistic surface structures modeled by NeRFs onto a 3D mesh by deforming a voxel grid and using a deformation field [S2]. It solves the problem of synthesizing complex lighting and surface details on arbitrary meshes by mapping a canonical scene to the mesh geometry. Unlike [NeRFifyMesh](11365-nerfifymesh.md), which generates a radiance field from scratch, this method deforms an existing voxel grid representation [S2]. It uses a shading map guider to synthesize a scene on a plane, then deforms the voxel grid to match the 3D mesh using a deformation field $\Psi: x \to \Delta x$ [S2]. The deformation field is fitted using a neural network trained with MSE loss on corresponding points collected via ARAP parametric mapping [S2].

## Operating characteristics
*   **Time Complexity:** Training takes roughly 2 hours per model on an NVIDIA P100 GPU with 50 GB RAM [S1].
*   **Memory Complexity:** Model size is 4.7 ± 0.2 MB on the Objaverse dataset, achieving a 14.4x compression ratio compared to the original mesh size of 67.3 ± 60.6 MB [S1].
*   **Performance:** On the Objaverse dataset, NeRFifyMesh achieves PSNR 31.70, LPIPS 0.037, SSIM 0.958 [S1]. This is lower PSNR than Instant-NGP (35.62) and NeRF (32.20), but superior LPIPS (0.037 vs 0.043 and 0.083) [S1].
*   **Accuracy:** Surface Normal RMSAE is 4.59 ± 1.84 degrees on Objaverse [S1].
*   **Strengths:** No need for multi-view images or camera poses; explicit normal prediction enables relighting; high compression; good perceptual quality [S1].
*   **Limitations:** Lower photometric accuracy (PSNR) compared to image-based NeRFs; assumes view-independent appearance and opacity [S1].

## Background
NeRFifyMesh was introduced to address the need for tools to convert existing 3D mesh assets to NeRF representations for rapid algorithm development and testing in robotics [S1]. It builds on [Radiance-field optimization](44-radiance-field-optimization.md) principles but diverges by using mesh-derived ground truth instead of image-based photometric loss [S1].

## Sources
[S1] NeRFifyMesh: Optimizing Neural Radiance Fields from Textured Meshes for Robotics Scene Building, https://doi.org/10.48550/arxiv.2610.10387, fetched 2026-10-26
[S2] NeRF Synthesis with Shading Guidance, https://link.springer.com/chapter/10.1007/978-981-99-9666-7_16, fetched 2026-10-26
