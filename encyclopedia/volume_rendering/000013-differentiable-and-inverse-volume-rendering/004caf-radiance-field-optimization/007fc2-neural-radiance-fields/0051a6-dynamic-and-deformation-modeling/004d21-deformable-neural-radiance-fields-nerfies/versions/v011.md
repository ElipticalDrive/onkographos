# Deformable Neural Radiance Fields (Nerfies)
Also called: Deformable NeRF (Nerfies), Nerfies, Nerfies: Deformable Neural Radiance Fields

## Overview
Deformable Neural Radiance Fields (Nerfies) is a method for reconstructing non-rigidly deforming scenes from monocular video by decomposing the scene into a static canonical template volume and a learned continuous deformation field [S2]. It solves the problem of free-viewpoint synthesis for dynamic subjects (e.g., "nerfies" or selfies) by warping observation-space points into a canonical space where a standard NeRF is queried [S1, unofficial][S2]. Unlike concurrent methods that condition deformation on time or use voxel grids, Nerfies conditions the deformation on a per-frame latent code and uses a continuous MLP, enabling hard geometric correspondences that do not drift [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of $n$ images $\{I_i\}_{i=1}^n$ with known camera poses and intrinsics [S2].
*   **Outputs:** A canonical radiance field $F$ (NeRF), a deformation field $T$, and per-frame latent codes $\omega_i$ (deformation) and $\psi_i$ (appearance) [S2].

**Data Structures:**
1.  **Canonical NeRF ($F$):** A multi-layer perceptron (MLP) mapping $(x_0, d, \psi_i) \to (\sigma, c)$, where $x_0$ is a canonical 3D coordinate, $d$ is the viewing direction, $\sigma$ is density, and $c$ is color [S2].
2.  **Deformation Field ($T$):** An MLP mapping $(x, \omega_i) \to x_0$, where $x$ is an observation-space coordinate and $\omega_i$ is the deformation latent code for frame $i$ [S2].
3.  **Latent Codes:**
    *   $\omega_i \in \mathbb{R}^8$: Per-frame learned latent deformation code encoding the scene state [S2].
    *   $\psi_i \in \mathbb{R}^8$: Per-frame appearance latent code modulating color for exposure/white balance variations [S2].
4.  **SE(3) Parameterization:** The deformation field outputs a screw axis $S = (r, v) \in \mathbb{R}^6$, where $r \in \mathbb{R}^3$ is the rotation vector and $v \in \mathbb{R}^3$ is the translation component [S2].

**Algorithm Steps:**

1.  **Initialization:**
    *   Initialize the canonical NeRF $F$ and deformation field $T$ (MLP depth 6, hidden size 128, skip connection at layer 4) [S2].
    *   Initialize the weights of the last layer of $T$ from $U(-10^{-5}, 10^{-5})$ to ensure the deformation starts near the identity transformation [S2].
    *   Initialize latent codes $\omega_i$ and $\psi_i$ via embedding layers [S2].

2.  **Ray Casting and Sampling:**
    *   For each image $i$, cast rays from the camera through the observation frame [S2].
    *   Sample $N$ points $x_j$ along each ray in observation space [S2].

3.  **Deformation (Warping):**
    *   For each sample point $x_j$, compute the canonical coordinate $x'_j$ using the deformation field:
        $$ x'_j = T(x_j, \omega_i) $$
    *   The deformation field $T$ is implemented as an MLP $W: (x, \omega_i) \to (r, v)$ [S2].
    *   The output $(r, v)$ is converted to a rigid transformation $e^S$ using Rodrigues' formula and screw motion theory:
        $$ \hat{r} = r/\|r\|, \quad \theta = \|r\| $$
        $$ e^r = I + \frac{\sin \theta}{\theta}[r]_\times + \frac{1 - \cos \theta}{\theta^2}[r]_\times^2 $$
        $$ p = Gv, \quad G = I + \frac{1 - \cos \theta}{\theta^2}[r]_\times + \frac{\theta - \sin \theta}{\theta^3}[r]_\times^2 $$
        $$ x'_j = e^r x_j + p $$
        where $[r]_\times$ is the cross-product matrix of $r$ [S2].

4.  **Radiance Field Query:**
    *   Query the canonical NeRF $F$ with the transformed point $x'_j$, viewing direction $d$, and appearance code $\psi_i$:
        $$ (\sigma_j, c_j) = F(x'_j, d, \psi_i) $$
    *   The observation-space radiance field is defined as $G(x, d, \psi_i, \omega_i) = F(T(x, \omega_i), d, \psi_i)$ [S2].

5.  **Volume Rendering:**
    *   Render the image using the standard NeRF volume rendering equation:
        $$ C(r) = \sum_{j=1}^{N} T_j \left( 1 - \exp(-\sigma_j \delta_j) \right) c_j $$
        where $T_j = \exp\left(-\sum_{k=1}^{j-1} \sigma_k \delta_k\right)$ [G].

6.  **Regularization and Loss:**
    *   **Elastic Regularization:** Compute the Jacobian $J_T(x)$ of the deformation field via automatic differentiation [S2]. Compute the singular values $\Sigma$ of $J_T(x)$ [S2]. Apply the robust elastic loss:
        $$ L_{\text{elastic-r}}(x) = \rho(\|\log \Sigma\|_F, c) $$
        where $\rho(x, c) = \frac{2(x/c)^2}{(x/c)^2 + 4}$ is the Geman-McClure robust error function with $c=0.03$ [S2].
        *   Weight this loss by the sample's contribution $w_j$ to the rendered view to allow free deformation in empty space [S2].
    *   **Background Regularization:** If static 3D points $\{x_k\}_{k=1}^K$ are known (e.g., from SfM), penalize their movement:
        $$ L_{\text{bg}} = \frac{1}{K} \sum_{k=1}^K \|T(x_k) - x_k\|^2 $$
    *   **Total Loss:**
        $$ L_{\text{total}} = L_{\text{rgb}} + \lambda L_{\text{elastic-r}} + \mu L_{\text{bg}} $$
        with $\lambda = \mu = 10^{-3}$ [S2].

7.  **Coarse-to-Fine Optimization:**
    *   Use positional encoding $\gamma_\alpha(x)$ with frequency weights $w_j(\alpha)$:
        $$ w_j(\alpha) = \frac{1 - \cos(\pi \text{clamp}(\alpha - j, 0, 1))}{2} $$
    *   Anneal $\alpha(t) = m \frac{t}{N}$ from $0$ to $m$ (where $m=6$) over $N$ iterations (e.g., 80K) to gradually introduce high-frequency details [S2].

**Pitfalls:**
*   **Local Minima:** Deformation fields are prone to local minima; coarse-to-fine annealing is required [S2].
*   **Distortion:** Without elastic regularization, fields distort and overfit [S2].
*   **Topological Changes:** Cannot handle topological changes (e.g., opening mouth) due to hard correspondences [S1, unofficial].

## Subtopics

### [Coarse-to-Fine Optimization](13448-coarse-to-fine-optimization.md)
Coarse-to-Fine Optimization is a training strategy for deformable neural radiance fields that stabilizes convergence by gradually increasing the model's capacity to represent high-frequency details [G]. It addresses the difficulty of simultaneously optimizing complex geometry, texture, and non-rigid deformation from scratch by annealing the frequency components of the positional encoding used by the deformation network.

### [Template-Free NeRF (TFS-NeRF)](16781-template-free-nerf-tfs-nerf.md)
TFS-NeRF is a template-free 3D semantic NeRF method for reconstructing dynamic scenes from sparse or single-view RGB videos, specifically handling interactions between two or more entities (rigid, non-rigid, or deformable). It distinguishes itself from sibling methods like Nerfies by explicitly disentangling the motions of interacting entities and from LBS-based approaches like TAVA by using an Invertible Neural Network (INN) to predict Linear Blend Skinning (LBS) weights directly, thereby bypassing computationally expensive root-finding optimizations. This enables time-efficient training and semantically separable geometry reconstruction without relying on pre-defined template models (e.g., SMPL) or latent codes.

### [Non-rigid NeRF (NR-NeRF)](18544-non-rigid-nerf-nr-nerf.md)
Non-rigid NeRF (NR-NeRF) is a method for modeling time-varying scene appearance by decomposing a dynamic scene into a static canonical volume and a learned deformation field. It implements scene deformation as a per-frame ray bending operator, enabling novel view synthesis from monocular input sequences without requiring additional supervisory cues such as depth maps or scene flows. It distinguishes itself from sibling methods by explicitly modeling a per-scene rigidity flag to constrain rigid regions, thereby preventing unwanted deformation in static parts of the scene.

### [NeRFlow](18592-nerflow.md)
NeRFlow is a dynamic Neural Radiance Field method that models non-rigid scene deformation by predicting a continuous 3D scene flow field rather than explicit displacement offsets. It distinguishes itself from sibling methods like Nerfies by using infinitesimal velocity vectors integrated via Neural Ordinary Differential Equations (Neural ODE) to determine point trajectories, enabling temporally consistent novel view synthesis.

### Elastic Regularization
Elastic Regularization is a regularization technique for the deformation field that uses elastic energy formulations to prevent distortions and over-fitting, simplified by computing the Jacobian of the deformation field via automatic differentiation and regularizing its singular values [S2]. It penalizes the deviation of the deformation Jacobian $J$ from the closest rotation matrix $R$ [S2]. To penalize expansions more than contractions of the same factor, the log of the singular values is used [S2]. The standard formulation $\|J - R\|_F$ is derived via SVD as $\sqrt{\sum_j (\sigma_j - m_j)^2}$, where $M$ factors in reflections as negative singular values [S2].

## Operating characteristics
*   **Time Complexity:** Training is computationally expensive, requiring approximately one week on 8 V100 GPUs for full HD models [S2].
*   **Memory Complexity:** Requires storing the canonical NeRF, deformation field, and per-frame latent codes [S2].
*   **Performance:** High-fidelity novel view synthesis for non-rigidly deforming scenes (e.g., human faces) [S2].
*   **Strengths:** Handles non-rigid deformation (smiling, head rotation) well; disentangles geometry and appearance; hard correspondences prevent drift [S1, unofficial][S2].
*   **Limitations:** Cannot handle topological changes; limited to scenes with significantly smaller motion than implicit methods; prone to local minima without regularization [S1, unofficial][S2].
*   **When to use:** Monocular video of a single non-rigidly deforming subject (e.g., selfies) where high-quality novel views are needed [S1, unofficial].
*   **When not to use:** Scenes with topological changes (use HyperNeRF) or large-scale non-rigid deformations with significant topology changes [S1, unofficial].

## Background
Nerfies was introduced by Kevin Park et al. in 2021 [S2]. It builds on Neural Radiance Fields (NeRF) [39] and addresses the challenge of capturing people with hand-held cameras, which involves non-rigidity and casual capture conditions [S2]. The method was motivated by the need to create "nerfies," or free-viewpoint selfies, from casually captured photos/videos [S2]. It distinguishes itself from concurrent work by conditioning deformation on a per-example latent code rather than time, and by proposing an as-rigid-as-possible regularization and coarse-to-fine optimization [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Nerfies: Deformable Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00581, fetched 2026-10-26
[S3] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
