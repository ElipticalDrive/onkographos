# MoCo-NeRF

Also called: Motion-Oriented Compositional Neural Radiance Fields

## Overview
MoCo-NeRF is a framework for free-viewpoint rendering of monocular human videos that models non-rigid body motions as radiance residual fields rather than spatial offsets, using rigid skeletal transformations as a prior [S1]. It decomposes the representation into a rigid branch learning a canonical T-pose radiance field and a non-rigid branch optimizing pose-driven radiance residuals, allowing direct supervision from ground-truth pixel colors [S1]. Unlike offset-based strategies that suffer from high computational complexity and misaligned learning objectives, MoCo-NeRF reduces prediction range to the radiance space and establishes direct color supervision by embedding rigid and non-rigid fields together in the rendering process [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Monocular video frames of a dynamic human subject; camera poses; skeletal joint positions $J$ for each frame; camera intrinsics [S1].
*   **Outputs:** Rendered RGB images for arbitrary viewpoints and time steps [S1].

**Data Structures:**
1.  **Skeletal Weights Volume Decoder:** An explicit volume decoder optimizing canonical skinning weights $w^c_k$ for $K$ joints [S1].
2.  **Multi-Resolution Hash Encoding (MHE):**
    *   **Single-Subject:** One MHE $\psi_{hash}$ with 16 levels, feature dimension $H=2$ per level [S1].
    *   **Multi-Subject:** One global MHE $\psi_{hash}^G$ (4 levels, $H=2$) shared across subjects; $N_s$ local MHEs $\{\psi_{hash}^i\}$ for subject-specific details [S1].
3.  **Learnable Base Code:** $S \in \mathbb{R}^{64}$, randomly initialized [S1].
4.  **Identity Codes:** $\{S_i\}_{i=1}^{N_s}$, learnable base codes for each subject in multi-subject settings [S1].
5.  **MLP Decoders:**
    *   $M_{rigid}$: Predicts rigid color $c$ and density $\sigma$ [S1].
    *   $M_{nr}$: Predicts residuals $\Delta c, \Delta \sigma$ [S1].
6.  **Projection Matrices:** $W_p, W_Q, W_K, W_V$ for pose-embedded feature generation [S1].

**Numbered Steps:**

1.  **Canonical Transformation:**
    Transform an observation point $\mathbf{x}$ to a canonical point $\mathbf{x}_c$ using inverse linear blend skinning [S1]:
    $$ \mathbf{x}_c = \sum_{k=1}^K w^o_k (R_k \mathbf{x} + \mathbf{t}_k) $$
    where $R_k, \mathbf{t}_k$ are the rotation and translation of bone $k$, and $w^o_k$ are observation skinning weights computed as [S1]:
    $$ w^o_k = \frac{w^c_k(R_k \mathbf{x} + \mathbf{t}_k)}{\sum_{j=1}^K w^c_j(R_j \mathbf{x} + \mathbf{t}_j)} $$
    The canonical weights $w^c_k$ are optimized via an explicit volume decoder [S1].

2.  **Feature Querying:**
    Query multiresolution volumetric features $\mathbf{f}_{\mathbf{x}_c}$ from the MHE $\psi_{hash}$ [S1]:
    $$ \mathbf{f}_{\mathbf{x}_c} = \psi_{hash}(\mathbf{x}_c) $$
    For multi-subject training, query global features $\psi_{hash}^G(\mathbf{x}_c)$ and local features $\psi_{hash}^i(\mathbf{x}_c)$ for subject $i$ [S1].

3.  **Rigid Branch Processing:**
    Slice the first half ($H$ dimensions) of $\mathbf{f}_{\mathbf{x}_c}$ at each resolution level to compute $\mathbf{f}^{:H}_{\mathbf{x}_c}$ [S1].
    *   **Single-Subject:** Predict rigid color $c$ and density $\sigma$ using $M_{rigid}$ [S1]:
        $$ c, \sigma = M_{rigid}(\mathbf{f}^{:H}_{\mathbf{x}_c}) $$
    *   **Multi-Subject:** Concatenate global features, sliced local features, and subject ID code $S_i$ [S1]:
        $$ c, \sigma = M_{rigid}(\psi_{hash}^G(\mathbf{x}_c) \oplus (\psi_{hash}^i(\mathbf{x}_c))^{:H} \oplus S_i) $$

4.  **Non-Rigid Branch Processing:**
    Use the full feature $\mathbf{f}_{\mathbf{x}_c}$ but freeze the first half representing canonical radiance. Denote the remaining optimized half as $\mathbf{f}^*_{\mathbf{x}_c}$ [S1].
    Generate pose-embedded implicit feature $\mathbf{P}_{nr}$ (see Step 5) [S1].
    Predict color and density residuals $\Delta c, \Delta \sigma$ using $M_{nr}$ conditioned on $\mathbf{f}^*_{\mathbf{x}_c}$ and $\mathbf{P}_{nr}$ [S1]:
    $$ \Delta c, \Delta \sigma = M_{nr}(\mathbf{f}^*_{\mathbf{x}_c}; \mathbf{P}_{nr}) $$

5.  **Pose-Embedded Implicit Feature Generation:**
    *   Initialize learnable base code $S \in \mathbb{R}^{64}$ [S1].
    *   Apply sinusoidal positional encoding $\gamma$ to 23 joint positions $J = \{ \mathbf{j}_i \}_{i=1}^{23}$ [S1]:
        $$ \gamma(\mathbf{j}_i) = [\mathbf{j}_i, \sin(2^0 \pi \mathbf{j}_i), \cos(2^0 \pi \mathbf{j}_i), \dots, \sin(2^{L-1} \pi \mathbf{j}_i), \cos(2^{L-1} \pi \mathbf{j}_i)] $$
        where $L=10$ frequency bands [S1]. This results in $\gamma(J) \in \mathbb{R}^{23 \times 63}$ [S1].
    *   Project encoded joints to raw pose-embedded code $\mathbf{P}_{raw}$ using projection matrix $W_p$ [S1]:
        $$ \mathbf{P}_{raw} = W_p \cdot \gamma(J) $$
    *   Generate query $\mathbf{P}_q$ from $S$, and key $\mathbf{P}_k$, value $\mathbf{P}_v$ from $\mathbf{P}_{raw}$ via linear projections [S1]:
        $$ \mathbf{P}_q = W_Q \cdot S, \quad \mathbf{P}_k = W_K \cdot \mathbf{P}_{raw}, \quad \mathbf{P}_v = W_V \cdot \mathbf{P}_{raw} $$
    *   Compute final implicit feature $\mathbf{P}_{nr}$ using cross-attention [S1]:
        $$ \mathbf{P}_{nr} = \text{softmax}(\mathbf{P}_q \cdot \mathbf{P}_k^\top) \cdot \mathbf{P}_v $$

6.  **Compositional Rendering:**
    For each ray $\mathbf{r}$, query $M$ samples using stratified sampling [S1].
    Compute transmittance $T_m$ [S1]:
    $$ T_m = \exp\left(-\sum_{n=1}^{m-1} \sigma_n \delta_n\right) $$
    where $\delta_m$ is the adjacent distance from the $m$-th to the $(m+1)$-th sample [S1].
    Compute final RGB $C_{final}$ using compositional density $(\sigma_m + \Delta \sigma_m)$ and color $(c_m + \Delta c_m)$ [S1]:
    $$ C_{final}(\mathbf{r}) = \sum_{m=1}^M T_m (1 - \exp(-(\sigma_m + \Delta \sigma_m)\delta_m)) (c_m + \Delta c_m) $$
    Compute rigid RGB $C_{rigid}$ similarly from $(c, \sigma)$ for loss calculation [S1].

7.  **Optimization:**
    Sample $N_p$ patches per iteration [S1]. Render patches from $C_{rigid}$ ($\hat{P}^r_k$) and $C_{final}$ ($\hat{P}^f_k$) [S1].
    Compute LPIPS loss using pre-trained VGGNet against ground truth patch $P^{GT}_k$ [S1]:
    $$ \mathcal{L}_{LPIPS} = \text{LPIPS}(\text{VGG}(\hat{P}_k), \text{VGG}(P^{GT}_k)) $$
    Compute MSE losses $\mathcal{L}^r_{MSE}$ and $\mathcal{L}^f_{MSE}$ for rigid and final patches [S1].
    Compute SSIM loss $\mathcal{L}^f_{SSIM}$ only for final patches [S1].
    Total loss $\mathcal{L}^o$ [S1]:
    $$ \mathcal{L}^o = \lambda \mathcal{L}^r + (1-\lambda) \mathcal{L}^f $$
    where $\mathcal{L}^r = \mathcal{L}^r_{LPIPS} + \mathcal{L}^r_{MSE}$ and $\mathcal{L}^f = \mathcal{L}^f_{LPIPS} + \mathcal{L}^f_{MSE} + \mathcal{L}^f_{SSIM}$ [S1].

**Parameters:**
*   $K$: Total number of joints in the skeletal model (23) [S1].
*   $L$: Number of frequency bands in sinusoidal positional encoding, typically $L=10$ [S1].
*   $\lambda$: Hyperparameter for balancing rigid and final loss terms, typically $\lambda=0.2$ [S1].
*   MHE Configuration: 16 levels with feature dimension $H=2$; global MHE uses 4 levels with $H=2$ [S1].
*   Sampling: 6 patches of size $32 \times 32$ per iteration, with 256 samples per ray [S1].
*   Optimizer: Adam with betas $(0.9, 0.99)$ [S1].
*   Learning Rate: $5 \times 10^{-5}$ for the skeletal weights volume decoder and $5 \times 10^{-3}$ for all other components [S1].

**Edge Cases and Pitfalls:**
*   **Spatial Offset Misalignment:** Conventional spatial offset strategies suffer from high computational complexity because a single spatial offset spans an unbounded range and is unique for every 3D point across all input frames and body poses [S1]. Additionally, the learning objective of spatial offsets is not directly aligned with conventional RGB-based supervision [S1]. MoCo-NeRF avoids this by modeling non-rigid motions as radiance residuals [S1].
*   **Freezing Features:** The non-rigid branch freezes the first half of the feature vector $\mathbf{f}_{\mathbf{x}_c}$ representing canonical radiance. Failure to freeze this portion may lead to incoherent residual learning [S1].

## Operating characteristics
*   **Time Complexity:** Training time is significantly reduced compared to offset-based methods. Single-subject training takes 1–2 hours on an RTX 3090 GPU [S1]. Multi-subject training (6 subjects) takes ~2 hours on one RTX 3090 GPU [S1].
*   **Memory Complexity:** Uses a single MHE for single-subject, or global + local MHEs for multi-subject. Feature dimension $H=2$ per level [S1].
*   **Measured Performance:**
    *   **Single-Subject (ZJU-MoCap):** PSNR 31.06, SSIM 0.9734, LPIPS* 28.83 [S1].
    *   **Multi-Subject (ZJU-MoCap):** PSNR 31.97, SSIM 0.9781, LPIPS* 24.54 [S1].
*   **Scaling:** Supports unified training of multiple subjects within a single framework without significant increase in training time [S1].
*   **Strengths:** Direct color supervision for non-rigid motions; avoids unbounded spatial offset learning; efficient training time; supports multi-subject training [S1].
*   **Limitations:** Requires accurate skeletal joint positions as input [S1]. Relies on rigid skeletal transformations as a prior, which may limit modeling of non-skeletal deformations not captured by the skeleton [S1].

## Background
MoCo-NeRF was proposed by Kim et al. in 2024 [S1]. It addresses the challenges of free-viewpoint rendering of monocular human videos, specifically the difficulty of modeling non-rigid motions (e.g., cloth dynamics) which are distinct from skeletal articulations [S1]. Previous methods modeled non-rigid motions as spatial 3D offsets, leading to high learning complexity and misaligned supervision [S1]. MoCo-NeRF introduces a novel approach of modeling non-rigid motions as radiance residual fields, benefiting from direct color supervision and using rigid radiance fields as a prior [S1]. The method is evaluated on the ZJU-MoCap and MonoCap datasets [S1].

## Sources
[S1] Motion-Oriented Compositional Neural Radiance Fields for Monocular Dynamic Human Modeling, https://doi.org/10.1007/978-3-031-72933-1_27, fetched 2026-10-30
