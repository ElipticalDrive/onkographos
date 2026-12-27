# Neural Surfel Radiance Fields

Also called: SurfelNeRF

## Overview
Neural Surfel Radiance Fields (SurfelNeRF) is an online reconstruction and rendering method that combines explicit surfel geometry with neural radiance fields to enable efficient, high-quality synthesis of large-scale indoor scenes from an image stream [S1]. It addresses the latency and scalability of offline NeRF optimization by progressively integrating local neural surfels into a global representation and rendering via a differentiable rasterization scheme that evaluates shading only at ray-surfel intersections [S1]. Unlike point-based representations that require heavy neighbor searches, SurfelNeRF uses surfels to simplify overlapping detection and feature fusion, while reducing rendering cost by evaluating the volume rendering equation only at a few ray-surfel intersections per pixel instead of hundreds of volume samples [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** An online stream of input images $I_t$, camera parameters $c_t$, and estimated depth maps $D_t$ (from sensors or MVS) [S1].
*   **Outputs:** A global neural surfel radiance field $S_g$ and rendered photorealistic images for novel views [S1].

**Data Structures:**
Each neural surfel $s_i$ stores the following attributes [S1]:
*   Position $\mathbf{p}^i \in \mathbb{R}^3$ [S1].
*   Normal $\mathbf{n}^i \in \mathbb{R}^3$ [S1].
*   Radius $r^i \in \mathbb{R}$ [S1].
*   Weight $w^i \in \mathbb{R}$ (confidence based on the distance of the current depth measurement from the camera center) [S1].
*   Neural features $\mathbf{f}^i \in \mathbb{R}^{32}$ (extracted from input images) [S1].

**Parameters:**
*   $K=8$: Number of top global surfels considered per pixel during association [S1].
*   $\delta_{depth} = 0.1$ m: Threshold for merging surfels [S1].
*   $M=80$: Maximum number of shading points (candidates) per pixel during rendering [S1].
*   $\lambda = 0.1$: Balancing weight for depth loss [S1].
*   Image Resolution: $640 \times 480$ [S1].
*   Training Keyframes: ~5% of the sequence [S1].
*   Learning Rate: 0.001 (training), 0.0002 (fine-tuning) [S1].

**Steps:**

1.  **Local Neural Surfel Construction:**
    Given input frame $I_t$, camera $c_t$, and depth $D_t$ [S1]:
    *   Refine $D_t$ using a U-Net structure to handle noise and incompleteness [S1].
    *   Unproject pixels to 3D space using $c_t$ to get initial positions [S1].
    *   Estimate normal, weight, and radius for each point [S1].
    *   Extract multi-scale view-dependent features from $I_t$ using a modified MnasNet (MasNet) [S1].
    *   Project image features to surfel features $\mathbf{f}_t^{local}$ using an MLP [S1].
    *   Construct local neural surfel radiance field $S_t$ [S1].

2.  **Neural Surfel Association:**
    For each local surfel in $S_t$ [S1]:
    *   Project all global surfels in $S_g$ as ellipses onto the image plane [S1].
    *   For each pixel, obtain the top-$K$ global surfels overlapped after rasterization [S1].
    *   Discard irrelevant surfels using a normal filter [S1].
    *   Compare depth distance between the local surfel and the top-$M$ global surfel candidates (sorted near to far) [S1].
    *   If the minimum distance between the local surfel and a global candidate is $< \delta_{depth}$, mark for **Merge** [S1].
    *   Otherwise, mark for **Add** [S1].

3.  **Neural Surfel Fusion:**
    *   **Add:** For surfels marked to add, insert them directly into $S_g$ with their local features and geometry [S1].
    *   **Merge:** For surfels marked to merge, update the corresponding global surfel $s_j$ using a GRU network for features and weighted sum for geometry [S1].
        *   Feature update:
            $$ \mathbf{f}_t^{corrs} = \mathtt{GRU}(\mathbf{f}_t^{merge}, \mathbf{f}_{t-1}^{corrs}) $$
            Where $\mathbf{f}_t^{merge}$ is the input feature and $\mathbf{f}_{t-1}^{corrs}$ is the hidden state (previous global feature) [S1]. The GRU is implemented as:
            $$ \mathbf{z}_t = \sigma(M_z([\mathbf{f}_t^{merge}, \mathbf{f}_{t-1}^{corrs}])) $$
            $$ \mathbf{r}_t = \sigma(M_r([\mathbf{f}_t^{merge}, \mathbf{f}_{t-1}^{corrs}])) $$
            $$ \tilde{\mathbf{f}}_t^{corrs} = \tanh(M_t([\mathbf{r}_t * \mathbf{f}_{t-1}^{corrs}, \mathbf{f}_t^{merge}])) $$
            $$ \mathbf{f}_t^{corrs} = (1 - \mathbf{z}_t) * \mathbf{f}_{t-1}^{corrs} + \mathbf{z}_t * \tilde{\mathbf{f}}_t^{corrs} $$
            Where $M_z, M_r, M_t$ are one-layer MLPs followed by sigmoid, sigmoid, and tanh activations respectively, and $[\cdot, \cdot]$ denotes concatenation [S1].
        *   Geometric update:
            $$ \mathbf{p}_t^j = \frac{w_t^i \mathbf{p}_t^i + w_{t-1}^j \mathbf{p}_{t-1}^j}{w_t^i + w_{t-1}^j} $$
            $$ \mathbf{n}_t^j = \frac{w_t^i \mathbf{n}_t^i + w_{t-1}^j \mathbf{n}_{t-1}^j}{w_t^i + w_{t-1}^j} $$
            $$ r_t^j = \frac{w_t^i r_t^i + w_{t-1}^j r_{t-1}^j}{w_t^i + w_{t-1}^j} $$
            $$ w_t^j = w_t^i + w_{t-1}^j $$
            Where $i$ is the local surfel index and $j$ is the global surfel index [S1].

4.  **Rendering:**
    For a target view with camera $c_{tar}$ [S1]:
    *   Conduct differentiable rasterization to project neural surfels onto the image plane [S1].
    *   For each pixel $p_x$, gather the top-$M$ neural surfels $\{s_i\}$ that cover it [S1].
    *   Compute shading points $\{x_i\}$ as intersections between the ray through $p_x$ and the surfels $\{s_i\}$ [S1].
    *   For each shading point $x_i$, interpolate surfel features:
        $$ \mathbf{f}^{i}(x_i) = \frac{r^i - \|x_i - \mathbf{p}^i\|}{r^i} \mathtt{F}(\mathbf{f}^i, \mathbf{d}, \mathbf{n}^i, w^i) $$
        Where $\mathtt{F}$ is an MLP-like network:
        $$ \mathtt{F}(\mathbf{f}^i, \mathbf{d}, \mathbf{n}^i, w^i) = F_f([\mathbf{f}^i, \gamma(\mathbf{d}), \gamma(w^i), \gamma(\mathbf{n}^i), \gamma(\mathbf{d}-\mathbf{n})]) $$
        $F_f$ is a two-layer MLP with ReLU activation and hidden channel size 256 [S1]. $\gamma(\cdot)$ is positional embedding with max frequency 5 [S1]. $\mathbf{d}$ is the view direction [S1].
    *   Predict volume density $\sigma_i$ and radiance $\mathbf{c}_i$ using a Render MLP:
        $$ \sigma_i, \mathbf{c}_i = \mathtt{Render}(x_i, \mathbf{f}^i(x_i), \mathbf{d}) $$
    *   Compute pixel color using volume rendering:
        $$ C(p_x) = \sum_{i=1}^M \tau_i (1 - \exp(-\sigma_i \Delta_i)) \mathbf{c}_i $$
        $$ \tau_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \Delta_j\right) $$
        Where $\Delta_j$ is the distance between adjacent shading points [S1].

5.  **Training:**
    *   Loss function:
        $$ \mathcal{L} = \mathcal{L}_{render} + \lambda \cdot \mathbbm{1}(\mathcal{L}_d) $$
        $$ \mathcal{L}_{render} = \| C_{gt} - C_r \|_2^2 $$
        $$ \mathcal{L}_d = \| D_i^{sen} \odot M_i - D^i \odot M_i \|_1 $$
        Where $D_i^{sen}$ is sensor depth, $M_i$ is binary mask for valid sensor depths, $D^i$ is output from depth refinement network, and $\mathbbm{1}$ is indicator function (1 if sensor depth available) [S1].

**Pitfalls:**
*   Inaccurate or noisy depth, or depth discontinuities, cause geometry discontinuities or missing parts in the surfel representation, leading to incorrect rendered geometry [S1, S2].
*   PointNeRF without depth refinement relies on captured depths only and cannot handle scenarios where depth is incomplete [S1].

## Operating characteristics
*   **Time Complexity:** Rendering is significantly faster than volume rendering [S1]. The average and maximal number of rasterized surfels per pixel at novel views on ScanNet are 2.92 and 10, respectively, whereas standard volume rendering requires hundreds of shading points [S1]. The major computation cost comes from rasterization, while surfel construction and integration costs are negligible [S1].
*   **Memory Complexity:** Memory footprint grows linearly with the number of neural surfels [S1]. The number of surfels exhibits sub-linear growth over time due to integration [S1].
*   **Performance:** On ScanNet, SurfelNeRF achieves 23.82 PSNR (no per-scene optimization) and 29.58 PSNR (per-scene optimization) with 0.2s rendering time per image, compared to 30s for volume rendering [S1]. It achieves 10× speedups in training and inference time compared to conventional methods [S1].
*   **Strengths:** Efficient online reconstruction, scalable to large scenes, high-quality rendering via neural volume rendering at intersections, generalizable to unseen scenes via feedforward inference [S1].
*   **Limitations:** Relies on high-quality geometry; inaccurate depth leads to artifacts [S1]. Resizing input depth resolution to half size causes only a slight drop of 0.5% PSNR [S1].

## Background
SurfelNeRF was introduced in 2023 by Gao et al. [S1]. It builds on the complementary advantages of classical 3D reconstruction (surfel-based fusion) and NeRF (neural appearance modeling) [S1]. It extends conventional surfel fusion to the neural setting and proposes a differentiable rasterization scheme for neural surfel radiance fields [S1]. It is evaluated on the ScanNet dataset for online photorealistic reconstruction of indoor scenes [S1].

## Sources
[S1] SurfelNeRF: Neural Surfel Radiance Fields for Online Photorealistic Reconstruction of Indoor Scenes, https://doi.org/10.1109/cvpr52729.2023.00019, fetched 2026-10-26
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
