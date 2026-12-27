# WildSplat
## Overview
WildSplat is a feedforward 3D Gaussian Splatting framework for appearance-conditioned novel-view synthesis from sparse, unposed, in-the-wild images [S1]. It explicitly decouples geometry from appearance to handle inconsistent photometric conditions, such as varying weather and lighting, which typically cause entanglement in existing feedforward methods [S1]. Unlike optimization-based methods that require precomputed poses and dense inputs, or standard feedforward methods that assume photometric consistency, WildSplat jointly predicts camera poses, 3D Gaussian geometry, and reference-conditioned appearance in a single forward pass [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ context images $\{I_i\}_{i=1}^N$ and a single reference image $I_{ref}$ defining the target appearance [S1].
*   **Outputs:** A set of 3D Gaussians $\mathcal{G}$, conditioned spherical harmonics coefficients $\mathcal{C}_{ref}$, and camera poses $\{p_i\}$ for the context views [S1].

**Data Structures:**
The 3D Gaussian representation $\mathcal{G}$ consists of $G$ primitives [S1]. Each primitive $j \in \{1, \dots, G\}$ has:
*   Position: $\mu_j \in \mathbb{R}^3$
*   Rotation: $q_j \in \mathbb{R}^4$ (unit quaternion)
*   Scale: $s_j \in \mathbb{R}^3$
*   Opacity: $\alpha_j \in \mathbb{R}$
*   **Conditioned Appearance:** $\mathcal{C}_{ref} \in \mathbb{R}^{G \times 3 \times (k+1)}$, containing spherical harmonics coefficients of degree $k$ conditioned on $I_{ref}$ [S1].

**Algorithm Steps:**

1.  **Geometry Branch (Pose and Geometry Prediction):**
    *   Process each context image $I_i$ independently through a DINOv2-based geometry encoder $E_{geo}$ to obtain dense patch-level tokens:
        $$T_i^{(0)} = E_{geo}(I_i) \in \mathbb{R}^{P \times D}$$
        where $D$ is the feature dimension [S1].
    *   Concatenate learnable camera tokens $C_i \in \mathbb{R}^{5 \times D}$ with $T_i^{(0)}$ [S1].
    *   Refine tokens through $L$ alternating attention blocks to get $T_i^{(k)}$ and $C_i^{(k)}$ [S1].
    *   Extract multi-scale content features $\mathbf{F}_{content}$ from a subset of transformer layers $K = \{l_1, \dots, l_K\}$ [S1].
    *   Predict Gaussian geometry $\mathcal{G}$ ($\mu, q, s, \alpha$) and camera poses $\{p_i\}$ from the refined tokens [S1].

2.  **Appearance Branch (Conditioned Appearance Injection):**
    *   Extract local dense appearance tokens $T_{ref} \in \mathbb{R}^{P_a \times D}$ from the reference image $I_{ref}$ using an appearance encoder [S1].
    *   **Global Pre-modulation:** To prevent original photometric properties from interfering, modulate the content features $\mathbf{F}_{content}$ using an AdaLN-Zero layer [S1]. Decode the global descriptor $T_{[CLS]}$ into scale $\gamma$, shift $\beta$, and gating $\eta$ [S1]. Compute modulated features $\tilde{\mathbf{T}}_i^{(k)}$:
        $$\tilde{\mathbf{T}}_i^{(k)} = \gamma \odot \mathbf{F}_{content} + \beta$$
        [S1, G].
    *   **Cross-Attention:** Use $\tilde{T}_i^{(k)}$ as Queries ($Q$) and $T_{ref}$ as Keys ($K$) and Values ($V$) to inject target appearance cues:
        $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V$$
        [S1].
    *   Decode the attended features to produce the conditioned spherical harmonics coefficients $\mathcal{C}_{ref}$ [S1].

3.  **Conditioned Rasterization:**
    *   Render novel views $\{\hat{I}_i\}$ using tile-based differentiable rasterization $\mathcal{R}$ of 3D Gaussian Splatting:
        $$\{\hat{I}_i\} = \mathcal{R}(\mathcal{G}, \mathcal{C}_{ref}, \{p_i\})$$
        where $\mathcal{R}$ uses the predicted geometry $\mathcal{G}$, conditioned coefficients $\mathcal{C}_{ref}$, and poses $\{p_i\}$ [S1].

4.  **Geometry-guided View Sampling (Training Data Selection):**
    ```python
    import random

    def geometry_guided_view_sampling(S, R, N, K, tau_s, tau_r, tau_n):
        # S: overlap matrix, R: scale matrix, N: target view count, K: neighbor sample count
        V = (S >= tau_s) & (R >= tau_r)  # Valid mask
        C = [i for i in range(len(S)) if sum(V[i]) > tau_n]  # Valid starting rows
        queue = [random.choice(C)]
        I = set(queue)
        while len(I) < N and queue:
            u = queue.pop(0)
            neighbors = [v for v in range(len(V[u])) if V[u, v] and v not in I]
            sample = random.sample(neighbors, min(K, len(neighbors)))
            queue.extend(sample)
            I.update(sample)
        return list(I)
    ```
    [S1].

**Training Loss:**
The total loss is a weighted sum of photometric and pose losses:
$$\mathcal{L}_{total} = \mathcal{L}_{rgb} + \lambda_1 \mathcal{L}_{pose}$$
Where $\mathcal{L}_{rgb}$ is the photometric loss:
$$\mathcal{L}_{rgb} = \lambda_2 \mathcal{L}_{MSE} + \lambda_3 \mathcal{L}_{SSIM} + \lambda_4 \mathcal{L}_{LPIPS}$$
$\mathcal{L}_{pose}$ is the distillation loss from [11] to regularize camera pose estimation and mitigate the adverse effects of inconsistent inputs during training [S1].

**Parameters:**
*   $\lambda_1 = 10$ (pose weight)
*   $\lambda_2 = 1.0$ (MSE weight)
*   $\lambda_3 = 0.05$ (SSIM weight)
*   $\lambda_4 = 0.05$ (LPIPS weight) [S1]

**Edge Cases and Pitfalls:**
*   **Varying Focal Lengths:** Standard sampling relying on camera extrinsics fails on in-the-wild datasets where minor pose shifts alter captured content due to varying focal lengths. Mitigated by the overlap-based sampling strategy using SfM points [S1].
*   **Feature Entanglement:** Content features from the geometry branch retain original photometric properties, interfering with target appearance conditioning. Mitigated by the global pre-modulation (AdaLN-Zero) step [S1].
*   **Photometric Variation:** Training uses a joint multi-reference strategy where the model constructs appearance-invariant geometry and renders it into multiple views under distinct appearance conditions within a single batch to stabilize training [S1].

## Operating characteristics
*   **Time Complexity:** Single forward pass inference, significantly faster than per-scene optimization methods [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Performance:** On MegaScenes (12 views): PSNR 19.20, SSIM 0.683, LPIPS 0.210 [S1]. On Phototourism (12 views): PSNR 21.47, SSIM 0.788, LPIPS 0.137 [S1].
*   **Strengths:** Handles sparse, unposed, in-the-wild images; decouples geometry and appearance; enables appearance editing via reference image [S1].
*   **Limitations:** Requires a reference image for appearance conditioning [S1].
*   **When to use:** Novel-view synthesis from sparse, unposed photo collections with varying illumination [S1].
*   **When not to use:** Not given in the sources [S1].

## Subtopics

## Background
WildSplat was introduced by Zhang et al. in 2024 [S1]. It addresses the limitations of existing feedforward reconstruction methods (e.g., pixelSplat, MVSplat) which assume photometric consistency and struggle with in-the-wild scenes [S1]. It builds on the principles of feedforward generalizable reconstruction [24390-feed-forward-generalizable-reconstruction.md] and 3D Gaussian Splatting [24391-3d-gaussian-splatting.md] [G]. It is related to siblings like AnySplat [12847-anysplat-pipeline.md] and Splatt3R [16423-splatt3r.md], but distinguishes itself by explicitly decoupling geometry and appearance via a dual-branch architecture [S1].

## Sources
[S1] WildSplat: Feedforward Gaussian Splatting from Unposed In-the-Wild Images, https://doi.org/10.1007/978-3-032-37324-3_2, fetched 2026-10-29
