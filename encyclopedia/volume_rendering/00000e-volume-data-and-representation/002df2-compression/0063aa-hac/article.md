# HAC++

Also called: Anchor-based compression for 3DGS, Hash-Grid Assisted Context Modeling, Hash-based Anchor Compression, Hash-grid Assisted Context for 3D Gaussian Splatting Compression, Hash-grid Assisted Context for 3DGS

## Overview
HAC++ is a compression framework for 3D Gaussian Splatting (3DGS) that achieves high compression ratios by modeling inter-anchor and intra-anchor redundancies using a Hash-grid Assisted Context (HAC) and adaptive quantization [S6]. It builds on [Scaffold-GS](18909-hac-training-process-sampling-strategy.md) by coupling unorganized anchors with a binarized structured hash grid to predict attribute distributions for arithmetic entropy coding [S5, unofficial][S6]. Unlike methods that replace anchor features with hash features, HAC++ uses hash features as context to preserve fidelity while enabling ~100x size reduction over vanilla 3DGS [S5, unofficial][S6].

## How it works
**Inputs:** Trained 3DGS scene parameters (Gaussians), Scaffold-GS anchor structure (anchors $x_a$, attributes $A$, MLPs) [S3, S6].
**Outputs:** Compressed bitstream containing anchor attributes $A$, binary hash grid $H$, offset masks $m$, anchor locations $x_a$, and MLP parameters [S6].

**Data Structures:**
1.  **Anchor:** Defined by location $x_a \in \mathbb{R}^3$ and attributes $A = \{f_a \in \mathbb{R}^{D_a}, l \in \mathbb{R}^6, o \in \mathbb{R}^{3K}\}$, where $f_a$ is anchor feature, $l$ is scaling, and $o$ are offsets [S6].
2.  **Hash Grid:** $H = \{\theta_i^l \in \mathbb{R}^{D_h} \mid i=1\dots T_l, l=1\dots L\}$, where $D_h$ is vector dimension, $T_l$ is table size at level $l$, and $L$ is number of levels [S6].
3.  **Bitstream Components:** Anchor attributes $A$ (dominant storage portion), binary hash grid $H$, offset masks $m$, anchor locations $x_a$, and MLP parameters [S6].

**Steps:**
1.  **Anchor Initialization:** Downsample the scene using voxel grids to select representative Gaussians as anchors, discarding redundant ones [S3]. Each anchor $x_a$ has attributes $A$ [S6].
2.  **Hash Grid Query:** Query the hash grid $H$ using anchor location $x_a$ to obtain interpolated hash feature $f_h = \text{Interp}(x_a, H)$ [S6].
3.  **Context Modeling (HAC):** Use $f_h$ as context to predict the value distributions of anchor attributes $A$ [S6]. The HAC network takes $f_h$ as input and outputs $r$ for the Adaptive Quantization Module (AQM) and Gaussian parameters $\mu_s, \sigma_s$ for modeling the value distributions [S6].
4.  **Intra-Anchor Context:** Eliminate internal redundancies within anchors to serve as auxiliary information, enhancing the prediction accuracy of HAC's value distributions [S6].
5.  **Adaptive Quantization (AQM):** Quantize anchor attribute components $f_i$ (where $f_i \in \{f_a, l, o\}$) using adaptive step size $q_i$ determined by $r$ [S6].
    *   **Training:** Add uniform noise to enable backpropagation:
        $$ \hat{f}_i = f_i + \mathcal{U}\left(-\frac{1}{2}, \frac{1}{2}\right) \times q_i $$
        where $\mathcal{U}$ is a uniform distribution and $q_i$ is the adaptive quantization step [S6].
    *   **Testing:** Round to nearest multiple of $q_i$:
        $$ \hat{f}_i = \text{Round}(f_i / q_i) \times q_i $$
    *   Note: Binarization is unsuitable for $A$ (PSNR 31.27 dB vs rounding) [S6].
6.  **Pruning (Adaptive Offset Masking):** Integrate offset masks $m$ into the rate calculation in a differentiable manner to prune redundant Gaussians and anchors [S6]. Remove anchors if all attached offsets are pruned [S6]. This achieves optimal masking ratios for different rate points without additional regularization loss [S6].
7.  **Entropy Coding:** Encode quantized attributes $A$ using Arithmetic Encoding (AE) based on the predicted distributions $p(A|f_h)$ [S6].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hac_compress(anchors, hash_grid, mlp_params):
    """
    Compress 3DGS anchors using HAC++.
    anchors: List of dicts with 'x_a' (3D vector) and 'A' (dict with 'f_a', 'l', 'o')
    hash_grid: Multi-resolution hash grid H
    mlp_params: MLP parameters (stored directly)
    """
    compressed_data = {}
    valid_indices = []
    quantized_attrs = []
    dist_params = []

    # 1. Query Hash Grid & Context Modeling
    for i, anchor in enumerate(anchors):
        # Interpolate hash feature f_h from multi-resolution grid H at x_a
        f_h = interpolate_hash_feature(anchor['x_a'], hash_grid)

        # HAC network predicts quantization steps r and distribution parameters (mu_s, sigma_s)
        r, mu_s, sigma_s = hac_context_model(f_h)

        # 2. Adaptive Quantization (AQM)
        quantized_anchor = {}
        for attr_name in ['f_a', 'l', 'o']:
            f_i = anchor['A'][attr_name]
            q_i = r[attr_name]
            # Testing mode: round to nearest multiple of q_i
            quantized_val = round(f_i / q_i) * q_i
            quantized_anchor[attr_name] = quantized_val
        quantized_attrs.append(quantized_anchor)

        # 3. Pruning via Adaptive Offset Masking
        # Masks m are learned differentially; here we apply the binary mask decision
        mask_val = compute_offset_mask(anchor['A']['o'], r, mu_s, sigma_s)
        if mask_val > 0.5:
            valid_indices.append(i)
            dist_params.append((mu_s, sigma_s))

    # 4. Entropy Coding
    # Encode quantized attributes using Arithmetic Encoding (AE) based on predicted distributions
    bitstream_attrs = arithmetic_encode(quantized_attrs, dist_params)

    # 5. Store Bitstream Components
    compressed_data['attributes'] = bitstream_attrs
    compressed_data['hash_grid'] = binarize_hash_grid(hash_grid)
    compressed_data['offset_masks'] = [1 if i in valid_indices else 0 for i in range(len(anchors))]
    compressed_data['locations'] = [anchors[i]['x_a'] for i in valid_indices]
    compressed_data['mlp_params'] = mlp_params

    return compressed_data

def interpolate_hash_feature(x_a, H):
    """Trilinear interpolation across multi-resolution hash grid levels [G]."""
    features = []
    for level in H:
        idx = get_grid_indices(x_a, level.resolution)
        vals = [H[level][idx[j]] for j in range(8)]
        weights = get_trilinear_weights(x_a, level.resolution)
        features.append(sum(w * v for w, v in zip(weights, vals)))
    return sum(features, [])

def get_grid_indices(x, resolution):
    """Compute 8 corner indices for trilinear interpolation [G]."""
    return [math.floor(x[j] * resolution) % resolution for j in range(3)]

def get_trilinear_weights(x, resolution):
    """Compute 8 interpolation weights [G]."""
    weights = []
    for i in range(8):
        w = 1.0
        for j in range(3):
            if (i >> j) & 1:
                w *= (x[j] * resolution) % 1
            else:
                w *= 1 - ((x[j] * resolution) % 1)
        weights.append(w)
    return weights

def hac_context_model(f_h):
    """Simulates the HAC neural network predicting r, mu_s, sigma_s [G]."""
    return {'f_a': 0.1, 'l': 0.05, 'o': 0.02}, 0.0, 1.0

def compute_offset_mask(o, r, mu_s, sigma_s):
    """Simulates differentiable offset masking for pruning [G]."""
    return 1.0

def arithmetic_encode(attrs, dist_params):
    """Simulates arithmetic encoding using predicted Gaussian distributions [G]."""
    return b"compressed_bitstream"

def binarize_hash_grid(H):
    """Converts hash grid vectors to binary representation [G]."""
    return {level: [bin(int(v)) for v in vec] for level, vec in H.items()}
```

**Parameters:**
*   $L$: Number of hash grid levels. Not given in the sources.
*   $T_l$: Table size per level $l$. Not given in the sources.
*   $D_h$: Hash grid vector dimension. Not given in the sources.
*   $\lambda$: Trade-off parameter for rate-distortion optimization. Smaller $\lambda$ results in larger size but improved fidelity [S6].

**Edge Cases and Pitfalls:**
*   **Direct Substitution:** Replacing anchor features $f_a$ with hash features $f_h$ yields inferior fidelity (PSNR 32.85 vs 33.41 on Synthetic-NeRF) and causes unstable training and decreased testing FPS [S6].
*   **Binarization:** Binarizing anchor attributes $A$ fails to preserve sufficient information, resulting in a PSNR of only 31.27 dB on Synthetic-NeRF [S6]. Rounding is used instead.
*   **Pruning:** Removing anchors if all attached offsets are pruned is critical for compactness [S6].

## Subtopics

### [HAC++ Training Process & Sampling Strategy](18909-hac-training-process-sampling-strategy.md)
HAC++ employs a staged training procedure with a specific sampling strategy to stabilize entropy model training and prevent out-of-memory (OOM) issues during the compression of 3D Gaussian Splatting (3DGS). It distinguishes itself from standard 3DGS compression by decoupling the geometric fitting phase from the entropy coding phase, using noise injection and anchor subsampling to ensure the quantization-aware context models converge reliably. Choose this variant when training stability and memory efficiency are prioritized over end-to-end joint optimization.

### [Video-based GSC Anchor (TMCV)](19527-video-based-gsc-anchor-tmcv.md)
The Video-based GSC Anchor (TMCV) is a baseline compression framework for 3D Gaussian Splatting (3DGS) that serves as the reference implementation for the ongoing GSC standardization activity. It solves the problem of efficiently storing trained 3DGS models by combining PLAS-based spatial reordering with 2D video coding (HEVC) to compress attribute maps. It sets itself apart from sibling methods like HAC++ by relying on standard video codecs and explicit attribute grids rather than anchor-based hash grids and mutual information modeling. Choose this variant when compatibility with existing video infrastructure is required.

### [COHS Construction](24336-cohs-construction.md)
COHS Construction establishes anchor dependencies based on feature correspondence rather than spatial proximity, modeling inter-anchor coherence across arbitrary distances to enable efficient entropy coding. It identifies semantically corresponding anchors to serve as contextual priors, explicitly modeling non-local relationships instead of relying solely on spatial proximity. Unlike ContextGS, which assumes spatial closeness correlates with feature similarity, COHS explicitly models non-local relationships based on feature correspondence. Choose this variant when scenes contain semantically correlated but spatially distant structures.

## Operating characteristics
*   **Compression Ratio:** Reaches ~100x size reduction over vanilla 3DGS [S5, unofficial].
*   **Fidelity:** On Synthetic-NeRF dataset, HAC++ maintains high fidelity compared to Scaffold-GS (PSNR 33.41, SSIM 0.966, LPIPS 0.035) [S6]. Direct substitution of features drops PSNR to 32.85 [S6].
*   **Performance:** Binarization of attributes leads to significant fidelity loss (PSNR 31.27 dB) [S6].
*   **Strengths:** High compression ratio, effective context modeling via hash grids, differentiable pruning [S6].
*   **Limitations:** Requires careful tuning of $\lambda$ for rate-distortion trade-off; directly substituting anchor features with hash features yields inferior fidelity, unstable training, and decreased testing FPS [S6].
*   **When to use:** When high compression ratios are needed for 3DGS models without significant quality loss [S5, unofficial][S6].
*   **When not to use:** When strict compatibility with standard video codecs is required, or when non-local semantic coherence is the dominant redundancy source [S1, unofficial].

## Background
HAC++ was introduced as a method to compress 3D Gaussian Splatting models by leveraging mutual information between unorganized 3D Gaussians (anchors) and hash grid features [S4][S5, unofficial]. It builds upon Scaffold-GS, which uses anchors to cluster Gaussians and deduce their attributes [S6]. The method addresses the redundancy in anchor-based representations by introducing a Hash-grid Assisted Context (HAC) and an Intra-Anchor Context model [S6]. It was developed to achieve leading rate-distortion results in 3DGS compression, reaching ~100x size reduction [S5, unofficial].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S3] Compression in 3D Gaussian Splatting: A Survey of Methods, Trends, and Future Directions, https://doi.org/10.1109/TCSVT.2026.3676048, fetched 2026-10-26
[S4] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S5] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S6] HAC++: Towards 100X Compression of 3D Gaussian Splatting, https://doi.org/10.1109/tpami.2025.3594066, fetched 2026-10-28
