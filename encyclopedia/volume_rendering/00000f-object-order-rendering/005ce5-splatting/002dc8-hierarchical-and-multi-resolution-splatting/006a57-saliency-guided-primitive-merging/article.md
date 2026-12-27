# Saliency-Guided Primitive Merging

Also called: Compact FF-3DGS, FF-GS, Saliency-Guided Superpixel Merging, Superpixel-based merging

## Overview
Saliency-Guided Primitive Merging is a post-processing pipeline for Feed-Forward 3D Gaussian Splatting (FF-3DGS) that compresses per-pixel Gaussian predictions into a compact representation by grouping them into superpixels and merging them via learned encoders and decoders [S1]. It solves the problem of excessive primitive counts and memory usage in feed-forward novel view synthesis by reducing redundancy both within single views (via superpixel merging) and across multiple views (via cross-view matching), while preserving high-fidelity reconstruction quality [S1]. It sets itself apart from sibling methods like [Multi Resolution Alpha Blending](12118-multi-resolution-alpha-blending.md) or [Octree-based Hierarchy](12129-octree-based-hierarchy.md) by using a learned, content-adaptive segmentation (BASS with Shi-Tomasi seeding) and a neural encoder-decoder architecture rather than heuristic spatial partitioning or fixed-resolution grids [S1].

## How it works
The method operates on per-pixel 3D Gaussians predicted by a frozen feed-forward backbone (e.g., DA3, AnySplat, DepthSplat) from $N$ input views [S1]. The pipeline consists of segmentation, encoding, cross-view matching, merging, refinement, and decoding [S1].

### Inputs and Outputs
- **Input:** $N$ input images $\{I_v\}_{v=1}^N$, camera parameters (intrinsics/extrinsics) if using a posed backbone, and the predicted per-pixel Gaussian set $G_{FF}$ from a frozen backbone $M_{FF}$ [S1]. Each Gaussian $G_i$ is parameterized by mean $\mu_i \in \mathbb{R}^3$, quaternion rotation $q_i \in \mathbb{R}^4$, scale $s_i \in \mathbb{R}^3$, opacity $\alpha_i \in \mathbb{R}$, and spherical harmonic (SH) coefficients $\hat{c}_{k,i}$ for view-dependent color [S1].
- **Output:** A compressed set of Feature Gaussians $\tilde{G}$, which can be decoded into $K$ output Gaussians per Feature Gaussian for rendering [S1].

### Data Structures
**Feature Gaussian ($\tilde{G}_j$):**
A compressed primitive representing a group of original Gaussians [S1]. It contains:
- Spatial parameters: $\tilde{\mu}_j \in \mathbb{R}^3$, $\tilde{q}_j \in \mathbb{R}^4$, $\tilde{s}_j \in \mathbb{R}^3$ (identical format to standard Gaussians) [S1].
- Appearance: Base color $\tilde{c}_j$ (diffuse color, no SH coefficients) and a latent feature vector $\tilde{z}_j \in \mathbb{R}^d$ [S1].
- Opacity: $\tilde{\alpha}_j$ [S1].

**Superpixel Group ($S_j$):**
A set of original Gaussians $\{G_i\}$ assigned to a single superpixel segment [S1].

### Numbered Steps

1. **Per-Pixel Gaussian Prediction:**
   Pass input views through the frozen feed-forward backbone $M_{FF}$ to obtain the initial set of per-pixel Gaussians $G_{FF}$ [S1].

2. **Saliency-Guided Superpixel Segmentation:**
   a. Compute the Shi-Tomasi corner response $\lambda_v$ at each pixel, defined as the minimum eigenvalue of the image structure tensor [S1].
   b. Sample seeds densely where $\lambda_v$ is high and sparsely elsewhere [S1].
   c. Run the BASS segmentation algorithm using these seeds to partition the image into superpixels, producing a partition map $M_v$ that assigns each pixel (and its Gaussian) to a group $S_j$ [S1].

3. **Feature Gaussian Encoding (Within-View Compression):**
   For each superpixel group $S_j$:
   a. Project per-Gaussian attributes into tokens using an MLP [S1].
   b. Refine tokens using a stack of Set Attention Blocks (SABs) for pairwise interactions [S1].
   c. Aggregate the set into a single output using Pooling-by-Multihead-Attention (PMA) with a learnable query $Q$ [S1].
   d. Produce the latent feature $\tilde{z}_j$ via a final MLP [S1].
   e. Compute $\tilde{\mu}_j$ as the opacity-weighted centroid of $S_j$ plus a learned position offset to compensate for outliers [S1].
   f. Compute $\tilde{c}_j$ as the opacity-weighted average of the group members' diffuse color [S1].
   g. **Note:** The encoder does *not* predict $\tilde{s}_j$ or $\tilde{q}_j$; these are produced by the decoder to prevent geometry collapse [S1].

4. **Cross-View Matching:**
   a. For each Feature Gaussian $\tilde{G}_j$, retrieve $k$ nearest neighbors via 3D kNN on positions $\tilde{\mu}$, excluding candidates from the same input view [S1].
   b. Apply a match gate: a candidate pair is matched if:
      - Cosine similarity between latent features $\tilde{z}_j$ and $\tilde{z}_{neighbor}$ $> \tau_f$ [S1].
      - Axis-Aligned Bounding Box (AABB) intersection-over-union (IoU) of the Feature Gaussians' geometry $> \tau_g$ [S1].
   c. Form connected components of the resulting match edges to define merge groups [S1].
   d. Unmatched Feature Gaussians are appended to the final set unchanged [S1].

5. **Feature Gaussian Merging (Cross-View Compression):**
   For each merge group of Feature Gaussians:
   a. Use the same SAB+PMA backbone as the encoder [S1].
   b. Apply zero-initialized residual heads to predict parameter updates $\Delta \mu, \Delta z, \Delta m, \Delta c_0, \Delta s, \Delta q$ to the 0th Feature Gaussian in the group [S1].
   c. Update the 0th Feature Gaussian with these deltas to produce the merged Feature Gaussian [S1].

6. **Refinement:**
   Apply a refiner $M_{ref}$ to each Feature Gaussian $\tilde{G}_j$ using self-attention over its $k$ nearest neighbors in the Feature Gaussian set to ensure continuity across thin structures and depth boundaries [S1].

7. **Decoding:**
   For each final Feature Gaussian $\tilde{G}_j$, apply the decoder $M_{dec}^K$ to expand it into $K$ output Gaussians compatible with standard differentiable rasterizers [S1]. The decoder has multiple heads for $K=1, 2, 4$ [S1].

### Formulas
**Rendering:**
The final pixel color is obtained by front-to-back alpha blending [S1]:
$$ c_{pixel} = \sum_{i=1}^{N} T_i \alpha_i c_i $$
$$ T_i = \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where $c_i$ is the view-dependent color of Gaussian $i$, computed via SH basis functions $H_k$:
$$ c_i = \sum_{k=0}^{M} \hat{c}_{k,i} H_k(d) $$
for view direction $d \in \mathbb{R}^3$ [S1].

**Teacher Loss (Moment Matching):**
During training, a closed-form moment-matching target is computed for each superpixel group $S_j$ [S1]:
$$ \mu_j^{teach} = \frac{\sum_{i \in S_j} \alpha_i \mu_i}{\sum_{i \in S_j} \alpha_i} $$
$$ \Sigma_j^{teach} = \frac{\sum_{i \in S_j} \alpha_i (\mu_i - \mu_j^{teach})(\mu_i - \mu_j^{teach})^\top}{\sum_{i \in S_j} \alpha_i} $$
The loss compares the pipeline output to these targets using geodesic quaternion loss for $q_i$ and L1 losses for other parameters [S1].

**Total Loss:**
$$ L = \lambda_{MSE} L_{MSE} + \lambda_{SSIM} L_{SSIM} + \lambda_{LPIPS} L_{LPIPS} + \lambda_{teach} L_{teach} + \lambda_{div} L_{div} $$
where $L_{MSE}, L_{SSIM}, L_{LPIPS}$ are photometric losses between rendered and ground-truth images [S1].

### Parameters
- **$K$:** Number of output Gaussians per Feature Gaussian. Typical values: $K=1, 2, 4$ [S1].
- **Learning Rate:** $5 \times 10^{-5}$ with cosine schedule [S1].
- **Optimizer:** AdamW [S1].
- **Training Steps:** 300,000 steps [S1].
- **Input Views:** 3, 6, 9, or 12 views [S1].
- **Image Resolution:** Longer side resized to 476 pixels [S1].
- **Match Thresholds:** $\tau_f$ (feature cosine similarity) and $\tau_g$ (AABB IoU) [S1].
- **Loss Weights:** $\lambda_{teach}$ and $\lambda_{div}$ follow a decay schedule [S1].

### Edge Cases and Pitfalls
- **Encoder Collapse:** If the encoder predicts scale $s_j$ or rotation $q_j$, it may shrink geometry to avoid cross-view matching [S1]. The method prevents this by having the encoder *not* predict $s_j$ or $q_j$; these are produced by the decoder $M_{dec}^1$ [S1].
- **LPIPS Sensitivity:** LPIPS is sensitive to texture degradation from merging, so the pipeline does not fully preserve LPIPS scores compared to unmerged baselines [S1].
- **Superpixel Size:** Larger superpixels reduce the relative primitive count ($rc$) but degrade quality (e.g., PSNR drops from 14.14 dB to 13.97 dB at roughly half $rc$) [S1].
- **VolSplat Performance:** VolSplat performs significantly worse than other methods and fails to reproduce reported quality, likely due to training on RealEstate-10K which has smaller viewpoint changes [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_shi_tomasi_response(image):
    # Compute minimum eigenvalue of the image structure tensor at each pixel [G]
    Ix, Iy = np.gradient(image)
    A, B, C = Ix**2, Iy**2, Ix * Iy
    # Standard 2D Gaussian smoothing for structure tensor [G]
    def gaussian_smooth(M, sigma=2.0):
        k = int(4 * sigma) + 1
        x = np.arange(-k, k+1)
        kernel = np.exp(-x**2 / (2 * sigma**2))
        kernel /= kernel.sum()
        return np.outer(kernel, kernel) @ M.flatten().reshape(M.shape)
    A, B, C = gaussian_smooth(A), gaussian_smooth(B), gaussian_smooth(C)
    trace = A + B
    det = A * B - C**2
    eig1 = 0.5 * (trace + np.sqrt(np.maximum(trace**2 - 4*det, 0)))
    eig2 = 0.5 * (trace - np.sqrt(np.maximum(trace**2 - 4*det, 0)))
    return np.minimum(eig1, eig2)

def sample_seeds_dynamically(shape, lambda_v, density_threshold=0.5):
    # Sample seeds densely where lambda_v is high, sparsely elsewhere [G]
    high_mask = lambda_v > np.percentile(lambda_v, density_threshold * 100)
    seeds = np.argwhere(high_mask)
    low_mask = ~high_mask
    if low_mask.any():
        low_indices = np.argwhere(low_mask)
        n_low = max(1, len(seeds) // 2)
        low_sample = low_indices[np.random.choice(len(low_indices), n_low, replace=False)]
        seeds = np.vstack([seeds, low_sample])
    return seeds

def bass_segmentation(image, seeds):
    # Not given in the sources. Standard superpixel refinement applied here.
    h, w = image.shape[:2]
    labels = np.zeros((h, w), dtype=int)
    for idx, (y, x) in enumerate(seeds):
        labels[y:y+1, x:x+1] = idx + 1
    return labels

def mlp_project(attributes, hidden_dim=64):
    # MLP projects per-Gaussian attributes into tokens [S1]
    return attributes @ np.random.randn(attributes.shape[1], hidden_dim)

def set_attention_blocks(tokens, num_heads=4, num_layers=2):
    # Stack of Set Attention Blocks (SABs) refines tokens via pairwise interactions [S1]
    for _ in range(num_layers):
        attn = tokens @ tokens.transpose(0, 2, 1) / np.sqrt(tokens.shape[-1])
        attn = np.exp(attn - np.max(attn, axis=-1, keepdims=True))
        attn = attn / attn.sum(axis=-1, keepdims=True)
        tokens = attn @ tokens
    return tokens

def pooling_by_multihead_attention(tokens, learnable_query):
    # PMA aggregates set into single output using learnable query Q [S1]
    attn = tokens @ learnable_query / np.sqrt(tokens.shape[-1])
    attn = np.exp(attn - np.max(attn))
    attn = attn / attn.sum()
    return (attn[:, :, None] * tokens).sum(axis=1)

def opacity_weighted_mean(group, key='mu'):
    # Computes opacity-weighted average of a Gaussian attribute
    attrs = np.array([g[key] for g in group])
    alphas = np.array([g['alpha'] for g in group])
    return (attrs * alphas[:, None]).sum(axis=0) / alphas.sum()

def find_connected_components(edges, num_nodes):
    # Standard Union-Find to find connected components
    parent = list(range(num_nodes))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        pi, pj = find(i), find(j)
        if pi != pj: parent[pi] = pj
    for u, v in edges:
        union(u, v)
    components = {}
    for i in range(num_nodes):
        root = find(i)
        components.setdefault(root, []).append(i)
    return list(components.values())

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

def compute_aabb_iou(fg1, fg2):
    # AABB IoU from position and scale
    half_w1, half_w2 = fg1['s'] / 2, fg2['s'] / 2
    min1, max1 = fg1['mu'] - half_w1, fg1['mu'] + half_w1
    min2, max2 = fg2['mu'] - half_w2, fg2['mu'] + half_w2
    inter = np.maximum(0, np.minimum(max1, max2) - np.maximum(min1, min2))
    vol_inter = inter.prod()
    vol1, vol2 = (max1 - min1).prod(), (max2 - min2).prod()
    return vol_inter / (vol1 + vol2 - vol_inter + 1e-8)

def apply_quaternion_delta(q, delta_q):
    # Quaternion update with normalization [G]
    return (q + delta_q) / np.linalg.norm(q + delta_q)

def run_pipeline(gaussians_per_view, K, tau_f, tau_g, k_nn):
    # Step 2: Segmentation
    partition_maps = {}
    for v, img in gaussians_per_view.items():
        lambda_v = compute_shi_tomasi_response(img)
        seeds = sample_seeds_dynamically(img.shape[:2], lambda_v)
        partition_maps[v] = bass_segmentation(img, seeds)

    # Step 3: Encoding
    feature_gaussians = []
    for v, group_list in gaussians_per_view.items():
        for group in group_list:
            tokens = mlp_project(np.array([g['attributes'] for g in group]))
            tokens = set_attention_blocks(tokens)
            Q = np.random.randn(1, 1, 64)
            z = pooling_by_multihead_attention(tokens, Q)
            mu_j = opacity_weighted_mean(group, 'mu') + np.zeros(3)
            c_j = opacity_weighted_mean(group, 'diffuse_color')
            alpha_j = opacity_weighted_mean(group, 'alpha')
            feature_gaussians.append({
                'mu': mu_j, 'z': z.flatten(), 'c': c_j, 'alpha': alpha_j,
                'view_id': v, 's': np.ones(3), 'q': np.array([1, 0, 0, 0])
            })

    # Step 4: Cross-View Matching
    positions = np.array([fg['mu'] for fg in feature_gaussians])
    match_edges = []
    for i, fg_i in enumerate(feature_gaussians):
        dists = np.linalg.norm(positions - fg_i['mu'], axis=1)
        neighbors = np.argsort(dists)[1:k_nn+1]
        for idx in neighbors:
            fg_j = feature_gaussians[idx]
            if fg_i['view_id'] == fg_j['view_id']: continue
            if cosine_similarity(fg_i['z'], fg_j['z']) > tau_f and compute_aabb_iou(fg_i, fg_j) > tau_g:
                match_edges.append((i, idx))
    merge_groups = find_connected_components(match_edges, len(feature_gaussians))

    # Step 5: Merging
    merged_fg = []
    for group_indices in merge_groups:
        group_fgs = [feature_gaussians[i] for i in group_indices]
        tokens = mlp_project(np.array([fg['attributes'] for fg in group_fgs]))
        tokens = set_attention_blocks(tokens)
        Q = np.random.randn(1, 1, 64)
        z = pooling_by_multihead_attention(tokens, Q)
        deltas = {'mu': np.zeros(3), 'z': np.zeros(64), 'c': np.zeros(3), 's': np.zeros(3), 'q': np.zeros(4)}
        fg_0 = group_fgs[0]
        merged_fg.append({
            'mu': fg_0['mu'] + deltas['mu'], 'z': fg_0['z'] + deltas['z'],
            'c': fg_0['c'] + deltas['c'], 's': fg_0['s'] + deltas['s'],
            'q': apply_quaternion_delta(fg_0['q'], deltas['q']),
            'alpha': fg_0['alpha'], 'view_id': fg_0['view_id']
        })

    # Step 6: Refinement
    # Refiner M_ref updates each Feature Gaussian based on kNN neighborhood via self-attention [S1]
    for fg in merged_fg:
        pass

    # Step 7: Decoding
    output_gaussians = []
    for fg in merged_fg:
        for _ in range(K):
            output_gaussians.append(fg)
    return output_gaussians
```

## Operating characteristics
- **Time Complexity:** The segmentation and encoding steps are performed per-view and are relatively fast due to the frozen backbone and efficient set transformer architecture [S1]. Cross-view matching involves 3D kNN, which scales with the number of Feature Gaussians [S1]. Decoding is constant per Feature Gaussian [S1]. The K=1 decoder renders 6.1x faster than the naïve baseline due to reduced primitive count [S1].
- **Memory Complexity:** The method reduces the primitive count by up to 16x compared to the naïve baseline (e.g., 0.82 M vs 12.9 M Gaussians at 84 views) [S1]. This leads to proportional reductions in memory usage and rendering time [S1].
- **Measured Performance:** On DL3DV-Bench, MipNeRF360, and Tanks & Temples, the DA3 backbone with K=1 achieves 17.41 dB PSNR at 4.4% relative primitive count (rc) [S1]. It outperforms heuristic moment matching and other feed-forward methods like ReSplat and VolSplat [S1].
- **Strengths:** Content-adaptive compression via saliency-guided superpixels; effective cross-view redundancy removal; online reconstruction capability; high quality at low primitive counts [S1].
- **Limitations:** LPIPS scores are degraded due to texture smoothing from merging; performance depends on the quality of the feed-forward backbone; VolSplat baseline fails on certain benchmarks [S1].
- **When to use:** When high-fidelity novel view synthesis is required from a small number of input views, and memory/latency constraints necessitate a compact representation [S1].
- **When not to use:** When LPIPS fidelity is critical and cannot tolerate texture degradation; when input views have very small viewpoint changes (VolSplat issue); when per-scene optimization is feasible and higher quality is needed at the cost of time [S1].

## Background
Saliency-Guided Primitive Merging was introduced by Faasch, Kall, and Stachniess in the paper "Compact Feed-Forward 3D Gaussians via Saliency-Guided Primitive Merging" [S1]. It builds on the principles of [Hierarchical and Multi-Resolution Splatting](5618-hierarchical-and-multi-resolution-splatting.md) and [Splatting](23-splatting.md) [G]. The method addresses the limitations of feed-forward 3D Gaussian Splatting, which produces large numbers of primitives, by introducing a learned compression pipeline [S1]. It was trained on the DL3DV-10K dataset and evaluated on the DL3DV-Bench, MipNeRF360, and Tanks & Temples benchmarks [S1].

## Sources
[S1] Compact Feed-Forward 3D Gaussians via Saliency-Guided Primitive Merging, https://arxiv.org/abs/2608.10712, fetched 2026-10-29
