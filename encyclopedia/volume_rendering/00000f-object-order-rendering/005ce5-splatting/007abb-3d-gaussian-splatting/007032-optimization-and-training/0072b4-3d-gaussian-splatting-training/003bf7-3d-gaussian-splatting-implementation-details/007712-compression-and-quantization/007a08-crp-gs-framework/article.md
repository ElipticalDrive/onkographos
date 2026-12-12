# CRP-GS Framework

Also called: Cross-Representation Priors for Gaussian Splatting

## Overview
The CRP-GS framework jointly optimizes rendering quality and bitrate for 3D Gaussian Splatting by decoupling the compression pipeline into two complementary paths: a rate path using Correspondence-Oriented Hierarchical Structure (COHS) for entropy coding, and a distortion path using Shared Feature Aggregation (SFA) for rendering [S1]. It sets itself apart from sibling methods by grouping Gaussian anchors based on feature correspondence rather than spatial proximity, enabling cross-representation priors that reduce redundancy across semantically related primitives [S1].

## How it works
The method operates on a set of Gaussian anchors initialized via Structure-from-Motion (SfM) [S1]. The framework consists of two parallel optimization paths that share the underlying anchor set but process features differently [S1].

### Inputs and Outputs
*   **Input:** A set of input images; SfM-initialized Gaussian anchors $\{A_i\}_{i=1}^N$, where each anchor $A_i$ has spatial position $\mathbf{p}_i$ [S1].
*   **Output:** Compressed bitstream (from Rate Path); Rendered images (from Distortion Path) [S1].

### Data Structures

**1. Contextual Hash Grid ($\mathcal{H}_s$)**
A hash grid storing shared features [S1]. It is queried by spatial position to retrieve scene-level patterns [S1].
*   Layout: Hash map from spatial coordinate (hashed) to feature vector $f_s$ [S1].

**2. Correspondence-Oriented Hierarchical Structure (COHS)**
A single-layer hierarchy grouping anchors by feature correspondence [S1].
*   **Anchor Types:**
    *   **Root Anchors:** Encoded first; their features serve as priors [S1].
    *   **Leaf Anchors:** Encoded conditionally based on their linked Root [S1].
    *   **Free Anchors:** Encoded independently; no COHS dependency [S1].
*   **Linkage:** Each Leaf is linked to exactly one Root based on feature similarity [S1].

**3. Feature Vectors**
*   $f^h$: Hash-grid context feature for the base entropy model [S1].
*   $f_s$: Shared feature retrieved from $\mathcal{H}_s$ using anchor position [S1].
*   $f_i$: Anchor-specific individual feature [S1].
*   $f_a$: Aggregated feature ($f_a = \text{Fuse}(f_s, f_i)$) [S1].

### Numbered Steps

1.  **Initialization:**
    *   Initialize Gaussian anchors using SfM on input images [S1].
    *   Initialize the contextual hash grid $\mathcal{H}_s$ [S1].

2.  **Distortion Path (SFA-Enhanced Rendering):**
    1.  For each anchor $i$ with position $\mathbf{p}_i$:
        *   Query $\mathcal{H}_s$ at $\mathbf{p}_i$ to obtain shared feature $f_s$ [S1].
        *   Obtain anchor-specific individual feature $f_i$ [S1].
        *   Fuse $f_s$ and $f_i$ to form aggregated feature $f_a$ [S1].
    2.  Decode aggregated anchors into Gaussian primitives using $f_a$ [S1].
    3.  Render primitives via the standard 3DGS pipeline [S1].
    4.  Compute distortion loss between rendered and ground-truth images [S1].

3.  **Rate Path (COHS Entropy Coding):**
    1.  **Grouping:** Group anchors into Root, Leaf, and Free sets based on feature correspondence (not spatial proximity) [S1].
    2.  **Base Model Prediction:** Predict Gaussian parameters for the base entropy model using hash-grid context $f^h$ [S1].
    3.  **Root Encoding:**
        *   Encode Root anchor features using the base entropy model [S1].
        *   Cache the quantized decoded features of Roots as priors [S1].
    4.  **Free Encoding:**
        *   Encode Free anchor features independently using the same base entropy model [S1].
    5.  **Leaf Encoding:**
        *   For each Leaf anchor, encode its feature using a conditional leaf entropy model [S1].
        *   Condition the leaf model on the cached quantized feature of its linked Root anchor [S1].
    6.  **Rate Loss:** Accumulate conditional likelihoods from all encoded anchors to compute rate loss [S1].

4.  **Joint Optimization:**
    *   Minimize the combined rate-distortion loss: $\mathcal{L} = \mathcal{L}_{distortion} + \lambda \mathcal{L}_{rate}$ [S1].

### Parameters
*   **Hierarchy Depth:** Single-layer (one-hop dependency) [S1]. This design balances contextual modeling and decoding robustness [S1].

### Edge Cases and Pitfalls
*   **Correspondence Ambiguity:** Grouping by feature correspondence requires robust feature similarity metrics to ensure meaningful Root-Leaf links [G].
*   **Precision:** Quantization of Root features for caching must be consistent between encoding and decoding to avoid error propagation in Leaf conditioning [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

class HashGrid:
    def __init__(self):
        self.data = {}
    def query(self, position):
        # [G] Standard hash grid: maps hashed spatial coordinates to feature vectors
        idx = hash(tuple(position)) % 2048
        return self.data.get(idx, torch.zeros(64))

def fuse_features(f_s, f_i):
    # [G] Standard fusion: concatenation and linear projection
    return torch.nn.Linear(f_s.shape[0] + f_i.shape[0], f_s.shape[0])(torch.cat([f_s, f_i], dim=-1))

def predict_entropy_params(f_h):
    # [G] Predicts Gaussian parameters (mean, variance) for base entropy model
    return {"mean": f_h, "var": torch.ones_like(f_h) * 0.1}

def encode_base(feature, params):
    # [G] Base entropy encoding: quantize and return bit count
    quantized = torch.round(feature / params["var"])
    return len(feature) * 8, quantized

def encode_conditional(feature, prior):
    # [G] Conditional entropy encoding using cached prior
    quantized = torch.round(feature / (prior + 1e-6))
    return len(feature) * 8, quantized

def compute_rate_loss(bits_list):
    # [G] Accumulate conditional likelihoods/bit counts
    return sum(bits_list)

def compute_distortion_loss(rendered, gt):
    # [G] Standard distortion metric (e.g., L1)
    return torch.mean(torch.abs(rendered - gt))

def render_3dgs(anchors, camera):
    # [G] Standard 3D Gaussian Splatting rasterization pipeline
    return torch.zeros_like(camera["image"])

def crp_gs(input_images, sfm_anchors, lambda_rate):
    # 1. Initialization
    H_s = HashGrid()
    # [G] Grouping by feature correspondence is not detailed in source
    roots, leaves, frees = [], [], []

    # 2. Distortion Path
    agg_anchors = []
    for anchor in sfm_anchors:
        f_s = H_s.query(anchor.position)
        f_i = anchor.feature
        f_a = fuse_features(f_s, f_i)
        agg_anchors.append({"position": anchor.position, "feature": f_a})

    rendered = render_3dgs(agg_anchors, input_images[0]["camera"])
    loss_dist = compute_distortion_loss(rendered, input_images[0]["image"])

    # 3. Rate Path
    f_h = H_s.query(torch.zeros(3)) # Hash-grid context
    base_params = predict_entropy_params(f_h)
    root_priors = {}
    all_bits = []

    for root in roots:
        bits, q_feat = encode_base(root.feature, base_params)
        all_bits.append(bits)
        root_priors[root.id] = q_feat

    for free in frees:
        bits, _ = encode_base(free.feature, base_params)
        all_bits.append(bits)

    for leaf in leaves:
        prior = root_priors[leaf.linked_root_id]
        bits, _ = encode_conditional(leaf.feature, prior)
        all_bits.append(bits)

    loss_rate = compute_rate_loss(all_bits)
    total_loss = loss_dist + lambda_rate * loss_rate
    total_loss.backward()
    # [G] Standard optimizer update step
    return all_bits, rendered
```

## Operating characteristics
*   **Complexity:** The single-layer hierarchy ensures $O(1)$ dependency depth, balancing contextual modeling and decoding robustness [S1].
*   **Performance:** Jointly optimizes rate and distortion, leading to better rate-distortion trade-offs compared to methods using only spatial grouping [S1].
*   **Strengths:** Exploits cross-representation priors; robust decoding due to single-layer design [S1].
*   **Limitations:** Requires feature correspondence analysis, which may be computationally intensive during grouping [S1].

## Background
The CRP-GS framework was introduced in "Compressing 3D Gaussian Splatting via Cross-Representation Priors" [S1]. It addresses the redundancy in 3D Gaussian Splatting representations by modeling cross-representation priors at two levels: pairwise correspondence (COHS) and global shared patterns (SFA) [S1].

## Sources
[S1] Compressing 3D Gaussian Splatting via Cross-Representation Priors, https://doi.org/10.1109/tip.2026.3734453, fetched 2026-10-26
