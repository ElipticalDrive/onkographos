# Shape Completion Training

Also called: Decoder-based Shape Completion, Folding Grid Expansion for Shape Completion

## Overview
Shape Completion Training is a decoder-based method that predicts all 14 Gaussian attributes from partial input views without requiring target coordinates, using a fixed folding grid to expand coarse primitives into a dense Gaussian set [S1, unofficial]. It distinguishes itself from sibling methods by training the decoder directly with geometric and attribute losses rather than relying on per-scene optimization [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Partial input views with visibility masks indicating visible regions; no target coordinates are provided during training or inference [S1, unofficial].
*   **Output:** A set of 1,024 3D Gaussians, each defined by 14 attributes: mean position ($\mu \in \mathbb{R}^3$), covariance parameterized as scale ($s \in \mathbb{R}^3$) and rotation quaternion ($q \in \mathbb{R}^4$), opacity ($\alpha \in \mathbb{R}$), and DC spherical harmonics coefficients ($c \in \mathbb{R}^3$) [S1, unofficial].

**Data Structures:**
The method processes a list of primitives, initially predicting 256 coarse primitives which are expanded into 1,024 Gaussians via a fixed 2×2 folding grid [S1, unofficial]. Each Gaussian stores $\mu$ (3 floats), $s$ (3 floats), $q$ (4 floats, normalized), $\alpha$ (1 float), and $c$ (3 floats) [S1, unofficial].

**Algorithm Steps:**
1.  **Freeze Encoder:** Freeze a pretrained encoder and pair it with an identical decoder architecture [S1, unofficial].
2.  **Coarse Primitive Prediction:** Process input features through four Transformer layers (width 256, 8 heads) to predict 256 coarse primitive attributes [S1, unofficial].
3.  **Folding Grid Expansion:** Expand the 256 coarse primitives to 1,024 Gaussians using a fixed 2×2 folding grid [S1, unofficial].
4.  **Loss Computation:** Compute loss combining squared-$\ell_2$ Chamfer distance and nearest-neighbor attribute matching [S1, unofficial].
5.  **Optimization:** Optimize decoder parameters with AdamW for 80 epochs, keeping the encoder frozen [S1, unofficial].

**Formula:**
$$ \mathcal{L} = \mathcal{L}_{Chamfer}^{2} + \mathcal{L}_{NN} + 0.1 \left( \mathcal{L}_{L1}(\alpha, s, c) + \mathcal{L}_{sign\text{-}inv}(q) \right) $$
where $\alpha$ is opacity, $s$ is scale, $c$ is DC coefficients, and $q$ is rotation quaternion [S1, unofficial]. The aggregate attribute term is scaled by a weight of 0.1 and added to the total loss [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shape_completion_training(input_features, ground_truth_gaussians):
    # [G] Encoder is frozen; input_features is the output of the pretrained encoder backbone.
    # 1. Coarse Primitive Prediction
    # Decoder: 4 Transformer layers, width 256, 8 heads
    coarse_primitives = decoder_predict(input_features)  # Shape: [256, 14]
    
    # 2. Folding Grid Expansion
    gaussians = expand_folding_grid(coarse_primitives, grid_size=2)
    # gaussians shape: [1024, 14]
    # Attributes order: [mu_x, mu_y, mu_z, s_x, s_y, s_z, q_w, q_x, q_y, q_z, alpha, c_r, c_g, c_b]
    
    # 3. Loss Computation
    pred_pts = [g[:3] for g in gaussians]
    gt_pts = [g[:3] for g in ground_truth_gaussians]
    
    # Squared L2 Chamfer distance
    chamfer_loss = squared_l2_chamfer_distance(pred_pts, gt_pts)
    
    # Nearest-neighbor attribute matching
    nn_loss = nearest_neighbor_attribute_loss(gaussians, ground_truth_gaussians)
    
    # Attribute specific losses
    # Opacity (index 10), Scale (indices 3:6), DC Color (indices 11:14)
    attr_l1 = l1_loss([g[10] for g in gaussians], [g[10] for g in ground_truth_gaussians]) + \
              l1_loss([g[3:6] for g in gaussians], [g[3:6] for g in ground_truth_gaussians]) + \
              l1_loss([g[11:14] for g in gaussians], [g[11:14] for g in ground_truth_gaussians])
              
    # Rotation (indices 6:10): Sign-invariant quaternion similarity
    rot_loss = sign_invariant_quaternion_loss([g[6:10] for g in gaussians], [g[6:10] for g in ground_truth_gaussians])
    
    # Total Loss: aggregate attribute term weighted by 0.1
    total_loss = chamfer_loss + nn_loss + 0.1 * (attr_l1 + rot_loss)
    
    return total_loss

def decoder_predict(features):
    # [G] Standard decoder forward pass: 4 Transformer layers, width 256, 8 heads.
    # Returns coarse primitive attributes [256, 14].
    return [[0.0] * 14 for _ in range(256)]

def expand_folding_grid(coarse_primitives, grid_size):
    """Expands N coarse primitives into N * grid_size^2 Gaussians using a fixed grid."""
    N = len(coarse_primitives)
    expanded = []
    for i in range(grid_size):
        for j in range(grid_size):
            # [G] Offset scale not specified in sources; typically normalized to grid bounds
            offset_x = (i - (grid_size - 1) / 2) * 0.01
            offset_y = (j - (grid_size - 1) / 2) * 0.01
            primitive = coarse_primitives[i]
            expanded_primitive = primitive.copy()
            expanded_primitive[0] += offset_x
            expanded_primitive[1] += offset_y
            expanded.append(expanded_primitive)
    return expanded

def squared_l2_chamfer_distance(pred_pts, gt_pts):
    # [G] Standard Chamfer distance: mean squared min distance both ways
    dists_pred = sum(min(sum((p[k]-g[k])**2 for k in range(3)) for g in gt_pts) for p in pred_pts) / len(pred_pts)
    dists_gt = sum(min(sum((g[k]-p[k])**2 for k in range(3)) for p in pred_pts) for g in gt_pts) / len(gt_pts)
    return dists_pred + dists_gt

def nearest_neighbor_attribute_loss(pred_gaussians, gt_gaussians):
    # Match each predicted Gaussian to nearest GT Gaussian by position, then L2 on attributes
    pos_pred = [g[:3] for g in pred_gaussians]
    pos_gt = [g[:3] for g in gt_gaussians]
    indices = [min(range(len(pos_gt)), key=lambda k: sum((pos_pred[i][m]-pos_gt[k][m])**2 for m in range(3))) for i in range(len(pos_pred))]
    return sum(sum((pred_gaussians[i][k] - gt_gaussians[indices[i]][k])**2 for k in range(3, 14)) for i in range(len(pred_gaussians))) / (len(pred_gaussians) * 11)

def sign_invariant_quaternion_loss(pred_q, gt_q):
    # Quaternion similarity invariant to sign flip: min(||p-g||^2, ||p+g||^2)
    dist_neg = sum(sum((p[k]-g[k])**2 for k in range(4)) for p, g in zip(pred_q, gt_q)) / len(pred_q)
    dist_pos = sum(sum((p[k]+g[k])**2 for k in range(4)) for p, g in zip(pred_q, gt_q)) / len(pred_q)
    return min(dist_neg, dist_pos)

def l1_loss(pred, gt):
    return sum(abs(p - g) for p, g in zip(pred, gt)) / len(pred)
```

**Parameters:**
*   **Decoder Architecture:** 4 Transformer layers, width 256, 8 attention heads [S1, unofficial].
*   **Primitive Expansion:** 256 coarse primitives expanded to 1,024 Gaussians via a fixed 2×2 folding grid [S1, unofficial].
*   **Optimizer:** AdamW, learning rate $10^{-3}$, weight decay 0.05, 5 warm-up epochs, batch size 64 [S1, unofficial].
*   **Training Duration:** 80 epochs [S1, unofficial].
*   **Evaluation Visibility Ratios:** {0.3, 0.5, 0.7} [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Quaternion normalization is required to ensure valid rotations; sign-invariant loss handles sign ambiguity [S1, unofficial].
*   **Boundaries:** The folding grid expansion assumes a uniform distribution of primitives; non-uniform geometry may cause sampling artifacts [G].
*   **Degenerate Input:** The method relies on a frozen encoder; severe occlusion or out-of-distribution inputs may degrade feature extraction [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Performance:** Evaluated on 520 held-out objects at visible ratios {0.3, 0.5, 0.7} with three crop seeds [S1, unofficial]. Render metrics use the seed-0 decoder at 50% visibility and four fixed views per object [S1, unofficial].
*   **Strengths:** Not given in the sources. [G]
*   **Limitations:** Not given in the sources. [G]
*   **When to Use:** Not given in the sources. [G]
*   **When Not to Use:** Not given in the sources. [G]

## Background
Shape Completion Training was introduced in the context of Gaussian-JEPA (Joint-Embedding Predictive Learning for 3D Gaussian Splats) [S1, unofficial]. The method freezes pretrained encoders and pairs them with identical decoders, training the decoder directly with geometric and attribute losses to predict all Gaussian attributes without target coordinates [S1, unofficial]. It leverages a folding grid expansion technique to generate dense Gaussian sets from coarse predictions [S1, unofficial].

## Sources
[S1] Gaussian-JEPA: Joint-Embedding Predictive Learning for 3D Gaussian Splats, https://arxiv.org/abs/2608.15651v1, fetched 2026-10-26 (unofficial)
