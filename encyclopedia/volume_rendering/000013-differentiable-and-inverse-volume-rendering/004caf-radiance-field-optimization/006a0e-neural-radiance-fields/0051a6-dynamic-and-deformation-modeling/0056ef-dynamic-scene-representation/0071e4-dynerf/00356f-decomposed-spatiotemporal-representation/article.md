# Decomposed Spatiotemporal Representation

Also called: NeRFPlayer Decomposition

## Overview
Decomposed Spatiotemporal Representation is a method for modeling dynamic scenes by categorizing volumetric space into static, deforming, and new areas, assigning each category a specialized neural field to optimize temporal consistency and computational efficiency [S1]. It sets itself apart from its parent [DyNeRF](7274-dynerf.md) and sibling [Dynamic Field Blending](9485-dynamic-field-blending.md) by explicitly separating the scene representation into three distinct semantic categories with dedicated feature fields, rather than relying on a single unified field with temporal embeddings or linear blending of opacity/radiance terms [S1, S1].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D spatial coordinate $p \in \mathbb{R}^3$ and a temporal coordinate $t \in \mathbb{R}$ [S1].
*   **Output:** A density $\sigma$ and a view-dependent color $c$ for the query point at time $t$ [S1].

**Data Structures**
The method utilizes four primary neural components [S1].
1.  **Decomposition Field ($f$):** Maps $(p, t)$ to a probability distribution over three categories, implemented as an explicitly cached feature volume $V_f$ and a small MLP decoder $D_f$ [S1]. Output: Three probabilities $P_{static}, P_{deform}, P_{new}$ summing to 1 [S1].
2.  **Stationary Field ($s$):** Maps $(p)$ to a feature vector $v_{static}$ for static areas, implemented as an explicitly cached feature volume $V_s$ and a tiny MLP [S1].
3.  **Deformation Field ($d$):** Maps $(p, t)$ to a displacement vector $\Delta p$, implemented as a small MLP [S1].
4.  **Newness Feature Field ($n$):** Maps $(p, t)$ to a feature vector $v_{new}$, implemented as an explicitly cached feature volume or MLP [S1].
5.  **View-Conditioned Network:** A lightweight MLP that takes the aggregated feature vector $v$ and view direction $v_{dir}$ to predict density $\sigma$ and color $c$ [S1].

**Numbered Steps**
1.  **Query Decomposition:** For a query point $p$ at time $t$, compute the category probabilities using the decomposition field: $[P_{static}, P_{deform}, P_{new}] = f(p, t)$ [S1].
2.  **Feature Extraction:** Compute the feature vectors for each category: $v_{static} = s(p)$, $v_{deform} = d(p, t)$, and $v_{new} = n(p, t)$ [S1]. Note that the deformation field outputs a displacement $\Delta p$, and the deformed point $p + \Delta p$ is typically queried in a predefined canonical space (e.g., the static field) to retrieve features, though the aggregation step treats $d$ as producing $v_{deform}$ directly [S1].
3.  **Feature Aggregation:** Compute the expected feature vector $v$ by weighting the category features by their probabilities: $v = P_{static} v_{static} + P_{deform} v_{deform} + P_{new} v_{new}$ [S1].
4.  **Radiance Prediction:** Pass the aggregated feature vector $v$ and the view direction $v_{dir}$ to the lightweight view-conditioned network to predict density $\sigma$ and color $c$ [S1].

**Formulas**
*   **Regularization Loss:** To encourage static background and penalize new content (assuming most points are static or deforming): $L_{reg} = \alpha P_{deform} + P_{new}$, where $P_* = \frac{1}{|R_p|} \sum_{p \in R_p} P_*(p)$ is the average probability of points in the batch $R_p$, and $\alpha$ is a tunable parameter weighting the ratio of deforming to new [S1].
*   **Total Loss:** $L = L_{rec} + \lambda L_{reg}$, where $L_{rec}$ is the reconstruction loss and $\lambda$ is a balancing hyper-parameter [S1].

**Parameters**
*   **Threshold $\tau$:** If $P_* < \tau$, set $v_* = 0$ and skip the field forwarding for efficiency, with a default value of $0.001$ [S1].
*   **$\alpha$:** Weight for the ratio of deforming to new in regularization [S1].
*   **$\lambda$:** Balancing hyper-parameter for total loss [S1].

**Edge Cases and Pitfalls**
*   **Precision:** The decomposition probabilities must sum to 1 [G].
*   **Boundaries:** The threshold $\tau$ prevents unnecessary computation for negligible categories [S1].
*   **Degenerate Input:** If a point is purely static, $P_{deform}$ and $P_{new}$ should be near zero, relying on the assumption that new content is sparse compared to static or deforming content [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def zeros_like(x):
    """Returns a zero vector of the same shape as x."""
    return [0.0] * len(x)

def decomposed_spatiotemporal_render(p, t, view_dir, fields, threshold=0.001):
    """
    p: (3,) spatial coordinate
    t: scalar time coordinate
    view_dir: (3,) view direction
    fields: dict containing 'f', 's', 'd', 'n', 'decoder'
    threshold: float, skip threshold for probabilities
    """
    # 1. Decomposition
    probs = fields['f'](p, t)
    P_static, P_deform, P_new = probs
    
    # 2. Feature Extraction with Thresholding
    v_static = fields['s'](p) if P_static >= threshold else zeros_like(fields['s'](p))
    v_deform = fields['d'](p, t) if P_deform >= threshold else zeros_like(fields['d'](p, t))
    v_new = fields['n'](p, t) if P_new >= threshold else zeros_like(fields['n'](p, t))
        
    # 3. Aggregation
    v = [P_static * v_static[i] + P_deform * v_deform[i] + P_new * v_new[i] for i in range(len(v_static))]
    
    # 4. Radiance Prediction
    sigma, color = fields['decoder'](v, view_dir)
    
    return sigma, color

def compute_loss(probs_batch, alpha, lambda_reg, reconstruction_loss):
    """
    probs_batch: list of [P_static, P_deform, P_new] for each point in batch
    alpha: float, weight for deforming
    lambda_reg: float, weight for regularization
    reconstruction_loss: scalar, L_rec
    """
    # Average probabilities
    P_deform_avg = sum(p[1] for p in probs_batch) / len(probs_batch)
    P_new_avg = sum(p[2] for p in probs_batch) / len(probs_batch)
    
    # Regularization Loss
    L_reg = alpha * P_deform_avg + P_new_avg
    
    # Total Loss
    L = reconstruction_loss + lambda_reg * L_reg
    
    return L
```

## Subtopics

### [Dynamic Field Blending](9485-dynamic-field-blending.md)
Blends static and dynamic predictions linearly based on learned weights. Choose when explicit semantic segmentation into static/deform/new is not required or when simpler blending suffices.

## Operating characteristics
*   **Time Complexity:** Rendering time depends on the number of active fields per point, with thresholding reducing computation for static regions [S1].
*   **Memory Complexity:** Higher than single-NeRF due to multiple feature volumes ($V_f, V_s, V_n$) and MLPs [S1].
*   **Strengths:** Maintains temporal consistency by modeling different temporal patterns separately and saves computation by not modeling static background with time-varying fields [S1].
*   **Limitations:** Requires training a decomposition field, which adds complexity, and performance depends on the accuracy of the decomposition probabilities [S1].
*   **When to use:** Dynamic scenes with distinct static backgrounds, deforming objects, and emerging content where temporal consistency and efficiency are critical [S1].
*   **When not to use:** Simple dynamic scenes with minimal changes or where memory is extremely constrained [G].

## Background
The method was introduced in "NeRFPlayer: A Streamable Dynamic Scene Representation with Decomposed Neural Radiance Fields" in 2023 [S1]. It builds on the assumption that different areas in a dynamic scene have different temporal changing patterns, allowing for specialized representations [S1]. It addresses the limitations of single-field dynamic NeRFs like [DyNeRF](7274-dynerf.md) by explicitly decomposing the scene into static, deforming, and new components [S1].

## Sources
[S1] NeRFPlayer: A Streamable Dynamic Scene Representation with Decomposed Neural Radiance Fields, https://doi.org/10.1109/tvcg.2023.3247082, fetched 2026-10-26
