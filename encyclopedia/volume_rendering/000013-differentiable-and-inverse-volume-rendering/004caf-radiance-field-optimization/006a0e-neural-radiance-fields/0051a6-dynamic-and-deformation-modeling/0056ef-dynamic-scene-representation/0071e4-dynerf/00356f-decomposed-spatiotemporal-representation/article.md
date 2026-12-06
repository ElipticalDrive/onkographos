# Decomposed Spatiotemporal Representation

Also called: NeRFPlayer Decomposition

## Overview
Decomposed Spatiotemporal Representation is a method for modeling dynamic scenes by categorizing volumetric space into static, deforming, and new areas, assigning each category a specialized neural field to optimize temporal consistency and computational efficiency [S1]. It sets itself apart from its parent [DyNeRF](7274-dynerf.md) and sibling [Dynamic Field Blending](9485-dynamic-field-blending.md) by explicitly separating the scene representation into three distinct semantic categories with dedicated feature fields, rather than relying on a single unified field with temporal embeddings or linear blending of opacity/radiance terms [S1, S1].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D spatial coordinate $p \in \mathbb{R}^3$ and a temporal coordinate $t \in \mathbb{R}$.
*   **Output:** A density $\sigma$ and a view-dependent color $c$ for the query point at time $t$.

**Data Structures**
The method utilizes four primary neural components:
1.  **Decomposition Field ($f$):** Maps $(p, t)$ to a probability distribution over three categories. Implemented as an explicitly cached feature volume $V_f$ and a small MLP decoder $D_f$ [S1].
    *   Output: Three probabilities $P_{static}, P_{deform}, P_{new}$ such that $\sum P_* = 1$.
2.  **Stationary Field ($s$):** Maps $(p)$ to a feature vector $v_{static}$. Used for static areas. Implemented as an explicitly cached feature volume $V_s$ and a tiny MLP [S1].
3.  **Deformation Field ($d$):** Maps $(p, t)$ to a displacement vector $\Delta p$. Implemented as a small MLP [S1].
4.  **Newness Feature Field ($n$):** Maps $(p, t)$ to a feature vector $v_{new}$. Implemented as an explicitly cached feature volume $V_n$ and a tiny MLP [S1].
5.  **View-Conditioned Network:** A lightweight MLP that takes the aggregated feature vector $v$ and view direction $v_{dir}$ to predict density $\sigma$ and color $c$.

**Numbered Steps**
1.  **Query Decomposition:** For a query point $p$ at time $t$, compute the category probabilities using the decomposition field:
    $$ [P_{static}, P_{deform}, P_{new}] = f(p, t) $$
2.  **Feature Extraction:** Compute the feature vectors for each category:
    *   $v_{static} = s(p)$
    *   $v_{deform} = d(p, t)$. Note: The deformation field outputs a displacement $\Delta p$. The deformed point $p' = p + \Delta p$ is typically queried in the canonical space (e.g., the static field) to retrieve features, or the field itself outputs the feature directly. The source states $d(p,t) \rightarrow (\Delta p)$ and "deformed point $p + \Delta p$ is sent as the query point into a predefined canonical space (e.g., the static field s)" [S1]. However, step 3 in the notes says "collect the outputs from the above fields... $v_{deform}$". We assume $v_{deform}$ is the feature associated with the deformed state, or the deformation field outputs the feature directly. Given the note "output of the fields mentioned above (s, n) to be feature vectors... and denote the output feature vector as $v_{static}, v_{deform}, v_{new}$", we treat $d$ as producing $v_{deform}$ directly for the aggregation step, or the displacement is used internally. The most consistent interpretation with "expected feature vector" is that all three fields output feature vectors. Let's follow the note: $d(p,t)$ outputs $v_{deform}$.
    *   $v_{new} = n(p, t)$
3.  **Feature Aggregation:** Compute the expected feature vector $v$ by weighting the category features by their probabilities:
    $$ v = P_{static} v_{static} + P_{deform} v_{deform} + P_{new} v_{new} $$
4.  **Radiance Prediction:** Pass the aggregated feature vector $v$ and the view direction $v_{dir}$ to the lightweight view-conditioned network to predict density $\sigma$ and color $c$.

**Formulas**
*   **Regularization Loss:** To encourage static background and penalize new content (assuming most points are static or deforming):
    $$ L_{reg} = \alpha P_{deform} + P_{new} $$
    where $P_* = \frac{1}{|R_p|} \sum_{p \in R_p} P_*(p)$ is the average probability of points in the batch $R_p$, and $\alpha$ is a weighting parameter [S1].
*   **Total Loss:**
    $$ L = L_{rec} + \lambda L_{reg} $$
    where $L_{rec}$ is the reconstruction loss and $\lambda$ is a balancing hyper-parameter [S1].

**Parameters**
*   **Threshold $\tau$:** If $P_* < \tau$, set $v_* = 0$ and skip the field forwarding for efficiency. Default value: $0.001$ [S1].
*   **$\alpha$:** Weight for the ratio of deforming to new in regularization. Tunable parameter [S1].
*   **$\lambda$:** Balancing hyper-parameter for total loss. Tunable parameter [S1].

**Edge Cases and Pitfalls**
*   **Precision:** The decomposition probabilities must sum to 1. Numerical instability in the softmax or normalization of $f$'s output should be handled.
*   **Boundaries:** The threshold $\tau$ prevents unnecessary computation for negligible categories. Setting $\tau$ too high may discard valid dynamic content; too low may retain noise.
*   **Degenerate Input:** If a point is purely static, $P_{deform}$ and $P_{new}$ should be near zero. The model relies on the assumption that new content is sparse compared to static/deforming content [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decomposed_spatiotemporal_render(p, t, view_dir, fields, threshold=0.001):
    """
    p: (3,) spatial coordinate
    t: scalar time coordinate
    view_dir: (3,) view direction
    fields: dict containing 'f', 's', 'd', 'n', 'decoder'
    threshold: float, skip threshold for probabilities
    """
    # 1. Decomposition
    probs = fields['f'](p, t) # Returns [P_static, P_deform, P_new]
    P_static, P_deform, P_new = probs
    
    # 2. Feature Extraction with Thresholding
    v_static = None
    v_deform = None
    v_new = None
    
    if P_static >= threshold:
        v_static = fields['s'](p)
    else:
        v_static = torch.zeros_like(fields['s'](p)) # [G] Zero vector if skipped
        
    if P_deform >= threshold:
        # Note: Source says d(p,t) -> (Delta p) and deformed point is queried in canonical space.
        # However, aggregation step uses v_deform. We assume d outputs feature vector directly 
        # or the displacement is used to fetch from a canonical feature grid.
        # Given the note "output... to be feature vectors... v_deform", we call d as feature extractor.
        v_deform = fields['d'](p, t)
    else:
        v_deform = torch.zeros_like(fields['d'](p, t))
        
    if P_new >= threshold:
        v_new = fields['n'](p, t)
    else:
        v_new = torch.zeros_like(fields['n'](p, t))
        
    # 3. Aggregation
    v = P_static * v_static + P_deform * v_deform + P_new * v_new
    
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
*   (No other children listed in the prompt for this specific node, but the parent DyNeRF has other children not listed here. This section is empty as per instructions if no children are provided for *this* article specifically, but the prompt lists children for the *tree*. The prompt says "Children (for Subtopics): ... Dynamic Field Blending". So only one child.)

## Operating characteristics
*   **Time Complexity:** Rendering time depends on the number of active fields per point. With thresholding, points in static regions only query the static field, reducing computation. Deforming and new areas require additional field queries.
*   **Memory Complexity:** Higher than single-NeRF due to multiple feature volumes ($V_f, V_s, V_n$) and MLPs. However, static areas can use highly compressed feature volumes since they are time-invariant [S1].
*   **Strengths:** Maintains temporal consistency by modeling different temporal patterns separately. Saves computation by not modeling static background with time-varying fields. Handles rigid/non-rigid deformation and emerging content explicitly [S1].
*   **Limitations:** Requires training a decomposition field, which adds complexity. Performance depends on the accuracy of the decomposition probabilities.
*   **When to use:** Dynamic scenes with distinct static backgrounds, deforming objects, and emerging content. When temporal consistency and efficiency are critical.
*   **When not to use:** Simple dynamic scenes with minimal changes, or where memory is extremely constrained and multiple feature volumes are prohibitive.

## Background
The method was introduced in "NeRFPlayer: A Streamable Dynamic Scene Representation with Decomposed Neural Radiance Fields" by the authors of [S1] in 2023. It builds on the assumption that different areas in a dynamic scene have different temporal changing patterns, allowing for specialized representations [S1]. It addresses the limitations of single-field dynamic NeRFs like [DyNeRF](7274-dynerf.md) by explicitly decomposing the scene into static, deforming, and new components [S1].

## Sources
[S1] NeRFPlayer: A Streamable Dynamic Scene Representation with Decomposed Neural Radiance Fields, https://doi.org/10.1109/tvcg.2023.3247082, fetched 2026-10-26
