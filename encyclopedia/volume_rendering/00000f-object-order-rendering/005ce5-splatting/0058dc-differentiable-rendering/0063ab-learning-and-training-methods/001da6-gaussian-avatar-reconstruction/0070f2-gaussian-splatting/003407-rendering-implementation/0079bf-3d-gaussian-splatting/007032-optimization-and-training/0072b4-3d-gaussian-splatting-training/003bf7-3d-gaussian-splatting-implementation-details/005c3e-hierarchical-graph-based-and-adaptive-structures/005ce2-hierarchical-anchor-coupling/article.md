# Hierarchical Anchor Coupling

Also called: Per-level hierarchical anchor coupling

## Overview
Hierarchical Anchor Coupling (HAC) is a module that establishes cross-level gradient pathways in structured 3D Gaussian splatting by aggregating context from adjacent octree levels and broadcasting a residual feature adjustment to all visible anchors at a specific level [S1, unofficial]. It solves the problem of feature isolation, where backpropagation graphs in anchor-based octree pipelines lack connections between features at level $l_i$ and those at adjacent levels $l_i \pm 1$ [S1, unofficial]. Unlike sibling methods that use per-anchor spatial lookups or explicit graph connectivity, HAC operates at a per-level granularity, invoking a shared adjustment function once per visible level to enforce implicit regularization against over-parameterization in dense, repetitive structures [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The set of visible anchors $V$ for a training camera, where each anchor $i \in V$ has an associated octree level $l_i$ and a base feature vector $f_i \in \mathbb{R}^d$ [S1, unofficial].
*   **Output:** Enhanced feature vectors $\hat{f}_i$ for all $i \in V$, which replace $f_i$ as input to the downstream Neural Gaussian decoding MLPs [S1, unofficial].

**Data Structures:**
*   **Visible Anchors Set $V$:** A collection of anchor indices visible to the current camera [S1, unofficial].
*   **Level Set $L_V$:** The set of unique octree levels present in $V$, defined as $L_V = \{l_i : i \in V\}$ [S1, unofficial].
*   **Level-Specific Anchor Sets $V_l$:** For each level $l \in L_V$, the subset of visible anchors at that level, $V_l = \{i \in V : l_i = l\}$ [S1, unofficial].
*   **Context Vectors:** $c^l_{self}, c^l_{par}, c^l_{chi} \in \mathbb{R}^d$ [S1, unofficial].
*   **Triplet Vector:** $t_l \in \mathbb{R}^{3d}$ [S1, unofficial].
*   **Adjustment Vector:** $\delta^l \in \mathbb{R}^d$ [S1, unofficial].
*   **MLP $g_\theta$:** A two-layer Multi-Layer Perceptron mapping $\mathbb{R}^{3d} \to \mathbb{R}^{32} \to \mathbb{R}^d$ with ReLU activation [S1, unofficial].

**Parameters:**
*   **Granularity:** Per-level (default) or Per-anchor. Per-level computes a shared $\delta_l$ for every visible level [S1, unofficial]. Per-anchor computes a distinct $\delta_i$ for every visible anchor [S1, unofficial].
*   **Aggregation Operators:** $A^{par}_l$ and $A^{chi}_l$ incorporate octree topology [S1, unofficial]. These are specified by the Structure-Aware Containment Aggregation (SACA) module [S1, unofficial].

**Numbered Steps:**
1.  Identify the set of octree levels present in the visible anchor set $V$, denoted $L_V = \{l_i : i \in V\}$ [S1, unofficial].
2.  For each level $l \in L_V$, identify the visible anchors at that level, $V_l = \{i \in V : l_i = l\}$ [S1, unofficial].
3.  Compute the self-context vector $c^l_{self}$ as the uniform mean of features in $V_l$:
    $$ c^l_{self} = \frac{1}{|V_l|} \sum_{i \in V_l} f_i $$
    [S1, unofficial]
4.  Compute the coarser-level context vector $c^l_{par}$ using the aggregation operator $A^{par}_l$ on features from the adjacent coarser level $l-1$:
    $$ c^l_{par} = A^{par}_l(\{f_i\}_{i \in V_{l-1}}) $$
    [S1, unofficial]
5.  Compute the finer-level context vector $c^l_{chi}$ using the aggregation operator $A^{chi}_l$ on features from the adjacent finer level $l+1$:
    $$ c^l_{chi} = A^{chi}_l(\{f_i\}_{i \in V_{l+1}}) $$
    [S1, unofficial]
6.  **Edge Case:** For boundary levels in $L_V$ lacking an adjacent coarser or finer level (e.g., $l-1 \notin L_V$ or $l+1 \notin L_V$), the corresponding context vector defaults to the self-context $c^l_{self}$ [S1, unofficial].
7.  Concatenate the three context vectors into a per-level triplet $t_l \in \mathbb{R}^{3d}$:
    $$ t_l = [c^l_{par}; c^l_{self}; c^l_{chi}] $$
    [S1, unofficial]
8.  Map the triplet to a level-wise adjustment $\delta^l$ using the MLP $g_\theta$:
    $$ \delta^l = g_\theta(t_l) $$
    [S1, unofficial]
9.  Broadcast the adjustment $\delta^l$ as a residual to all visible anchors at level $l$ to produce enhanced features:
    $$ \hat{f}_i = f_i + \delta^{l_i}, \quad \forall i \in V_l $$
    [S1, unofficial]
10. Replace original features $\{f_i\}_{i \in V}$ with enhanced features $\{\hat{f}_i\}_{i \in V}$ as input to the downstream Neural Gaussian decoding MLPs [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def concatenate(*vectors):
    """Standard vector concatenation along the last axis."""
    return np.concatenate(vectors, axis=-1)

def mlp_g_theta(x, W1, b1, W2, b2):
    """Two-layer MLP: R^{3d} -> R^{32} -> R^d with ReLU activation."""
    h = np.maximum(0, x @ W1 + b1)
    return h @ W2 + b2

def hierarchical_anchor_coupling(visible_anchors, features, levels, W1, b1, W2, b2):
    """
    visible_anchors: list of anchor indices i
    features: dict mapping i -> f_i (vector of size d)
    levels: dict mapping i -> l_i (integer octree level)
    W1, b1, W2, b2: weights for the shared two-layer MLP
    """
    # Step 1 & 2: Group anchors by level
    level_sets = {}
    for i in visible_anchors:
        l = levels[i]
        if l not in level_sets:
            level_sets[l] = []
        level_sets[l].append(i)
    
    visible_levels = sorted(level_sets.keys())
    enhanced_features = dict(features) # Copy base features
    
    # Step 3-9: Process each visible level
    for l in visible_levels:
        anchors_at_l = level_sets[l]
        
        # Step 3: Self-context
        c_self = sum(features[i] for i in anchors_at_l) / len(anchors_at_l)
        
        # Step 4: Coarser context (l-1)
        l_coarser = l - 1
        if l_coarser in level_sets:
            anchors_coarser = level_sets[l_coarser]
            # SACA aggregation operator A^par_l; implementation not provided in sources [S1, unofficial]
            c_par = np.mean([features[i] for i in anchors_coarser]) 
        else:
            # Edge case: boundary level defaults to self-context
            c_par = c_self
            
        # Step 5: Finer context (l+1)
        l_finer = l + 1
        if l_finer in level_sets:
            anchors_finer = level_sets[l_finer]
            # SACA aggregation operator A^chi_l; implementation not provided in sources [S1, unofficial]
            c_chi = np.mean([features[i] for i in anchors_finer])
        else:
            # Edge case: boundary level defaults to self-context
            c_chi = c_self
            
        # Step 7: Triplet
        t_l = concatenate(c_par, c_self, c_chi)
        
        # Step 8: Adjustment
        delta_l = mlp_g_theta(t_l, W1, b1, W2, b2)
        
        # Step 9: Broadcast
        for i in anchors_at_l:
            enhanced_features[i] = features[i] + delta_l
            
    return enhanced_features
```

**Subtopics:**
*   **Per-level vs Per-anchor Granularity:** Per-level computes one $\delta_l$ per visible level, scaling MLP cost with the number of visible levels [S1, unofficial]. Per-anchor computes a distinct $\delta_i$ per visible anchor via spatial lookup, scaling linearly with $|V|$ [S1, unofficial]. Per-level is preferred for dense repetitive structures (e.g., +1.06 dB on Building), while per-anchor is slightly better for simpler geometry (e.g., +0.21 dB on Rubble) [S1, unofficial].
*   **Structure-Aware Containment Aggregation (SACA):** A module that modulates the coarser and finer level aggregations using octree topology and binary/soft containment masks [S1, unofficial]. It is not part of the core HAC definition but is commonly integrated to refine fine-grained structure [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The MLP $g_\theta$ is invoked once per visible level, not once per visible anchor [S1, unofficial]. Computing level-wise means and broadcasting residuals is linear in the number of visible anchors $|V|$ [S1, unofficial]. A per-anchor alternative would cost linearly with $|V|$ for the MLP evaluation [S1, unofficial].
*   **Memory Complexity:** Adds 4,160 parameters via the shared two-layer MLP ($d=32$) [S1, unofficial]. Total parameter increment is below 0.1% [S1, unofficial].
*   **Performance:** On the Mill19-Building scene, HAC alone yields a PSNR improvement of +1.91 dB over the baseline [S1, unofficial]. When integrated into CityGS-X, it reaches 39.4 FPS versus 29.0 FPS for the baseline, reducing memory and the number of Neural Gaussians by roughly 35% [S1, unofficial]. Training time on Mill19-Building increases from 2h 15m (baseline) to 2h 22m with HAC alone, and to 2h 30m for the per-level variant on the full Mill19 dataset [S1, unofficial].
*   **Strengths:** Alleviates feature isolation [S1, unofficial]. Acts as an implicit regularizer against over-parameterization in dense structures [S1, unofficial]. Low parameter overhead [S1, unofficial]. Transferable to other backbones like Octree-GS and Proxy-GS [S1, unofficial].
*   **Limitations:** Relies on the availability of adjacent levels [S1, unofficial]. Boundary levels require default handling [S1, unofficial]. Performance gain varies by scene structure (per-level vs per-anchor) [S1, unofficial].
*   **When to use:** When using anchor-based octree pipelines (e.g., CityGS-X, Octree-GS, Proxy-GS) and feature isolation is a concern, particularly for scenes with dense, repetitive structures [S1, unofficial].
*   **When not to use:** For scenes with very simple geometry where per-anchor might be marginally better (+0.21 dB on Rubble) and training speed is critical, though per-level is still ~20% faster [S1, unofficial].

## Background
Hierarchical Anchor Coupling was introduced in the paper "TopoGS: Topology-Aware Anchor Feature Aggregation for Large-Scale 3D Gaussian Splatting" [S1, unofficial]. It is designed to address the lack of cross-level gradient pathways in existing anchor-based octree pipelines [S1, unofficial]. The method is integrated into the TopoGS framework and has been shown to be transferable to other structured 3D Gaussian Splatting backbones [S1, unofficial].

## Sources
[S1] TopoGS: Topology-Aware Anchor Feature Aggregation for Large-Scale 3D Gaussian Splatting, https://arxiv.org/abs/2609.27868, fetched 2026-10-30 (unofficial)
