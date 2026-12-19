# Contribution-based Pruning

Also called: Contribution Pruning, Contribution-Prune

## Overview
Contribution-based Pruning is a density control strategy in 3D Gaussian Splatting that removes redundant Gaussian primitives by jointly evaluating their opacity and spatial scale attributes [S3, unofficial]. It solves the problem of excessive Gaussian counts generated during densification, conserving computational resources and ensuring precise scene representation [S1]. Unlike [Opacity Pruning](14627-opacity-pruning.md), which relies solely on transparency, or [Size-based Pruning](17737-size-based-pruning.md), which looks only at geometric extent, this method requires a Gaussian to be both low-opacity and small-scale to be considered insignificant, balancing rendering quality and computational efficiency [S3, unofficial].

## How it works
**Inputs:** The set of active 3D Gaussians $\mathcal{G}$, each defined by position, covariance (scale/orientation), opacity $\alpha$, and spherical harmonics coefficients [S3, unofficial]. Training iteration counter $t$ [S3, unofficial].
**Outputs:** A pruned set of Gaussians $\mathcal{G}_{\text{new}} \subset \mathcal{G}$ [S3, unofficial].

**Data Structures:**
* $\mathcal{G}$: List of Gaussian primitives [S3, unofficial].
* $V_g$: Integer vote counter for each Gaussian $g \in \mathcal{G}$, initialized to 0 [S3, unofficial].
* $\tau$: Quantile threshold parameter (typically 0.2) [S3, unofficial].
* $I_{\text{prune}}$: Pruning interval (number of iterations between pruning checks) [S3, unofficial].
* $v$: Vote threshold multiplier [S3, unofficial].

**Steps:**
1. **Compute Attributes:** For each Gaussian $g \in \mathcal{G}$ at iteration $t$, retrieve its current opacity $o_g$ and its maximum scale $s_{\max}(g)$ across all dimensions of its covariance matrix [S3, unofficial].
2. **Identify Candidates:** Calculate the $\tau$-quantile of opacities $Q_\tau(o)$ and maximum scales $Q_\tau(s_{\max})$ across the entire set $\mathcal{G}$ [S3, unofficial].
   * Define opacity candidates: $\mathcal{C}_{\text{opacity}}^{(t)} = \{g \in \mathcal{G} \mid o_g < Q_\tau(o)\}$ [S3, unofficial].
   * Define scale candidates: $\mathcal{C}_{\text{scale}}^{(t)} = \{g \in \mathcal{G} \mid s_{\max}(g) < Q_\tau(s_{\max})\}$ [S3, unofficial].
   * Determine pruning candidates as the intersection: $\mathcal{C}_{\text{prune}}^{(t)} = \mathcal{C}_{\text{opacity}}^{(t)} \cap \mathcal{C}_{\text{scale}}^{(t)}$ [S3, unofficial].
3. **Accumulate Votes:** For each Gaussian $g$, update its vote count using the indicator function $\mathbf{1}_{\{\cdot\}}$ [S3, unofficial].
4. **Prune (Conditional):** If the current iteration $t$ is a multiple of $I_{\text{prune}}$, remove all Gaussians $g$ where $V_g^{(t)} > I_{\text{prune}} \cdot v$ [S3, unofficial]. The updated set is $\mathcal{G}_{\text{new}} = \mathcal{G} \setminus \{g \mid V_g^{(t)} > I_{\text{prune}} \cdot v\}$ [S3, unofficial].

**Formulas:**
* Candidate sets: $\mathcal{C}_{\text{opacity}}^{(t)} = \{g \in \mathcal{G} \mid o_g < Q_\tau(o)\}$ and $\mathcal{C}_{\text{scale}}^{(t)} = \{g \in \mathcal{G} \mid s_{\max}(g) < Q_\tau(s_{\max})\}$, where $Q_\tau(\cdot)$ denotes the $\tau$-quantile operator [S3, unofficial].
* Pruning candidates: $\mathcal{C}_{\text{prune}}^{(t)} = \mathcal{C}_{\text{opacity}}^{(t)} \cap \mathcal{C}_{\text{scale}}^{(t)}$ [S3, unofficial].
* Vote update: $V_g^{(t+1)} = V_g^{(t)} + \mathbf{1}_{\{g \in \mathcal{C}_{\text{prune}}^{(t)}\}}$, where $\mathbf{1}$ is the indicator function [S3, unofficial].
* Pruning condition: Gaussians are removed when $V_g^{(t)} > I_{\text{prune}} \cdot v$ [S3, unofficial].

**Parameters:**
* $\tau$: Pruning threshold quantile. Typical value: 0.2 [S3, unofficial]. A larger $\tau$ results in more aggressive pruning [S3, unofficial].
* $I_{\text{prune}}$: Pruning interval. Typical value: 1000 iterations [S3, unofficial].
* $v$: Vote threshold. Typical value: 0.6 [S3, unofficial].

**Edge Cases and Pitfalls:**
* **Early Training Noise:** Pruning candidates may fluctuate significantly during early training. Immediate removal can destabilize optimization. The vote accumulation mechanism mitigates this by requiring consistent low contribution over multiple intervals [S3, unofficial].
* **Single-Criterion Failure:** Pruning based solely on opacity or scale leads to substantial performance degradation compared to the joint criterion [S3, unofficial].
* **Excessive Size:** Some implementations also explicitly eliminate Gaussians that are excessively large in world-space or view-space, in addition to low opacity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def contribution_based_pruning(G, t, tau, I_prune, v):
    """
    G: List of Gaussian objects, each having attributes .opacity and .max_scale, and .vote_count
    t: Current training iteration
    tau: Quantile threshold (e.g., 0.2)
    I_prune: Pruning interval (e.g., 1000)
    v: Vote threshold multiplier (e.g., 0.6)
    """
    if not G:
        return G

    # Step 1 & 2: Identify candidates
    opacities = [g.opacity for g in G]
    max_scales = [g.max_scale for g in G]
    
    # Calculate tau-quantiles
    q_opacity = quantile(opacities, tau)
    q_scale = quantile(max_scales, tau)
    
    # Mark candidates efficiently
    is_candidate = set()
    for g in G:
        if g.opacity < q_opacity and g.max_scale < q_scale:
            is_candidate.add(id(g))
            
    # Step 3: Accumulate votes
    for g in G:
        if id(g) in is_candidate:
            g.vote_count += 1
            
    # Step 4: Prune if interval reached
    if t > 0 and t % I_prune == 0:
        threshold = I_prune * v
        G_new = [g for g in G if g.vote_count <= threshold]
        return G_new
        
    return G

def quantile(values, tau):
    """Helper to compute the tau-quantile of a list of numbers."""
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    index = tau * (n - 1)
    lower = int(index)
    upper = lower + 1
    if upper >= n:
        return sorted_vals[-1]
    weight = index - lower
    return sorted_vals[lower] * (1 - weight) + sorted_vals[upper] * weight
```

## Subtopics

### Accumulated Vote Pruning
A variant that explicitly mitigates noisy fluctuations in opacity or scale during early training by accumulating votes for Gaussians selected as pruning candidates, rather than removing them immediately [S3, unofficial]. It uses the same candidate identification logic but enforces removal only when the accumulated vote count $V_g^{(t)}$ exceeds $I_{\text{prune}} \cdot v$ [S3, unofficial]. This prevents premature deletion of Gaussians that might recover or stabilize [S3, unofficial].

### Distribution-based Pruning
A strategy that restricts pruning to the initial phase of training (e.g., first 25k iterations) to prevent excessive removal during later stages where fine details are critical [S3, unofficial]. It uses specific parameters: $I_{\text{prune}} = 1000$, $v = 0.6$, and $\tau = 0.2$ [S3, unofficial]. This ensures that the model retains representation capacity for high-frequency details while reducing unnecessary primitives in early, coarse reconstruction [S3, unofficial].

### θ+Opacity Rule Pruning
A pruning rule used in large-scale city exports that localizes sacrifice based on coverage redundancy and opacity [S4, unofficial]. It serves as a complementary export to score-based methods [S4, unofficial]. While score-based exports dominate PSNR at 10% budget, the θ+opacity rule achieves the best LPIPS scores at extreme budgets (e.g., 0.547 vs 0.557 for score export at 10%), consistent with its design of removing perceptually redundant mass [S4, unofficial].

### Iterative Pruning
Removes Gaussian points in multiple sequential iterations (e.g., Iter1-Iter4) to reduce model size while maintaining visual quality [S5]. Each iteration removes a fraction of points (e.g., 40% in early iterations, 20% in later ones) followed by fine-tuning [S5]. This allows the method to adapt to the remaining point distribution, achieving an 87% reduction in points with only a 0.23 dB average PSNR drop [S5].

### GTC-guided Shrinking
A strategy that prunes Gaussian-tile pairs based on a Gaussian Tile Contribution (GTC) metric, guided by a scaling factor $\lambda_G$ (typical value 0.2) [S6, unofficial]. Unlike fixed thresholds, it uses a scene-adaptive threshold determined by the GTC metric [S6, unofficial]. It preserves high-frequency regions (dense, structurally meaningful Gaussians) while removing redundant pairs in low-frequency regions (roads, sand) [S6, unofficial]. A pitfall is visible tile boundaries in low-frequency regions as $\lambda_G$ increases, due to the removal of Gaussians that provided smooth inter-tile blending [S6, unofficial].

### Greedy Selection
A selection algorithm that deletes Gaussians one by one, choosing the one that causes the smallest increase in the unpenalized deletion cost, until the target count is reached [S7, unofficial]. It calculates the cost increment for retaining member $j$ as $\Delta_{\text{add}}(j) = 2(Rz)_j + R_{jj}$, where $R$ is a relevance matrix and $z$ is the deletion vector [S7, unofficial]. It satisfies the count constraint by construction without requiring a count penalty coefficient [S7, unofficial].

### Spatial Gaussian Allocation Analysis
An analysis of where Gaussians are redistributed by occlusion-aware filters, comparing occlusion-blind count, occlusion-aware count, and average-contribution criteria [S2, unofficial]. It shows that contribution-based criteria concentrate Gaussians on central, visible regions, using more Gaussians (0.97M vs 0.73M) but potentially improving quality in key areas [S2, unofficial].

### Opacity + Gradient Based Pruning
A combined strategy applying both opacity-based and gradient-based pruning to effectively remove floaters and redundant Gaussians [S8]. Used by methods like Trimming the Fat and ELMGS, it trims 75% of Gaussians while maintaining high visual quality [S8].

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources.
**Measured Performance:** On the baseline Mobile-GS (0.56M Gaussians, 27.22 PSNR, 109 FPS), applying pruning with threshold 0.2 reduces Gaussians to 0.47M, maintains 27.12 PSNR, and increases FPS to 127 [S3, unofficial]. In large-scale scenes, GTC-guided shrinking yields a 20% FPS improvement with only 1% PSNR degradation [S6, unofficial].
**Scaling:** The method scales well to mobile devices and large-scale scenes by reducing the number of primitives processed per frame [S3, unofficial]. It can be seamlessly integrated with other pruning methods like MaskGaussian and Mini-Splatting to further reduce points [S3, unofficial].
**Strengths and Limitations:** Strengths include balancing rendering quality and computational efficiency by jointly considering opacity and scale [S3, unofficial]. It effectively removes "floaters" and redundant primitives [S1]. Limitations include the risk of visible artifacts (e.g., tile boundaries) if the shrinking is too aggressive in low-frequency regions [S6, unofficial]. Pruning solely on one attribute (opacity or scale) degrades performance [S3, unofficial].
**When to Use:** Use when computational resources are constrained (e.g., mobile devices, real-time rendering) and the scene has significant redundancy [S3, unofficial]. Use when floaters or excessively large/small Gaussians are present [S1].
**When Not to Use:** Avoid during the final stages of training if fine detail preservation is critical, unless using distribution-based restrictions [S3, unofficial]. Avoid if the scene is extremely low-frequency and smooth, as aggressive pruning may reveal tile boundaries [S6, unofficial].

## Background
Originating from the need to optimize 3D Gaussian Splatting for mobile and real-time applications, Contribution-based Pruning was introduced in Mobile-GS [S3, unofficial]. It addresses the high memory and computational costs of dense Gaussian representations [S1]. The method builds on the insight that opacity reflects visibility and scale captures spatial influence, requiring both to be low for a Gaussian to be considered insignificant [S3, unofficial]. It has been integrated into various downstream optimization and compression pipelines [S8].

## Sources
[S1] A Survey on 3D Gaussian Splatting, https://doi.org/10.1145/3807511, fetched 2026-10-27
[S2] Counting Contributions, Not Views: Occlusion-Aware Densification for 3D Gaussian Splatting, https://arxiv.org/abs/2610.27108, fetched 2026-10-26 (unofficial)
[S3] Mobile-GS: Real-time Gaussian Splatting for Mobile Devices, https://doi.org/10.48550/arXiv.2603.11531, fetched 2026-10-29 (unofficial)
[S4] Budgeted-GS: Real-Time Large-Scale Gaussian Splatting via Factoring LOD, https://arxiv.org/abs/2610.03162, fetched 2026-10-29 (unofficial)
[S5] A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3683714, fetched 2026-10-27
[S6] FilterGS: Traversal-Free Parallel Filtering and Adaptive Shrinking for Large-Scale LoD 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2603.23891, fetched 2026-10-29 (unofficial)
[S7] SplatQ: Interaction-Aware Pruning of 3D Gaussian Splatting via Quadratic Selection, https://arxiv.org/abs/2610.13503, fetched 2026-10-29 (unofficial)
[S8] Compression in 3D Gaussian Splatting: A Survey of Methods, Trends, and Future Directions, https://doi.org/10.1109/TCSVT.2026.3676048, fetched 2026-10-26
