# Adaptive Residual Vector Quantization (ARQ) with Context-Guided Recovery

Also called: ARQEC, Adaptive Residual Vector Quantization (ARQ) with Context-Guided Recovery and Attribute Adaptation, Adaptive-Depth RVQ

## Overview
Adaptive Residual Vector Quantization (ARQ) with Context-Guided Recovery is a compression method for 3D Gaussian Splatting (3DGS) that compresses high-dimensional anchor features using three-stage residual vector quantization (RVQ) with per-anchor adaptive depth, recovers features using spatial context, and refines quantized offsets and scaling using an attribute adapter [S1, unofficial]. It builds on [Residual Vector Quantization (R-VQ)](12711-residual-vector-quantization-r-vq.md) by allowing each anchor to select its own quantization depth (1, 2, or 3 stages) based on a local rate-distortion cost, rather than using a fixed depth for all anchors [S1, unofficial]. It differs from [Two-Stage Vector Quantization (VQ) for SH-AC](19632-two-stage-vector-quantization-vq-for-sh-ac.md) by applying adaptive depth selection and context-guided refinement to the full anchor feature set (including offsets and scaling) rather than separating coarse and fine quantization for Spherical Harmonic coefficients alone [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Pre-trained anchor-based 3DGS representation. For each anchor $i \in \{1, \dots, N_a\}$, the input attributes are: Position $\mathbf{x}_i \in \mathbb{R}^3$, Feature $\mathbf{f}_i^{Tea} \in \mathbb{R}^{D_f}$ (high-dimensional anchor feature), Scaling $\mathbf{s}_i^{Tea} \in \mathbb{R}^6$, Offsets $\mathbf{O}_i^{Tea} \in \mathbb{R}^{K \times 3}$ (K local offsets), and Decoded spatial hash grid $\mathcal{H}$ from the base representation [S1, unofficial].
*   **Output:** Compressed bitstream containing Quantization depth symbols $d_i \in \{1, 2, 3\}$ for each anchor, RVQ indices $\mathbf{z}_i = (z_i^{(1)}, \dots, z_i^{(d_i)})$ for active stages, and Entropy-coded symbols using arithmetic coding [S1, unofficial].

**Data Structures:**
*   **Codebooks:** $\mathbf{C}^{(l)} \in \mathbb{R}^{M_l \times D_f}$ for stage $l \in \{1, 2, 3\}$, where $M_l$ is the number of codewords [S1, unofficial].
*   **Spatial Hash Grid:** $\mathcal{H}$, shared by all anchors, used for context interpolation [S1, unofficial].
*   **Depth Mask:** $m_i^{(l)} = \mathbb{I}[d_i \geq l]$, a binary indicator for whether stage $l$ is active for anchor $i$ [S1, unofficial].

**Parameters:**
*   **Quantization Depth:** $d_i \in \{1, 2, 3\}$, assigned per anchor [S1, unofficial].
*   **Beam Search Candidates:** $K_{dist}$ (Euclidean distance candidates), $K_{prob}$ (probability candidates) [S1, unofficial].
*   **Rate-Distortion Weights:** $\lambda_f^{RD}, \lambda_O, \lambda_S$ for feature, offset, and scaling errors [S1, unofficial].
*   **Depth Penalty:** $\lambda_{depth}$, controlling the rate penalty of an additional RVQ stage [S1, unofficial].
*   **Stability Epsilon:** $\epsilon > 0$ (small constant, e.g., $10^{-8}$) [S1, unofficial].

**Numbered Steps:**

1.  **Initialization:** For each anchor $i$, initialize the residual $\mathbf{r}_i^{(0)} = \mathbf{f}_i^{Tea}$ [S1, unofficial].
2.  **Context Interpolation:** Compute spatial context $\mathbf{h}_i$ by interpolating from the decoded spatial hash grid $\mathcal{H}$ at position $\mathbf{x}_i$:
    $$ \mathbf{h}_i = \text{Interp}(\mathbf{x}_i, \mathcal{H}) $$
    [S1, unofficial]
3.  **Stage-wise Beam Search (for each depth $d \in \{1, 2, 3\}$):**
    *   For each stage $l \in \{1, \dots, d\}$:
        *   Find the nearest neighbor index:
            $$ z_{i,\text{NN}}^{(l)} = \arg \min_{k \in \{1, \dots, M_l\}} \left\| \mathbf{r}_i^{(l-1)} - \mathbf{C}^{(l)}[k] \right\|_2^2 $$
            [S1, unofficial]
        *   Select candidate codewords from the union of $K_{dist}$ entries with smallest Euclidean distance to $\mathbf{r}_i^{(l-1)}$ and $K_{prob}$ entries with highest conditional probability $p_l(\cdot | \mathbf{h}_i, \mathbf{e}(d_i), \mathbf{z}_i^{(<l)})$ [S1, unofficial].
        *   Expand partial paths and prune the beam to limit search complexity [S1, unofficial].
        *   Update residual: $\mathbf{r}_i^{(l)} = \mathbf{r}_i^{(l-1)} - \mathbf{q}_i^{(l)}$, where $\mathbf{q}_i^{(l)} = \mathbf{C}^{(l)}[z_i^{(l)}]$ [S1, unofficial].
    *   Store the best index path $\mathbf{z}_i$ for depth $d$ in set $\mathcal{B}_i(d)$ [S1, unofficial].
4.  **Attribute Adaptation (Context Refiner):**
    *   Construct input vector $\mathbf{u}_i$ by concatenating masked quantized codewords, spatial context, and depth embedding:
        $$ \mathbf{u}_i = \left[ m_i^{(1)} \mathbf{q}_i^{(1)}, m_i^{(2)} \mathbf{q}_i^{(2)}, m_i^{(3)} \mathbf{q}_i^{(3)}, \mathbf{h}_i, \mathbf{e}(d_i) \right] $$
        [S1, unofficial]
    *   The Context Refiner recovers the anchor feature $\hat{\mathbf{f}}_i^{Stu}$ from $\mathbf{u}_i$ [S1, unofficial].
    *   The Attribute Adapter refines the quantized offsets $\hat{\mathbf{O}}_i$ and scaling $\hat{\mathbf{s}}_i^{anchor}$ based on the recovered features [S1, unofficial].
5.  **Local Rate-Distortion Cost Calculation:**
    *   Compute Feature Error: $E_i^f(d, \mathbf{z}) = \|\hat{\mathbf{f}}_i^{Stu} - \mathbf{f}_i^{Tea}\|_2^2$ [G].
    *   Compute Offset Error:
        $$ E_i^O(d, \mathbf{z}) = \frac{1}{3K} \left\| (\hat{\mathbf{O}}_i(d, \mathbf{z}) - \mathbf{O}_i^{Tea}) \circ (\mathbf{s}_i^{pos,Tea} + \epsilon) \right\|_1 $$
        where $\mathbf{s}_i^{pos,Tea}$ are the first 3 dims of teacher scaling, replicated $K$ times, and $\circ$ is element-wise multiplication [S1, unofficial].
    *   Compute Scaling Error:
        $$ E_i^S(d, \mathbf{z}) = \frac{1}{6} \left\| \log(\hat{\mathbf{s}}_i^{anchor}(d, \mathbf{z}) + \epsilon) - \log(\mathbf{s}_i^{anchor,Tea} + \epsilon) \right\|_1 $$
        [S1, unofficial]
    *   Compute Proxy Distortion:
        $$ \widehat{D}(d, \mathbf{z}) = \lambda_f^{RD} E_i^f(d, \mathbf{z}) + \lambda_O E_i^O(d, \mathbf{z}) + \lambda_S E_i^S(d, \mathbf{z}) $$
        [S1, unofficial]
    *   Compute Estimated Code Length:
        $$ R_i(d_i, \mathbf{z}_i) = -\log_2 p_d(d_i \mid \mathbf{h}_i, \mathbf{x}_i) - \sum_{l=1}^{d_i} \log_2 p_l\left(\mathbf{z}_i^{(l)} \mid \mathbf{h}_i, \mathbf{e}(d_i), \mathbf{z}_i^{(<l)}\right) $$
        [S1, unofficial]
6.  **Depth Selection:**
    *   Calculate distortion reduction $\Delta_i^{(l)} = \widehat{D}_i(l-1, \mathbf{z}_{i,l-1}) - \widehat{D}_i(l, \mathbf{z}_{i,l})$ [S1, unofficial].
    *   Calculate rate increase $\Delta R_i^{(l)} = R_i(l, \mathbf{z}_{i,l}) - R_i(l-1, \mathbf{z}_{i,l-1})$ [S1, unofficial].
    *   Calculate depth-selection cost for $l \in \{2, 3\}$:
        $$ \Delta \mathcal{J}_i^{(l)} = -w_i \Delta_i^{(l)} + \lambda_{depth} \Delta R_i^{(l)} $$
        where $w_i$ is an importance weight. If $\Delta \mathcal{J}_i^{(l)} < 0$, the deeper representation is retained as a candidate [S1, unofficial].
7.  **Rendering-Based Calibration:**
    *   Evaluate candidate depth changes by rendering held-out calibration views [S1, unofficial].
    *   Divide pending anchors into candidate groups and evaluate sequentially to limit computational cost [S1, unofficial].
    *   The local proxy does not explicitly model visibility, Gaussian overlap, or alpha-compositing interactions, so rendering calibration verifies that proposed depth changes improve rendered image quality [S1, unofficial].
8.  **Entropy Coding:**
    *   Encode depth symbol $d_i$ first so the decoder knows how many indices to read [S1, unofficial].
    *   Encode RVQ indices $\mathbf{z}_i$ for active stages [S1, unofficial].
    *   Convert predicted probabilities to integer cumulative distribution functions (CDFs) for arithmetic coding [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def arq_with_context_guided_recovery(anchors, hash_grid, codebooks, params):
    """
    anchors: List of Anchor objects with attributes x, f_Tea, s_Tea, O_Tea, importance_weight
    hash_grid: Spatial hash grid H
    codebooks: Dict mapping stage l in {1,2,3} to numpy array C^(l) of shape (M_l, D_f)
    params: Dictionary with K_dist, K_prob, lambda_depth, lambda_f_RD, lambda_O, lambda_S, epsilon
    """
    compressed_data = []
    
    for anchor in anchors:
        x_i = anchor.x
        f_Tea = anchor.f_Tea
        s_Tea = anchor.s_Tea
        O_Tea = anchor.O_Tea
        
        # Step 2: Context Interpolation
        h_i = hash_grid.interpolate(x_i)
        
        best_depth = 1
        best_indices = []
        current_distortion = float('inf')
        current_rate = float('inf')
        
        # Step 3 & 5: Beam Search and Cost Calculation for each depth
        for d in [1, 2, 3]:
            r = f_Tea.copy()
            indices = []
            q_vectors = []
            
            # Beam search for d stages
            for l in range(1, d + 1):
                # Find nearest neighbor index
                dists = np.sum((codebooks[l] - r)**2, axis=1)
                
                # Select candidates: union of K_dist distance-based and K_prob probability-based
                dist_candidates = np.argsort(dists)[:params['K_dist']]
                # [G] Probability candidates derived from entropy model p_l(z | h, e(d), z_<l); not specified in sources
                prob_candidates = np.argsort(-np.ones(len(codebooks[l])))[:params['K_prob']]
                candidates = list(set(dist_candidates.tolist() + prob_candidates.tolist()))
                
                # Prune beam and select best index for this stage
                best_candidate = candidates[0]
                indices.append(best_candidate)
                
                # Update residual and store codeword
                q = codebooks[l][best_candidate]
                q_vectors.append(q)
                r = r - q
            
            # Step 4: Attribute Adaptation (Context Refiner & Attribute Adapter)
            m = [1 if l <= d else 0 for l in range(1, 4)]
            # [G] Depth embedding e(d_i) is a learned vector; not specified in sources
            e_d = np.zeros(16) 
            u_i = np.concatenate([m[0]*q_vectors[0], m[1]*q_vectors[1], m[2]*q_vectors[2], h_i, e_d])
            
            # [G] Context Refiner and Attribute Adapter are neural networks; forward passes not detailed in sources
            f_hat = u_i[:f_Tea.shape[0]]
            O_hat = O_Tea.copy()
            s_hat = s_Tea.copy()
            
            # Step 5: Error Calculation
            E_f = np.sum((f_hat - f_Tea)**2)
            # s_pos_Tea: first 3 dims of teacher scaling, replicated K times
            s_pos_Tea = np.repeat(s_Tea[:3], len(O_Tea))
            E_O = (1 / (3 * len(O_Tea))) * np.sum(np.abs((O_hat - O_Tea) * (s_pos_Tea + params['epsilon'])))
            E_S = (1 / 6) * np.sum(np.abs(np.log(s_hat + params['epsilon']) - np.log(s_Tea + params['epsilon'])))
            
            distortion = params['lambda_f_RD'] * E_f + params['lambda_O'] * E_O + params['lambda_S'] * E_S
            
            # Estimated Code Length
            # [G] Entropy model probabilities not specified in sources; compute from p_d and p_l
            rate = -np.log2(0.5) - sum(-np.log2(0.5) for _ in range(d))
            
            # Step 6: Depth Selection Logic
            if d == 1:
                current_distortion = distortion
                current_rate = rate
                best_indices = indices
                best_depth = d
            else:
                delta_distortion = current_distortion - distortion
                delta_rate = rate - current_rate
                cost = -anchor.importance_weight * delta_distortion + params['lambda_depth'] * delta_rate
                if cost < 0:
                    current_distortion = distortion
                    current_rate = rate
                    best_indices = indices
                    best_depth = d
            
        # Step 7: Rendering-Based Calibration (Simplified)
        # In practice, render calibration views for candidates and select best
        final_depth = best_depth
        final_indices = best_indices
        
        # Step 8: Encode
        bitstream = []
        bitstream.append(final_depth)
        for idx in final_indices:
            bitstream.append(idx)
            
        compressed_data.append({
            'depth': final_depth,
            'indices': final_indices,
            'x': x_i
        })
        
    return compressed_data
```

**Edge Cases and Pitfalls:**
*   **Precision:** Use $\epsilon > 0$ in log and division operations to avoid numerical instability [S1, unofficial].
*   **Boundaries:** The spatial hash grid interpolation must handle anchors outside the grid bounds gracefully (e.g., default to zero or nearest neighbor) [G].
*   **Degenerate Input:** If an anchor has zero feature magnitude, the nearest neighbor search may be unstable; ensure codebooks are initialized to cover the feature space [G].

## Subtopics

### [Rendering-based calibration for depth selection](18737-rendering-based-calibration-for-depth-selection.md)
A post-selection refinement step that evaluates candidate depth changes by rendering held-out calibration views to account for visibility, Gaussian overlap, and alpha-compositing interactions which are not explicitly modeled by the local proxy. It is applied after local proxy depth selection to verify that proposed depth changes improve the rendered image quality.

### [Two-Stage Vector Quantization (VQ) for SH-AC](19632-two-stage-vector-quantization-vq-for-sh-ac.md)
Two-Stage VQ for SH-AC is a compression method for Spherical Harmonic (SH) coefficients in 3D Gaussian Splatting (3DGS) that reduces bitrate by separating coarse shape approximation from fine residual detail. It builds on [Adaptive Residual Vector Quantization (ARQ) with Context-Guided Recovery](18666-adaptive-residual-vector-quantization-arq-with-context-guide.md) by explicitly quantizing both the coarse vector and grouped residuals using separate codebooks, enabling efficient entropy coding of the resulting indices.

## Operating characteristics
*   **Time Complexity:** Encoding requires a three-stage RVQ with stage-wise beam search, where complexity scales with $K_{dist}$ and $K_{prob}$ [S1, unofficial]. Rendering-based calibration adds overhead as it requires rendering held-out views for candidate anchors, evaluated sequentially in groups to limit cost [S1, unofficial].
*   **Memory Complexity:** Requires storing three codebooks $\mathbf{C}^{(l)}$ and the spatial hash grid $\mathcal{H}$ [S1, unofficial]. Per-anchor storage is reduced because indices from inactive stages are not encoded and incur no index code length [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** The method scales with the number of anchors $N_a$ and the feature dimension $D_f$ [S1, unofficial].
*   **Strengths:** Adaptive depth allows for efficient bitrate allocation, with complex anchors receiving more quantization stages based on distortion reduction [S1, unofficial]. Context-guided recovery improves reconstruction quality by leveraging spatial correlations via hash grid interpolation [S1, unofficial].
*   **Limitations:** High computational cost during encoding due to beam search and sequential rendering calibration [S1, unofficial].

## Background
Adaptive Residual Vector Quantization (ARQ) with Context-Guided Recovery was introduced in the paper "3D Gaussian Splatting Data Compression via Adaptive Residual Quantization and Error Compensation" [S1, unofficial]. It addresses the limitations of fixed-depth RVQ by allowing per-anchor depth selection and improving reconstruction quality through context-guided feature recovery and attribute adaptation [S1, unofficial].

## Sources
[S1] 3D Gaussian Splatting Data Compression via Adaptive Residual Quantization and Error Compensation, https://doi.org/10.21203/rs.3.rs-10881546/v1, fetched 2026-10-26 (unofficial)
[S2] Hybrid Compression Method for Trained 3D Gaussian Splatting Models Based on VQ and HEVC., https://doi.org/10.3390/s26134125, fetched 2026-10-27
