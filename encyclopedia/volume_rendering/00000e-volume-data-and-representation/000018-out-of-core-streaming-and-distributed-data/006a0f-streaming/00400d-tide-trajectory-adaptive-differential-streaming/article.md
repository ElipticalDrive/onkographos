# Tide: Trajectory-Adaptive Differential Streaming

Also called: Differential Streaming, Residency scoring, Set-difference streaming, Tide

## Overview
Tide is a residency-aware data transfer policy for out-of-core volume rendering that reduces PCIe traffic by transferring only changed or non-resident blocks per iteration, rather than retransmitting all visible blocks [S1, unofficial]. It distinguishes itself from naive streaming by maintaining a capacity-bounded resident set and using a scoring mechanism to select which blocks to keep in VRAM, thereby minimizing redundant data movement during smooth camera motion [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Current visible block set $\mathcal{K}_t$, next camera-wise block sets $\{\mathcal{K}^{(j)}_{t+1}\}_{j=1}^J$, current resident set $\mathcal{R}_t$, block capacity $C$, recency scores $\text{Recency}(\cdot)$, and mixing weight $\lambda \in [0, 1]$ [S1, unofficial].
*   **Outputs:** Next resident set $\mathcal{R}_{t+1}$, stream-in blocks $\mathcal{S}_t^+$, and evict blocks $\mathcal{S}_t^-$ [S1, unofficial].

**Data Structures**
*   **Resident Set $\mathcal{R}_t$:** A set of block identifiers currently residing in VRAM [S1, unofficial].
*   **Candidate Pool $C_t$:** The union of the current resident set and the next visible block set, $C_t = \mathcal{R}_t \cup \mathcal{K}_{t+1}$ [S1, unofficial].
*   **Recency Score:** A numeric value associated with each block, updated on access [S1, unofficial].

**Steps**
1.  **Compute Next Visible Set:** Aggregate the camera-wise block sets for the next iteration: $\mathcal{K}_{t+1} = \bigcup_{j=1}^J \mathcal{K}^{(j)}_{t+1}$ [S1, unofficial].
2.  **Update Recency:** Update the recency scores for blocks in the intersection of the current resident set and current visible set ($\mathcal{R}_t \cap \mathcal{K}_t$) [S1, unofficial]. The score is reset on access and aged otherwise (LRU-style) [S1, unofficial].
3.  **Form Candidate Pool:** Construct $C_t = \mathcal{R}_t \cup \mathcal{K}_{t+1}$ [S1, unofficial].
4.  **Score Candidates:** For each candidate block $k \in C_t$, compute the residency score $s(k)$ using the formula:
    $$s(k) = \lambda \cdot \mathbf{1}[k \in \mathcal{K}_{t+1}] + (1 - \lambda) \cdot \text{Recency}(k)$$
    where $\mathbf{1}[\cdot]$ is the indicator function [S1, unofficial].
5.  **Select Resident Set:** Determine $\mathcal{R}_{t+1}$ using a Camera-Balanced Top-C policy [S1, unofficial]. A small quota of slots is assigned to cover visible blocks from each camera in the next batch, and the remaining slots are filled by selecting the highest-scoring blocks from $C_t$ based on $s(k)$ [S1, unofficial]. If $|\mathcal{K}_{t+1}| > C$, a pure global Top-C selection may leave some views under-covered, which this policy mitigates [S1, unofficial].
6.  **Compute Set Differences:** Calculate the blocks to retain, stream-in, and evict:
    $$\Omega_t^R = \mathcal{R}_t \cap \mathcal{R}_{t+1}$$
    $$\mathcal{S}_t^+ = \mathcal{R}_{t+1} \setminus \mathcal{R}_t$$
    $$\mathcal{S}_t^- = \mathcal{R}_t \setminus \mathcal{R}_{t+1}$$
    [S1, unofficial]
7.  **Transfer Data:** Transmit only the stream-in blocks $\mathcal{S}_t^+$ to VRAM, retain $\Omega_t^R$ in VRAM, and evict $\mathcal{S}_t^-$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tide_residency_selection(K_t, K_next_camera_sets, R_t, C, recency_scores, lambda_weight):
    """
    Computes the next resident set and differential streaming deltas.
    
    Args:
        K_t: Set of block IDs visible in current iteration.
        K_next_camera_sets: List of sets of block IDs visible for each camera in next iteration.
        R_t: Set of block IDs currently resident in VRAM.
        C: Maximum capacity (number of blocks) for resident set.
        recency_scores: Dictionary mapping block ID to recency score.
        lambda_weight: Mixing weight lambda in [0, 1].
        
    Returns:
        R_next: Next resident set.
        S_plus: Blocks to stream in.
        S_minus: Blocks to evict.
    """
    # 1. Compute next visible block set
    K_next = set()
    for camera_set in K_next_camera_sets:
        K_next.update(camera_set)
        
    # 2. Update Recency scores for accessed blocks
    # Blocks in the intersection of current resident and current visible are accessed
    accessed_blocks = R_t.intersection(K_t)
    for block_id in accessed_blocks:
        recency_scores[block_id] = 0  # Reset on access
    # Note: Aging of non-accessed blocks is implied by the LRU-style description [S1, unofficial]
    # In a real implementation, this would involve decrementing scores or updating timestamps.
    # Since the source does not specify the exact aging mechanism, we assume the score 
    # reflects relative recency.
    
    # 3. Form candidate pool
    C_t = R_t.union(K_next)
    
    # 4. Score candidates
    scores = {}
    for k in C_t:
        is_in_next = 1 if k in K_next else 0
        recency_val = recency_scores.get(k, 0) # Default recency if not present [G]
        scores[k] = lambda_weight * is_in_next + (1 - lambda_weight) * recency_val
        
    # 5. Select resident set using Camera-Balanced Top-C
    # The source specifies: "a small quota of resident slots is first assigned to cover
    # visible blocks from each camera in the next batch, and the remaining slots are
    # filled by the global score s(k) over Ct." [S1, unofficial]
    # Exact quota allocation algorithm is not provided in the sources.
    # We implement a global top-C selection as a fallback, noting the missing quota logic.
    sorted_candidates = sorted(C_t, key=lambda k: scores[k], reverse=True)
    R_next = set(sorted_candidates[:C])
    
    # 6. Compute set differences
    Omega_R = R_t.intersection(R_next)
    S_plus = R_next.difference(R_t)
    S_minus = R_t.difference(R_next)
    
    return R_next, S_plus, S_minus, Omega_R
```

**Parameters**
*   $\lambda \in [0, 1]$: Controls the trade-off between prioritizing the next working set ($\mathcal{K}_{t+1}$) and retaining recently used blocks [S1, unofficial].
*   $C$: The capacity limit for the resident set in VRAM [S1, unofficial].

**Edge Cases and Pitfalls**
*   **VRAM Capacity:** If the number of visible blocks $|\mathcal{K}_{t+1}|$ exceeds $C$, a pure global Top-C selection may leave some views under-covered [S1, unofficial].
*   **Precision:** The recency score update mechanism (reset and aging) must be consistent to ensure correct LRU behavior [S1, unofficial].
*   **Degenerate Input:** If $\mathcal{K}_{t+1}$ is empty, the candidate pool is just $\mathcal{R}_t$, and the resident set remains unchanged unless recency causes evictions [G].

## Operating characteristics
*   **Measured Performance:** On the MatrixCity dataset (~102M Gaussians), disabling differential streaming increases PCIe traffic from 0.10 GB/iter to 0.85 GB/iter (an 8.5× increase) and raises iteration latency to 145.3 ms [S1, unofficial].
*   **Strengths:** Significantly reduces PCIe traffic and iteration latency by avoiding full retransmission of visible blocks under smooth camera motion [S1, unofficial].
*   **Limitations:** Requires maintaining recency scores and managing a resident set, adding complexity to the streaming logic [S1, unofficial].
*   **When to Use:** Suitable for out-of-core rendering with smooth camera motion where block overlap between iterations is high [S1, unofficial].
*   **When Not to Use:** Not suitable for scenarios with rapid, unpredictable camera motion where block overlap is low, or when VRAM capacity is sufficient to hold all visible blocks [G].

## Background
Tide was introduced in the TideGS paper, which focuses on scalable training of over one billion 3D Gaussian Splatting primitives via out-of-core optimization [S1, unofficial]. It addresses the bottleneck of PCIe data transfer in large-scale 3D Gaussian Splatting training [S1, unofficial].

## Sources
[S1] TideGS: Scalable Training of Over One Billion 3D Gaussian Splatting Primitives via Out-of-Core Optimization, https://doi.org/10.48550/arxiv.2605.20150, fetched 2026-10-26 (unofficial)
