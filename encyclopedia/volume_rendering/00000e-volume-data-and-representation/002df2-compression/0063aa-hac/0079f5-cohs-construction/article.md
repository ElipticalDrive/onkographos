# COHS Construction

Also called: Anchor Dependency Renewal, COHS, Correspondence-Oriented Hierarchical Structure, Cross-Representation Anchor Hierarchy Structure

## Overview
COHS Construction establishes anchor dependencies based on feature correspondence rather than spatial proximity, modeling inter-anchor coherence across arbitrary distances to enable efficient entropy coding [S1]. It identifies semantically corresponding anchors to serve as contextual priors, explicitly modeling non-local relationships instead of relying solely on spatial proximity [S1]. Unlike ContextGS, which assumes spatial closeness correlates with feature similarity, COHS explicitly models non-local relationships based on feature correspondence [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Anchor feature matrix $F \in \mathbb{R}^{N \times K}$, where $N$ is the number of anchors and $K$ is the feature dimension; Candidate indices $C \in \mathbb{Z}^{N \times M}$; Anchor mask $\mathcal{M} \in \{0,1\}^N$; Minimum similarity threshold $\tau_{\min}$; Similarity decay step $\Delta\tau$ [S1].
*   **Outputs:** Link indices $L \in \mathbb{Z}^N$, where $L[i]$ indicates the root anchor index for leaf anchor $i$, or a sentinel value if $i$ is not a leaf [S1].

**Data Structures:**
*   $F$: Matrix of anchor features [S1].
*   $C$: Matrix of top-$M$ candidate indices for each anchor [S1].
*   $\mathcal{M}$: Binary mask indicating active anchors ($1$) vs. pruned anchors ($0$) [S1].
*   $L$: Integer vector storing the dependency links [S1].
*   $\mathcal{R}$: Set of selected root anchors [S1].

**Parameters:**
*   $M$: Number of candidate anchors selected per anchor based on cosine similarity. Typical value not specified in sources [S1].
*   $\tau_{\min}$: Minimum similarity threshold for linking anchors. Typical value not specified [S1].
*   $\Delta\tau$: Similarity decay step for the threshold loop. Typical value not specified [S1].

**Pseudocode (Anchor Dependency Renewal):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def anchor_dependency_renewal(F, C, mask, tau_min, delta_tau):
    N = F.shape[0]
    num_candidates = C.shape[1]
    L = [-1] * N
    R = set()
    tau = 1.0
    while tau >= tau_min:
        for i in range(N):
            if mask[i] == 0 or L[i] != -1 or i in R:
                continue
            s_max = float('-inf')
            j_star = -1
            for m in range(num_candidates):
                j = C[i, m]
                s = dot(F[i], F[j]) / (norm(F[i]) * norm(F[j]))
                if s >= tau and j not in R and L[j] == -1:
                    if s > s_max:
                        s_max = s
                        j_star = j
            if j_star != -1:
                L[i] = j_star
                R.add(j_star)
        tau -= delta_tau
    return L
```

**Steps:**
1.  **Unconditional Feature-Based Retrieval:** For each anchor $i \in \{0, \dots, N-1\}$, compute cosine similarities to all other anchors $j \in \{0, \dots, N-1\}$:
    $$ s_{i,j} = \frac{F[i] \cdot F[j]}{\|F[i]\| \|F[j]\|} $$
    Select the top-$M$ indices with the largest similarity scores [S1]. Store these in $C$, such that $C[i, :]$ contains the indices of the $M$ most similar anchors for anchor $i$ [S1].
2.  **Anchor Dependency Renewal:** Execute the pseudocode above to build root-leaf links [S1].
3.  **Hierarchy Assignment:** Based on $L$ and $\mathcal{M}$:
    *   **Root Anchors:** Active anchors ($\mathcal{M}[i]=1$) that are referenced by at least one leaf anchor (an anchor $r$ is a root if there exists an active anchor $i$ such that $L[i] = r$) [S1].
    *   **Leaf Anchors:** Active anchors $i$ where $L[i] \neq -1$ [S1].
    *   **Free Anchors:** Active anchors $i$ where $L[i] = -1$ and $i$ is not referenced as a root by any other active anchor [S1].
4.  **Encoding Order:** Encode root anchors first [S1]. Cache their quantized decoded features as priors for leaf anchors [S1]. Free anchors are encoded independently [S1].
5.  **Conditional Encoding:** Encode leaf anchors using a conditional entropy model conditioned on the cached quantized feature of their linked root anchor [S1].

**Pitfalls and Edge Cases:**
*   **Disconnected Roots:** Pruning low-importance anchors via HAC masking may disconnect root anchors, leaving associated leaves as 'free' anchors and degrading encoding efficiency [S1]. This is handled by periodic anchor dependency renewal phases that dynamically update root-leaf assignments [S1].
*   **Multi-hop Dependencies:** Deeper hierarchies introduce multi-hop dependencies during entropy decoding [S1]. Quantization noise, anchor masking, or inaccurate decoded priors at upper levels can affect probability prediction of downstream anchors [S1]. The design restricts COHS to a single-layer root-leaf design to avoid this [S1].
*   **Training vs. Deployment:** The candidate set $C$ and intermediate dependency assignments are used only for training-time structure construction and are not stored in the final bitstream [S1]. Deployment does not require online candidate retrieval, all-pair feature search, or dependency renewal [S1].

## Subtopics

### Bitstream Format for COHS
The bitstream stores lightweight structural side information for COHS, including an active-anchor mask and a final link vector, allowing the decoder to deterministically recover the root, leaf, and free-anchor partition [S1].
*   **Active-anchor mask $m \in \{0,1\}^{N_0}$:** Binary vector stored in anchor-index order over the pre-masking anchor-index range, where $N_0$ is the number of anchors before masking [S1].
*   **Link vector $L \in (\{1, \dots, N_a\} \cup \{\emptyset\})^{N_a}$:** Compact integer vector stored in active-anchor order over the active-anchor index range, where $N_a$ is the number of retained active anchors [S1]. A non-empty entry stores the active index of the selected root [S1]. $\emptyset$ is stored by a sentinel value -1 [S1].
*   **Decoder Recovery:** Given $m$ and $L$, the decoder recovers the partition [S1]. An active anchor $i$ is a leaf if $L[i] \neq \emptyset$ (identifying its root) [S1]. An active anchor $r$ is a root if there exists an active anchor $i$ such that $L[i] = r$ [S1]. An active anchor is free if $L[i] = \emptyset$ and it is not referenced by any active anchor [S1].

## Operating characteristics
*   **Complexity:** The construction involves an all-pair feature search for candidate retrieval ($O(N^2 K)$) and a dependency renewal loop [S1]. However, this is performed only during training [S1]. The final bitstream storage is lightweight, requiring only the mask and link vector [S1].
*   **Performance:** By modeling non-local semantic dependencies, COHS exploits cross-anchor redundancy that spatially-constrained methods miss, potentially reducing bitrate for a given quality [S1].
*   **Strengths:** Explicitly models non-local relationships; single-layer design ensures decoding robustness and flexibility; lightweight bitstream overhead [S1].
*   **Limitations:** Training cost due to online candidate retrieval and dependency renewal (amortized over training iterations) [S1]; potential degradation if root anchors are pruned (mitigated by renewal) [S1].
*   **When to use:** When anchors exhibit strong semantic correlations across non-local regions of the scene [S1].
*   **When not to use:** When computational resources for training-time structure construction are severely limited, or if spatial proximity is a sufficient proxy for feature similarity (e.g., ContextGS might be simpler) [S1].

## Background
COHS Construction was introduced in the CRP-GS framework by the authors of "Compressing 3D Gaussian Splatting via Cross-Representation Priors" [S1]. The work was motivated by the observation that anchor feature distributions exhibit long-range semantic dependencies, with similarities extending up to nearly 50% of the scene's spatial extent [S1]. This contrasts with methods like ContextGS that rely on spatial proximity [S1]. The method builds on HAC++ [5702-hac.md], extending its anchor-based compression by adding correspondence-oriented hierarchical dependencies [S1].

## Sources
[S1] Compressing 3D Gaussian Splatting via Cross-Representation Priors, https://doi.org/10.1109/tip.2026.3734453, fetched 2026-10-26
