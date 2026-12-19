# GeoCE Loss

Also called: Geometric Contrastive Loss

## Overview
GeoCE (Geometric Contrastive Embedding) Loss is a geometric regularization term used in ZipSplat to align token similarity with 3D proximity, ensuring that clustering merges image patches observing the same surface rather than grouping them by viewpoint [S1, unofficial]. It shapes the token embedding space so that the cosine similarity between geometry tokens matches a soft target distribution derived from the 3D distances between their source patches [S1, unofficial]. Unlike the Cone Loss, which anchors individual tokens to their specific source observations, GeoCE explicitly encourages cross-view merging of tokens that correspond to the same geometric surface [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ $\ell_2$-normalized geometry tokens $\{\mathbf{g}_i\}_{i=1}^N$, where each token $\mathbf{g}_i$ corresponds to an image patch [S1, unofficial]. For each token, the 3D anchor point $\mathbf{p}_i$ is computed by unprojecting the median depth of its patch using ground-truth camera parameters [S1, unofficial]. Anchor depths are precomputed by DA3-Giant from the ground-truth cameras of each training scene [S1, unofficial].
*   **Outputs:** A scalar loss value $\mathcal{L}_{\mathrm{geo}}$ that penalizes mismatches between token cosine similarities and 3D proximity weights [S1, unofficial].

**Data Structures:**
*   **Geometry Tokens:** $\ell_2$-normalized vectors $\mathbf{g}_i \in \mathbb{R}^d$ [S1, unofficial].
*   **3D Anchors:** Points $\mathbf{p}_i \in \mathbb{R}^3$ derived from median depth unprojection [S1, unofficial].
*   **Bandwidths:** Per-token scalar values $\sigma_i$ [S1, unofficial].

**Parameters:**
*   **Base Bandwidth ($\sigma$):** The scene-wise median 3D distance between adjacent patch points [S1, unofficial].
*   **Temperature ($\tau$):** Set to $0.1$ [S1, unofficial].
*   **Loss Weight ($\lambda_{\mathrm{geo}}$):** Set to $0.05$ [S1, unofficial].
*   **Anchor Count:** 2048 tokens are sampled per scene as anchors during training [S1, unofficial].

**Algorithm:**
1.  **Anchor Selection:** Sample 2048 tokens per scene as anchors. Compute each anchor's 3D point $\mathbf{p}_i$ by unprojecting its patch's median-depth pixel using ground-truth cameras [S1, unofficial].
2.  **Bandwidth Calculation:** Compute the mean image-gradient energy for each patch. Rank patches by this energy. Calculate per-token bandwidth $\sigma_i$ by log-interpolating between $\sigma$ (for the flattest patch, lowest energy) and $0.4\sigma$ (for the most textured patch, highest energy) [S1, unofficial].
3.  **Target Weight Computation:** For each token $i$, compute a soft target weight $w_{ij}$ for every other token $j \neq i$ based on 3D proximity: $w_{ij} \propto \exp \left( -\frac{\|\mathbf{p}_i - \mathbf{p}_j\|^2}{2\sigma_i \sigma_j} \right)$ [S1, unofficial]. The weight is averaged over a $4 \times 4$ pixel grid inside each key patch [S1, unofficial]. Exclude patches that have valid depth on fewer than half their pixels [S1, unofficial]. Normalize $w_{ij}$ such that $\sum_{j \neq i} w_{ij} = 1$ [G].
4.  **Loss Calculation:** Compute the GeoCE loss using cross-entropy between the target weights and the token cosine similarities: $\mathcal{L}_{\mathrm{geo}} = -\sum_i \sum_{j \neq i} w_{ij} \log \frac{\exp(\mathbf{g}_i^\top \mathbf{g}_j / \tau)}{\sum_{k \neq i} \exp(\mathbf{g}_i^\top \mathbf{g}_k / \tau)}$ [S1, unofficial]. The tokens $\mathbf{g}_i$ are $\ell_2$-normalized before computing the dot product [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_geoce_loss(geometry_tokens, anchors_3d, patch_gradient_energies, base_sigma, tau=0.1):
    """
    geometry_tokens: list of vectors, shape (N, D), l2-normalized.
    anchors_3d: list of vectors, shape (N, 3), 3D anchor points.
    patch_gradient_energies: list of scalars, shape (N,), mean gradient energy per patch.
    base_sigma: scalar, scene-wise median 3D distance between adjacent patches.
    tau: scalar, temperature parameter.
    """
    import math

    N = len(geometry_tokens)

    # 1. Calculate per-token bandwidths
    # Rank patches by gradient energy (ascending: flat to textured)
    sorted_indices = sorted(range(N), key=lambda k: patch_gradient_energies[k])
    ranks = [i / (N - 1) for i in range(N)]  # Linear interpolation factor from 0 to 1

    log_sigma_flat = math.log(base_sigma)
    log_sigma_textured = math.log(0.4 * base_sigma)

    sigma_i = [math.exp(log_sigma_flat + r * (log_sigma_textured - log_sigma_flat)) for r in ranks]

    # 2. Compute pairwise 3D distances squared
    dist_sq = [[sum((anchors_3d[i][d] - anchors_3d[j][d])**2 for d in range(3)) for j in range(N)] for i in range(N)]

    # 3. Compute target weights w_ij
    # w_ij proportional to exp(-dist_sq / (2 * sigma_i * sigma_j))
    raw_w = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            exponent = -dist_sq[i][j] / (2.0 * sigma_i[i] * sigma_i[j])
            raw_w[i][j] = math.exp(exponent)

    # Normalize w_ij to sum to 1 over j != i
    w = [[0.0] * N for _ in range(N)]
    for i in range(N):
        row_sum = sum(raw_w[i][j] for j in range(N) if j != i)
        for j in range(N):
            if i == j:
                continue
            w[i][j] = raw_w[i][j] / row_sum

    # 4. Compute token similarities and loss
    # sim_ij = g_i . g_j / tau
    sim = [[sum(geometry_tokens[i][d] * geometry_tokens[j][d] for d in range(len(geometry_tokens[0]))) / tau for j in range(N)] for i in range(N)]

    loss = 0.0
    for i in range(N):
        # Denominator: sum_{k!=i} exp(sim_ik)
        denom = sum(math.exp(sim[i][k]) for k in range(N) if k != i)
        for j in range(N):
            if i == j:
                continue
            # log(exp(sim_ij) / denom)
            log_ratio = math.log(math.exp(sim[i][j]) / denom)
            loss -= w[i][j] * log_ratio

    return loss
```

**Edge Cases and Pitfalls:**
*   **Invalid Depth:** Patches with valid depth on fewer than half their pixels are excluded from the loss calculation [S1, unofficial].
*   **Anchor Sampling:** The loss is computed on a subset of 2048 anchors per scene, not necessarily all tokens, to manage computational cost [S1, unofficial].

## Subtopics

### [Cone Loss](17337-cone-loss.md)
The Cone Loss is a geometric regularization term used in ZipSplat to ground 3D Gaussian tokens to their specific source image patches, preventing decoded Gaussians from drifting arbitrarily in 3D space.

## Operating characteristics
*   **Time Complexity:** The computation involves pairwise distance and similarity calculations for the sampled anchors, which is $O(N^2)$ where $N$ is the number of sampled anchors (2048) [G].
*   **Memory Complexity:** Requires storing the $N \times N$ weight and similarity matrices, which is $O(N^2)$ [G].
*   **Strengths:** Explicitly encourages clustering of patches that observe the same surface, leading to more compact and geometrically consistent scene representations [S1, unofficial]. It works alongside the Cone Loss to provide both observation grounding and cross-view consistency [S1, unofficial].
*   **Limitations:** Relies on accurate median depth estimation and ground-truth camera poses for anchor unprojection [S1, unofficial]. Performance may degrade if depth estimates are noisy or if the scene has large occlusions leading to invalid depth patches [S1, unofficial].
*   **When to Use:** Use when training a Gaussian Splatting model that uses token-based clustering and requires strong geometric consistency across views, particularly in ZipSplat [S1, unofficial].

## Background
GeoCE Loss was introduced in the ZipSplat paper, which proposes a method for few-view 3D Gaussian Splatting using unposed images [S1, unofficial]. It is part of a broader family of geometric losses used in differentiable rendering to improve surface reconstruction quality by aligning geometric priors with the rendered output [S1, unofficial]. The method builds on the principles of surface and geometry alignment [9267-surface-and-geometry-alignment.md].

## Sources
[S1] ZipSplat: Fewer Gaussians, Better Splats, https://doi.org/10.48550/arXiv.2606.05102, fetched 2026-10-29 (unofficial)
