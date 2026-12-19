# Cosine Similarity

Also called: Cosine Similarity on Unit Hypersphere

## Overview
Cosine similarity measures the angular agreement between two vectors by computing the inner product of their L2-normalized forms, effectively factoring out magnitude variations to focus on directional information in latent representations [S1, unofficial]. In volume rendering classification, it maps feature vectors derived from raw data to optical properties by comparing local feature signatures against reference annotations or target codes, providing a scale-invariant comparison that is robust to activation statistics and training dynamics [S1, unofficial]. It is distinguished from correlation-based siblings like [Spearman Correlation](14961-spearman-correlation.md) by ignoring individual feature dimension agreement in favor of global vector orientation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two latent representation vectors $\mathbf{z}_{render}, \mathbf{z}_{target} \in \mathbb{R}^d$ (or a feature volume $\mathbf{F}$ and annotation set $\mathcal{A}$); a small stability constant $\epsilon > 0$ [S1, unofficial].
*   **Outputs:** A similarity score $sim \in [-1, 1]$ representing $\cos \theta$, where $\theta$ is the angle between the vectors [S1, unofficial].

**Data Structures:**
*   Vectors are stored as dense arrays of floating-point numbers [G].
*   No special bit-packing is required beyond standard IEEE 754 precision [G].

**Steps:**
1.  **Normalization:** Map each input vector $\mathbf{z}$ to the unit hypersphere $S^{d-1}$ using L2-normalization with a stability constant $\epsilon$:
    $$ \hat{\mathbf{z}} = \phi(\mathbf{z}) = \frac{\mathbf{z}}{\|\mathbf{z}\|_2 + \epsilon} $$
    where $\|\mathbf{z}\|_2 = \sqrt{\sum_{k=1}^d z_k^2}$ is the Euclidean norm [S1, unofficial].
2.  **Inner Product:** Compute the dot product of the normalized vectors $\hat{\mathbf{r}}$ and $\hat{\mathbf{t}}$:
    $$ sim = \hat{\mathbf{r}}^\top \hat{\mathbf{t}} = \sum_{k=1}^d \hat{r}_k \hat{t}_k $$
    Since $\|\hat{\mathbf{r}}\|_2 = \|\hat{\mathbf{t}}\|_2 = 1$, this equals $\cos \theta$ [S1, unofficial].

**Parameters:**
*   $\epsilon$: A small constant added to the denominator for numerical stability. Value not given in the sources.
*   $d$: The embedding dimension. Typical values depend on the feature extractor (e.g., 768 for DINO ViT [S2], [S4, unofficial]).

**Edge Cases and Pitfalls:**
*   **Zero Vector:** If $\mathbf{z} = \mathbf{0}$, the norm is zero. The $\epsilon$ term prevents division by zero, resulting in a normalized vector of zeros, which yields a similarity of 0 against any other vector [G].
*   **Magnitude Insensitivity:** Cosine similarity ignores the magnitude of the vectors. In latent spaces where semantic content is encoded primarily by orientation rather than norm, this is beneficial [S1, unofficial].
*   **Negative Similarity:** If features can be negative, similarity ranges from -1 to 1 [G].
*   **Clamping:** For transfer functions, values are often clamped or shifted to $[0, 1]$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cosine_similarity(z_render, z_target, epsilon=1e-8):
    """
    Computes cosine similarity between two vectors.
    
    Args:
        z_render: List or array of floats, shape (d,)
        z_target: List or array of floats, shape (d,)
        epsilon: Small constant for numerical stability
        
    Returns:
        float: Cosine similarity score
    """
    # Compute L2 norms
    norm_render = math.sqrt(sum(x**2 for x in z_render))
    norm_target = math.sqrt(sum(x**2 for x in z_target))
    
    # Add epsilon for numerical stability
    norm_render += epsilon
    norm_target += epsilon
    
    # Compute inner product of normalized vectors
    # Equivalent to sum( (z_r / (||z_r||+eps)) * (z_t / (||z_t||+eps)) )
    dot_product = sum(r * t for r, t in zip(z_render, z_target))
    similarity = dot_product / (norm_render * norm_target)
    
    return similarity
```

## Subtopics

### Cosine Similarity Map Computation
Computes a similarity volume $S_L$ by comparing annotated feature vectors against a full feature volume $\mathbf{F}$ using cosine similarity, enabling interactive feedback [S2]. For a class $C$ with annotation set $\mathcal{A}_C$, the similarity at voxel $i$ is the maximum average cosine similarity over all annotations $a \in \mathcal{A}_C$:
$$ S_L^C = \max_{a \in \mathcal{A}_C} \frac{1}{|\mathbf{F}|} \sum_{i \in \mathbf{F}} \frac{\mathbf{F}_a \cdot \mathbf{F}_i}{\|\mathbf{F}_a\|_2 \|\mathbf{F}_i\|_2} $$
The result $S_L^C \in [0, 1]^{W' \times H' \times D'}$ has the same spatial dimensions as $\mathbf{F}$ [S2]. To select specific spatial occurrences (e.g., one kidney among two), a proximity parameter $\tilde{p} \in [0, 1]$ scales the similarity map with distance to the closest annotation:
$$ P(x) = \max_{a \in \mathcal{A}_C} e^{-10\tilde{p}|x-a|} $$
where $x$ is the location in $\mathbb{R}^3$ [S2]. Computation takes a few milliseconds on CPU or GPU [S2].

### Thresholded Cosine Similarity Segmentation
Uses thresholded cosine similarity to compute the probability of a query matching a coordinate, replacing softmax with negative queries [S3]. For hard decomposition, if the similarity exceeds a user-defined threshold, the probability $p$ is set to 1; otherwise, it is set to 0 [S3]. This is used in NeRF editing to determine if a ray point matches a semantic query [S3].

### Class-Conditional Affinity Metric
A pairwise cosine similarity metric normalized per query to remove encoder-specific global structure, averaged by class pair to summarize within-class and between-class affinity [S4, unofficial]. For every non-self pair, the query-wise normalized affinity $a_{ij}$ is computed using the mean $\mu_j$ and standard deviation $\sigma_j$ of the non-self gallery for query $j$:
$$ a_{ij} = \frac{1}{2} \left( \frac{s_{ij} - \mu_j}{\sigma_j} + \frac{s_{ij} - \mu_i}{\sigma_i} \right) $$
where $s_{ij}$ is the raw cosine similarity between frozen 768-D representations [S4, unofficial]. This normalization ensures zero denotes the query-specific gallery average, not absolute similarity [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(d)$ per vector pair comparison, where $d$ is the embedding dimension. For volume-wide maps, $O(N \cdot d)$ where $N$ is the number of voxels [G]. Computation is lightweight, taking milliseconds on CPU or GPU [S2].
*   **Memory Complexity:** $O(d)$ for storing vectors. No additional large structures required beyond the feature volume itself [G].
*   **Strengths:** Scale-invariant; focuses on directional/semantic information in latent spaces; robust to activation statistics and training dynamics [S1, unofficial]; computationally efficient [S2].
*   **Limitations:** Ignores magnitude information; sensitive to the quality of the feature extractor; may detect multiple occurrences of a structure globally, requiring proximity filtering [S2].
*   **When to Use:** When comparing latent representations where orientation matters more than magnitude (e.g., deep learning features); for interactive transfer function design where speed is critical [S2].
*   **When Not to Use:** When magnitude carries essential semantic information; when individual feature dimension agreement is more important than global orientation (use Pearson/Spearman instead) [S1, unofficial].

## Background
It is used to factor out vector magnitude variations and focus on directional information in latent representations produced by deep networks [S1, unofficial]. It is employed in segmentation-based transfer function design [S2], NeRF editing via feature field distillation [S3], and 3D Gaussian splatting analysis [S4, unofficial].

## Sources
[S1] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
[S2] Leveraging Self-Supervised Vision Transformers for Segmentation-Based Transfer Function Design., https://doi.org/10.1109/tvcg.2024.3401755, fetched 2026-10-26
[S3] Decomposing NeRF for Editing Via Feature Field Distillation, https://doi.org/10.52202/068431-1694, fetched 2026-10-26
[S4] Gaussian-JEPA: Joint-Embedding Predictive Learning for 3D Gaussian Splats, https://arxiv.org/abs/2608.15651v1, fetched 2026-10-26 (unofficial)
