# Cosine Similarity

Also called: Cosine Similarity on Unit Hypersphere

## Overview
Cosine similarity measures the angular alignment between two vectors by computing the inner product of their L2-normalized forms, effectively factoring out magnitude variations to focus on directional information [S1, unofficial]. In volume rendering, this metric is used to compare latent feature vectors extracted from volumetric data against reference annotations or exemplars, enabling semantic classification and transfer function design that is robust to scale and activation statistics [S1, unofficial][S2]. Unlike Euclidean distance, which is sensitive to the norm of the vectors, cosine similarity isolates the semantic content encoded in the orientation of latent representations, making it particularly suitable for deep learning embeddings where magnitude may be influenced by training dynamics or scale [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Two latent representation vectors $z_{render}, z_{target} \in \mathbb{R}^d$ [S1, unofficial]. In the context of volume rendering, these are feature vectors extracted from the volume data (e.g., via a Vision Transformer) [S2].
*   **Output:** A scalar similarity score $sim \in [-1, 1]$ (typically $[0, 1]$ for non-negative embeddings) representing the cosine of the angle between the vectors [S1, unofficial].

**Data Structures:**
*   **Latent Vector ($z$):** A dense vector in $\mathbb{R}^d$. The dimension $d$ depends on the feature extractor (e.g., 768 for DINO ViT [S2], [S4, unofficial]).
*   **Feature Volume ($F$):** A 3D grid where each voxel stores a latent vector $F_i \in \mathbb{R}^d$ [S2].
*   **Annotation Set ($A_C$):** A set of indices or locations corresponding to user-annotated voxels for a specific class $C$ [S2].

**Steps:**
1.  **L2-Normalization:** Map each latent vector $z$ onto the unit hypersphere $S^{d-1}$ by dividing by its L2 norm plus a small stability constant $\epsilon$ [S1, unofficial]:
    $$ \hat{z} = \phi(z) = \frac{z}{\|z\|_2 + \epsilon} $$
    where $\epsilon > 0$ is a small constant added for numerical stability [S1, unofficial].
2.  **Inner Product:** Compute the similarity score as the dot product of the normalized vectors $\hat{r}$ and $\hat{t}$:
    $$ sim = \hat{r}^\top \hat{t} = \cos \theta $$
    where $\theta = \angle(\hat{r}, \hat{t})$ is the angle between the vectors [S1, unofficial]. Since $\|\hat{r}\|_2 = \|\hat{t}\|_2 = 1$, this inner product directly reflects angular agreement [S1, unofficial].

**Parameters:**
*   **$\epsilon$:** A small positive constant for numerical stability in the denominator [S1, unofficial]. Value not given in the sources.
*   **Threshold:** A scalar value used to binarize similarity scores for segmentation (e.g., $p=1$ if $sim > threshold$, else $p=0$) [S3].

**Edge Cases and Pitfalls:**
*   **Zero Vector:** If a latent vector is zero, the L2 norm is zero. The addition of $\epsilon$ prevents division by zero [S1, unofficial].
*   **Magnitude Sensitivity:** Cosine similarity ignores magnitude. If semantic information is encoded in the norm (e.g., confidence or intensity magnitude), cosine similarity may fail [S1, unofficial].
*   **Global Structure:** Standard cosine similarity may capture encoder-specific global structure rather than local semantic affinity. Query-wise normalization may be required to remove these offsets [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cosine_similarity(z1, z2, epsilon=1e-8):
    """
    Computes cosine similarity between two vectors z1 and z2.
    
    Args:
        z1: List or array of floats, dimension d.
        z2: List or array of floats, dimension d.
        epsilon: Small constant for numerical stability.
        
    Returns:
        Float similarity score in [-1, 1].
    """
    # Compute L2 norms
    norm1 = math.sqrt(sum(x**2 for x in z1)) + epsilon
    norm2 = math.sqrt(sum(x**2 for x in z2)) + epsilon
    
    # Compute dot product
    dot_product = sum(x * y for x, y in zip(z1, z2))
    
    # Compute cosine similarity
    sim = dot_product / (norm1 * norm2)
    
    # Clamp to [-1, 1] to handle floating point errors
    return max(-1.0, min(1.0, sim))
```

## Subtopics

### Cosine Similarity Map Computation
Computes a similarity volume $S_L$ by comparing annotated feature vectors against the full feature volume $F$ using cosine similarity, enabling interactive feedback [S2]. It allows users to annotate voxels and immediately see regions with similar semantic features [S2].
*   **Formula:** The similarity for class $C$ is computed as:
    $$ S_L^C = \max_{a \in A_C} \frac{1}{|F|} \sum_{i \in F} \frac{F_a \cdot F_i}{\|F_a\|_2 \|F_i\|_2} $$
    where $A_C$ is the set of annotations for class $C$, $F_a$ is the feature vector at annotation $a$, and $F_i$ is the feature vector at voxel $i$ [S2]. The result is a volume $S_L^C \in [0, 1]^{W' \times H' \times D'}$ [S2].
*   **Proximity Scaling:** To select spatially local structures, the similarity map can be scaled by a proximity parameter $\tilde{p} \in [0, 1]$:
    $$ P(x) = \max_{a \in A_C} e^{-10\tilde{p}|x-a|} $$
    where $x$ is the location in $\mathbb{R}^3$ and $a$ is an annotation location [S2].
*   **Performance:** Computation takes a few milliseconds on CPU or GPU [S2].

### Thresholded Cosine Similarity Segmentation
Uses thresholded cosine similarity to directly compute the probability of a query for segmentation, instead of using softmax with negative queries [S3].
*   **Method:** For each point, the cosine similarity to a set of queries is computed. If the similarity exceeds a user-defined threshold, the probability $p$ is set to 1; otherwise, it is set to 0 [S3]. This provides a hard decomposition for editing or segmentation tasks [S3].

### Class-Conditional Affinity Metric
A pairwise cosine similarity metric normalized per query to remove encoder-specific global structure, averaged by class pair to summarize within-class and between-class affinity [S4, unofficial].
*   **Method:** For every non-self pair, compute the query-wise normalized affinity $a_{ij}$ using the mean $\mu_j$ and standard deviation $\sigma_j$ of the non-self gallery for each query $i$:
    $$ a_{ij} = \frac{1}{2} \left( \frac{s_{ij} - \mu_j}{\sigma_j} + \frac{s_{ij} - \mu_i}{\sigma_i} \right) $$
    where $s_{ij}$ is the raw cosine similarity between representations $i$ and $j$ [S4, unofficial]. The affinity is then averaged by class pair [S4, unofficial].
*   **Parameters:** Embedding dimension is typically 768 [S4, unofficial]. Normalization is query-wise using gallery mean and standard deviation [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(d)$ per vector pair comparison, where $d$ is the embedding dimension [S1, unofficial]. For a full volume comparison, it is $O(|F| \cdot d)$ [S2].
*   **Memory Complexity:** $O(d)$ to store the normalized vectors [S1, unofficial]. For volume-wide similarity maps, $O(|F| \cdot d)$ to store the feature volume and $O(|F|)$ for the similarity map [S2].
*   **Strengths:** Scale-invariant; focuses on directional/semantic information; robust to magnitude variations caused by activation statistics or training dynamics [S1, unofficial]. Computationally lightweight, allowing for interactive feedback (milliseconds) [S2].
*   **Limitations:** Ignores magnitude information, which may be semantically relevant in some contexts [S1, unofficial]. Standard cosine similarity may capture global encoder structure rather than local affinity, requiring normalization [S4, unofficial].
*   **When to Use:** When comparing latent representations from deep networks where semantic content is encoded in orientation rather than norm [S1, unofficial]. When interactive feedback is required for transfer function design [S2].
*   **When Not to Use:** When magnitude carries critical semantic information [S1, unofficial]. When local feature agreement (e.g., Pearson correlation) is more important than global direction [S1, unofficial].

## Background
Cosine similarity on the unit hypersphere was introduced in the context of probing vision models for 3D scene understanding using differentiable rendering [S1, unofficial]. It was adopted to factor out vector magnitude variations in latent representations produced by deep networks, which often encode semantic content primarily through vector orientation [S1, unofficial]. The method has been applied in various volume rendering and 3D vision tasks, including segmentation-based transfer function design using self-supervised vision transformers [S2], NeRF decomposition for editing via feature field distillation [S3], and joint-embedding predictive learning for 3D Gaussian splats [S4, unofficial].

## Sources
[S1] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
[S2] Leveraging Self-Supervised Vision Transformers for Segmentation-Based Transfer Function Design., https://doi.org/10.1109/tvcg.2024.3401755, fetched 2026-10-26
[S3] Decomposing NeRF for Editing Via Feature Field Distillation, https://doi.org/10.52202/068431-1694, fetched 2026-10-26
[S4] Gaussian-JEPA: Joint-Embedding Predictive Learning for 3D Gaussian Splats, https://arxiv.org/abs/2608.15651v1, fetched 2026-10-26 (unofficial)
