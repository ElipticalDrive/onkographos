# Adaptive K-means for Normals

Also called: Adaptive K-means Clustering for Normals

## Overview
Adaptive K-means for Normals is an algorithm to adaptively determine the number of clusters $k$ for surface normals within a superpixel $A$, up to a maximum limit $k_{max}$ [S1]. It addresses the problem where photometric homogeneity inside individual superpixels fails to support correct geometric partition of textureless surface areas, such as confusing corners [S1]. The method adaptively increases the cluster count until the internal smoothness of all resulting clusters exceeds a threshold $\tau_n$ [S1]. It processes the normals generated from superpixels produced by [SLIC Superpixel Segmentation with Agglomerative Clustering](11782-slic-superpixel-segmentation-with-agglomerative-clustering.md) [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of normals $\{n\}$ belonging to a single superpixel $A$ [S1].
*   **Parameters:** Smoothness threshold $\tau_n = 0.9$, maximum clustering limit $k_{max} = 3$ [S1].
*   **Output:** A list of principal normals, one for each identified cluster [S1].

**Data Structures:**
*   $\{n\}$: A list or array of 3D normal vectors [S1].
*   $\{n\}_j$: The subset of normals assigned to cluster $j$ [S1].
*   $\delta(\{n\}_j)$: A scalar smoothness metric for cluster $j$ [S1]. The source defines the condition $\delta(\{n\}_j) > \tau_n$ but does not provide the explicit formula for $\delta$ [G]. In the context of normal clustering, $\delta$ typically represents the mean cosine similarity or the inverse of the variance of the normals within the cluster [G].
*   $n_{principal}$: The centroid normal of a cluster [S1].

**Steps:**
1.  Initialize $k = 1$ and an empty output list `output` [S1].
2.  While $k \le k_{max}$:
    a.  Perform K-means clustering on $\{n\}$ with $k$ clusters to obtain clusters $\{\{n\}_j\}_{j=1}^k$ [S1].
    b.  Check if the smoothness condition holds for all clusters: if $\forall j \in \{1, \dots, k\}, \delta(\{n\}_j) > \tau_n$:
        i.  For each cluster $\{n\}_j$:
            1.  Calculate the principal normal: $n_{principal} = \frac{1}{|\{n\}_j|} \sum_{n \in \{n\}_j} n$ [S1].
            2.  Append $n_{principal}$ to `output` [S1].
        ii. Break the loop [S1].
    c.  Else: Increment $k = k + 1$ [S1].
3.  Return `output` [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_kmeans_normals(normals, tau_n=0.9, k_max=3):
    """
    Adaptive K-means clustering for normals.
    
    Args:
        normals: List of 3D normal vectors.
        tau_n: Smoothness threshold.
        k_max: Maximum number of clusters to try.
        
    Returns:
        List of principal normal vectors.
    """
    output = []
    k = 1
    
    while k <= k_max:
        # Standard K-means routine required; returns a list of k clusters
        clusters = standard_kmeans(normals, k)
        
        all_smooth = True
        for cluster_normals in clusters:
            delta = compute_smoothness(cluster_normals)
            if delta <= tau_n:
                all_smooth = False
                break
        
        if all_smooth:
            for cluster_normals in clusters:
                centroid = [0.0, 0.0, 0.0]
                for n in cluster_normals:
                    centroid[0] += n[0]
                    centroid[1] += n[1]
                    centroid[2] += n[2]
                n_principal = [c / len(cluster_normals) for c in centroid]
                n_principal = normalize(n_principal)
                output.append(n_principal)
            break
        else:
            k += 1
            
    return output

def compute_smoothness(normals):
    """
    Computes the mean cosine similarity of normals to their centroid [G].
    """
    if not normals:
        return 0.0
    centroid = [0.0, 0.0, 0.0]
    for n in normals:
        centroid[0] += n[0]
        centroid[1] += n[1]
        centroid[2] += n[2]
    centroid = [c / len(normals) for c in centroid]
    centroid = normalize(centroid)
    similarities = [dot(n, centroid) for n in normals]
    return sum(similarities) / len(similarities)

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if length > 0:
        return [x / length for x in v]
    return [0.0, 0.0, 0.0]

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
```

**Edge Cases and Pitfalls:**
*   If $k$ reaches $k_{max}$ and the smoothness condition is still not met, the loop terminates without adding the current clusters to the output [S1]. The source does not specify behavior if the condition is never met within $k_{max}$ [S1].
*   Precision issues in normal normalization should be handled [G].

## Subtopics

### Textureless Surface Area Handling
A scheme to handle textureless surface areas by leveraging superpixel homogeneity and adaptive K-means clustering to extract principal normals [S1]. It identifies textureless superpixels as those whose smoothness score exceeds 0.9 [S1]. It conducts adaptive K-means clustering on these superpixels to extract principal normals, assigns internal pixels with their corresponding principal normals to obtain a clustered normal map, and conducts mesh-guided consistency among multi-view images on the clustered normal maps [S1]. The resulting smooth normal maps are used to regularize the learning of the neural implicit surface in HelixSurf [S1]. For textureless areas totally not covered by MVS predictions, it initializes with normals generated using the Manhattan assumption [S1]. A pitfall is that photometric homogeneity inside superpixels may not support correct geometric partition of textureless areas, such as confusing corners [S1].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources. The method involves iterative K-means runs up to $k_{max}$ (typically 3), which is computationally light relative to the overall HelixSurf pipeline [S1].

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Adaptively handles textureless regions where standard segmentation fails, improving geometric accuracy for neural implicit surface learning [S1].
*   **Limitations:** Relies on the assumption that textureless areas have low smoothness scores in the superpixel metric; may confuse geometric features like corners if photometric homogeneity is misleading [S1].

**When to Use:**
Use when processing superpixels in textureless regions where standard segmentation fails to capture geometric boundaries [S1].

## Background
Originated in the HelixSurf paper [S1]. It is part of the HelixSurf framework for robust and efficient neural implicit surface learning of indoor scenes [S1]. The method is specifically designed to address the limitations of Multi-View Stereo (MVS) in textureless areas by using superpixel-based adaptive clustering to regularize normal maps [S1].

## Sources
[S1] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
