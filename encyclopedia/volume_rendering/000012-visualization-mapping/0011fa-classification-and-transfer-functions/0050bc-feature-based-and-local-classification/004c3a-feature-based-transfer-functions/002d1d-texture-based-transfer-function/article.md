# Texture-based Transfer Function

Also called: Texture-based TF, tbTF

## Overview
The Texture-based Transfer Function (tbTF) is a feature-based classification method that maps volume data to color and opacity using 21 input metrics: the scalar data value and 20 texture metrics derived from first-order statistics, second-order statistics, and run-length matrices [S1]. It distinguishes features based on their textural properties rather than just intensity or geometry [S1]. Unlike simpler methods, tbTF is typically automatic or semi-automatic, using clustering or manual weighting to define classification boundaries [S1]. It is distinct from its siblings because it relies on a high-dimensional metric space (21 dimensions) for classification, making it computationally expensive during preprocessing but capable of separating visually similar structures with different textures [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume $V$ [S1].
*   **Output:** A 2D Look-Up Table (LUT) mapping classification labels (or metric values) to color and opacity [S1].

**Data Structures:**
*   **Preprocessing:** Requires up to 20 auxiliary volumes, one for each statistical metric [S1]. Additionally, two specific volumes are required for Gray Level Co-occurrence Matrices (GLCM) and run-length matrices [S1].
*   **Rendering:** A 2D LUT [S1]. During rendering, either a label volume (1 additional volume) or the full set of metric volumes (21 additional volumes) is accessed [S1]. Each sample performs 2 3D texture lookups per sample if using labels (data + label) or 21 if using metrics (data + metrics) [S1].

**Algorithm Steps:**
1.  **Metric Computation:** Compute 20 texture metrics for the input volume [S1]. These are categorized as six 1st order statistics, seven 2nd order statistics, and seven run-length matrices [S1].
2.  **Specification (Classification Definition):** Choose one of the following modes to define the transfer function [S1]:
    *   **Fully Automatic:** Input the desired number of structures $N$ [S1]. Perform clustering on the 21-dimensional feature space (data value + 20 metrics) to identify $N$ clusters [S1]. Map each cluster to a distinct color/opacity [S1].
    *   **Semi-Automatic (Manual Weighting):** Manually assign weights to specific statistics among the 20 metrics [S1]. Define classification boundaries based on the weighted combination of metrics [S1].
    *   **Semi-Automatic (Two Structures):** Specify two distinct structures to be distinguished [S1]. The system computes boundaries that separate these two structures based on their metric profiles [S1].
    *   **Semi-Automatic (Single Structure):** Mark a single structure of interest [S1]. The system computes boundaries to separate this marked structure from the rest of the volume [S1].
3.  **LUT Generation:** Map the resulting classification labels (or metric values) to the 2D LUT for rendering [S1].

**Parameters:**
*   **Number of Structures ($N$):** Required for the fully automatic mode [S1].
*   **Metric Weights:** Required for the manual weighting semi-automatic mode [S1].
*   **Resolution:** Texture analysis does not strictly require full volume resolution; lower resolution can be used to trade precision for speed [S1].

**Edge Cases and Pitfalls:**
*   **Noise Sensitivity:** The method requires very clean datasets [S1]. Noise significantly degrades texture analysis, making it difficult to distinguish features [S1].
*   **Automatic Mode Risks:** The fully automatic clustering method is barely controllable, has poor ability to emphasize specific determined features, and carries a high risk of wrong results or critical misinterpretation [S1].
*   **Complexity:** Computing the metrics and performing clustering is very expensive [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_tbtf(volume, mode, params):
    # Step 1: Compute 20 texture metrics for the volume
    # Sources do not provide the exact mathematical formulas for the 20 metrics [S1].
    metrics_volumes = compute_texture_metrics(volume)
    
    # Step 2: Specification based on mode
    if mode == 'automatic':
        num_structures = params['num_structures']
        # Flatten metrics into feature vectors for clustering
        feature_vectors = [m.flatten() for m in metrics_volumes]
        feature_vectors = list(zip(*feature_vectors))
        # Cluster into num_structures groups
        # Sources do not specify the clustering algorithm [S1].
        labels = cluster(feature_vectors, num_structures)
        # Map clusters to colors
        lut = map_clusters_to_lut(labels)
    elif mode == 'manual_weighting':
        weights = params['weights']
        # Compute weighted combination of metrics
        weighted_metrics = [sum(w * m for w, m in zip(weights, metrics_volumes))]
        # Define boundaries based on weighted metrics
        # Sources do not specify the boundary definition method [S1].
        labels = define_boundaries_manual(weighted_metrics)
        lut = map_labels_to_lut(labels)
    elif mode == 'two_structures':
        struct_a = params['structure_a']
        struct_b = params['structure_b']
        # Distinguish between struct_a and struct_b based on metrics
        # Sources do not specify the distinction algorithm [S1].
        labels = distinguish_two_structures(volume, metrics_volumes, struct_a, struct_b)
        lut = map_labels_to_lut(labels)
    elif mode == 'single_structure':
        struct = params['structure']
        # Separate marked structure from rest
        # Sources do not specify the separation algorithm [S1].
        labels = separate_single_structure(volume, metrics_volumes, struct)
        lut = map_labels_to_lut(labels)
        
    return lut

def compute_texture_metrics(volume):
    # Sources do not provide the exact mathematical formulas for the 20 metrics [S1].
    # Computes 6 first-order, 7 second-order, and 7 run-length metrics.
    pass

def cluster(feature_vectors, num_structures):
    # Sources do not specify the clustering algorithm [S1].
    pass

def map_clusters_to_lut(labels):
    # Maps each cluster to a distinct color/opacity [S1].
    pass

def apply_weights(metrics_volumes, weights):
    # Computes weighted combination of metrics [S1].
    pass

def define_boundaries_manual(weighted_metrics):
    # Sources do not specify the boundary definition method [S1].
    pass

def map_labels_to_lut(labels):
    # Maps classification labels to the 2D LUT for rendering [S1].
    pass

def distinguish_two_structures(volume, metrics_volumes, struct_a, struct_b):
    # Sources do not specify the distinction algorithm [S1].
    pass

def separate_single_structure(volume, metrics_volumes, struct):
    # Sources do not specify the separation algorithm [S1].
    pass
```

## Subtopics

### Texture-based Transfer Function (Convolutional Extractor)
This variant represents a transfer function as a raw discretized texture $T$ and processes it using a 1D convolutional extractor to produce a fixed-length TF descriptor [S2]. The architecture consists of three Conv blocks, each containing a 1D convolution (stride=2), Mish activation, and instance normalization [S2]. After these blocks, an Average Pooling layer reduces the $32 \times 512$ feature to a spatial resolution of 16 [S2]. The pooled feature is flattened and fed into a final Multi-Layer Perceptron (MLP) which outputs a TF descriptor of size 64 [S2]. This method is used for deep learning-based TF representation and prediction [S2].

## Operating characteristics
*   **Time Complexity:** Preprocessing is very expensive due to the computation of 20 metrics and clustering [S1]. Real-time capability is No [S1].
*   **Memory Complexity:** High memory consumption during preprocessing, requiring up to 20 auxiliary volumes plus GLCM and run-length volumes [S1]. During rendering, memory usage is 1 additional volume if labels are used, or 21 additional volumes if metrics are used directly [S1].
*   **Performance:** The method is not limited to small datasets if lower resolution is accepted for texture analysis, trading time for precision [S1].
*   **Strengths:** Capable of distinguishing features based on texture [S1].
*   **Limitations:** High computational cost, poor controllability in automatic mode, poor ability to emphasize determined features, high risk of wrong results or misinterpretation, and sensitivity to noise requiring very clean datasets [S1].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The tbTF was introduced by [CR08] and is compared against other TF types (1D, gradient-based, curvature-based, size-based, distance-based) in a survey of transfer functions suitable for volume rendering [S1]. The survey highlights that tbTF differs massively from other TFs in the number of metrics used (21 vs. 1-2) [S1]. The method is particularly relevant in medical visualization where distinguishing tissues with similar densities but different internal structures is necessary [S1].

## Sources
[S1] A Survey of Transfer Functions Suitable for Volume Rendering, https://doi.org/10.2312/vg/vg10/077-083, fetched 2026-10-26
[S2] Deep Volumetric Ambient Occlusion, https://arxiv.org/abs/2008.08345v2, fetched 2026-10-26
