# CNN-based Image Retrieval

Also called: AlexNet retrieval, CNN-Based Image Matching, Image retrieval compartment

## Overview
CNN-based Image Retrieval is a method for classifying volume data regions by matching high-level spatial semantics extracted from co-planar images against a knowledge database [S1]. It solves the problem of differentiating Segments of Interest (SOIs) that share similar intensity profiles but possess distinct visual textures or shapes, which intensity-based methods alone cannot distinguish [S1]. Unlike sibling methods that rely on statistical correlations or range-space segmentation, this approach leverages deep learning features to capture regional semantics [S1].

## How it works
**Inputs:**
*   A Transfer Function Input Query (TIQ) consisting of a set of image pairs $q_i$ extracted from the volume data along a ray [S1].
*   A knowledge database containing reference image pairs $c_i$ aligned with the same primary axes [S1].
*   A pre-trained AlexNet model [S1].

**Outputs:**
*   A similarity score (Euclidean distance) between the query and database entries [S1].
*   A ranked list of retrieved database entries used for transfer function design [S1].

**Data Structures:**
*   **Image Pair:** Two co-planar images extracted from the volume along a ray, aligned with primary axes [S1].
*   **Feature Vector:** A 4096-dimensional vector extracted from the FC7 layer of AlexNet [S1].

**AlexNet Architecture Layout:**
The network consists of 7 trainable layers with 60 million parameters [S1]:
1.  **Conv1:** 96 kernels, $11 \times 11$ size, stride 4 [S1].
2.  **Conv2:** 256 kernels, $5 \times 5$ size [S1].
3.  **Conv3-5:** Connected without pooling [S1].
4.  **FC6:** 4096 dimensions [S1].
5.  **FC7:** 4096 dimensions (used as feature extractor) [S1].
6.  **FC8:** 1000 dimensions [S1].

**Algorithm Steps:**
1.  Extract two co-planar images along the ray from the TIQ [S1].
2.  Process each image in the query pair $q_i$ through the pre-trained AlexNet network [S1].
3.  Obtain the 4096-dimensional feature vector from the FC7 layer for each image [S1].
4.  Calculate the Euclidean distance between the CNN feature vectors of the query image $q_i$ and the corresponding database image $c_i$ aligned with the same primary axes [S1].
    $$ D(q_i, c_i) = \| \mathbf{f}(q_i) - \mathbf{f}(c_i) \|_2 $$
    Where $\mathbf{f}(\cdot)$ is the feature extraction function outputting the FC7 layer [S1].
5.  Rank database entries based on the calculated Euclidean distances [S1].
6.  In the two-stage method, re-rank the top $N$ results from the CNN retrieval based on the similarity of intensity profiles using Dynamic Time Warping (DTW) [S1].

**Parameters:**
*   **Network:** AlexNet [S1].
*   **Pre-training:** ImageNet 1.2 million natural images [S1].
*   **Feature Layer:** FC7 (4096 dimensions) [S1].
*   **Metric:** Euclidean Distance [S1].

**Edge Cases and Pitfalls:**
*   **Medical vs. Natural Images:** Deeper networks (GoogleNet, ResNet) may perform worse on medical images because they learn data-specific features relevant to general images, which are less generalizable to medical imagery [S1]. AlexNet was selected for having the highest average recall (0.719) compared to these deeper networks [S1].
*   **Intensity Ambiguity:** This method is specifically designed to handle cases where intensity profile retrieval fails, such as for arteries, kidneys, and spleens, which have similar intensity values but different spatial semantics [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cnn_image_retrieval(query_pairs, database_pairs):
    # Extract 4096-dimensional features from FC7 layer for all images [S1]
    query_feats = [extract_fc7_features(img) for pair in query_pairs for img in pair]
    db_feats = [extract_fc7_features(img) for pair in database_pairs for img in pair]
    
    ranked_indices = []
    for i in range(len(query_pairs)):
        # Compare corresponding images aligned with same primary axes [S1]
        d1 = euclidean_distance(query_feats[2*i], db_feats[2*i])
        d2 = euclidean_distance(query_feats[2*i+1], db_feats[2*i+1])
        total_dist = d1 + d2
        ranked_indices.append((total_dist, i))
    
    ranked_indices.sort(key=lambda x: x[0])
    # Second stage: re-rank top N results based on intensity profile similarity (DTW) [S1]
    return [idx for _, idx in ranked_indices]

def extract_fc7_features(image):
    # Applies AlexNet architecture sequentially: Conv1(96, 11x11, stride 4) -> Pool -> Conv2(256, 5x5) -> Pool -> Conv3-5(no pool) -> FC6(4096) -> FC7(4096) [S1]
    # Standard forward pass operations applied sequentially [G]
    # Returns the 4096-dimensional feature vector from the FC7 layer [S1]
    return [0.0] * 4096 # Conceptual forward pass applying specified layers [G]

def euclidean_distance(v1, v2):
    return sum((a - b)**2 for a, b in zip(v1, v2))**0.5
```

## Subtopics

### Two-Stage Retrieval
Combines CNN-based image retrieval with intensity profile retrieval (DTW) [S1]. The CNN stage provides spatial semantics, while the intensity stage refines the ranking [S1]. This combination outperforms either method alone, especially for organs like arteries and kidneys [S1].

### AlexNet Selection
AlexNet is chosen over deeper networks (GoogleNet, ResNet) for medical image retrieval due to better generalizability and higher average recall (0.719) [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the inference time of AlexNet for each image pair [S1]. AlexNet has 7 trainable layers and 60 million parameters [S1].
*   **Memory Complexity:** Requires storing the 4096-dimensional feature vectors for the database and query images [S1].
*   **Performance:** Achieves an average recall of 0.719 on medical images [S1].
*   **Strengths:** Provides regional image semantics (shapes, textures, spatial relationships) that differentiate SOIs with similar intensity values [S1].
*   **Limitations:** Relies on a pre-trained model that may not be perfectly optimized for medical data compared to natural data, though it outperforms deeper networks in this context [S1].
*   **When to use:** When intensity-based methods fail to distinguish between SOIs with similar intensity profiles but different visual structures (e.g., liver, artery, kidney) [S1].

## Background
This method was introduced by Younhyun Jung et al. in the paper "A Transfer Function Design for Medical Volume Data Using a Knowledge Database Based on Deep Image and Primitive Intensity Profile Features Retrieval" [S1]. It builds on [Similarity-based Classification](12242-similarity-based-classification.md) by extending knowledge database matching with deep learning features [S1].

## Sources
[S1] A Transfer Function Design for Medical Volume Data Using a Knowledge Database Based on Deep Image and Primitive Intensity Profile Features Retrieval, https://doi.org/10.1007/s11390-024-3419-7, fetched 2026-10-27
