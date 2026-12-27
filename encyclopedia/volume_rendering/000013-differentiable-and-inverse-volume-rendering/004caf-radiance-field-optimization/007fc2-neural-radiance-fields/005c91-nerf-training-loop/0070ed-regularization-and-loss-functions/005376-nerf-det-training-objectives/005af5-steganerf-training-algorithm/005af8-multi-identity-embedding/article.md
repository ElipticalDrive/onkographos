# Multi-Identity Embedding
## Overview
Multi-Identity Embedding is a method for identifying contributing users in collaborative Neural Radiance Field (NeRF) training by embedding customized hidden information about specific clusters of training views [S1]. It solves the problem of scalable attribution in multi-user scenarios by allowing a single NeRF model to hide distinct identities for different spatial regions without requiring model retraining for each new watermark [S1]. Unlike prior approaches that embed only a single global watermark, this method assigns identity information to specific clusters of anchor views, preventing false positives for unmarked identities [S1]. It builds on [StegaNeRF Training Algorithm](16783-steganerf-training-algorithm.md) [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A collection of user-uploaded training images with associated camera poses [S1].
*   **Output:** A trained NeRF model with a modified classifier network capable of recovering specific contributor identities conditioned on the rendering viewpoint [S1].

**Data Structures:**
*   **Classifier Network ($F_{\phi_c}$):** A neural network component that outputs a probability distribution over $M+1$ classes: $M$ classes corresponding to specific contributor clusters, and one additional class for "unmarked" identities [S1].

**Steps:**
1.  **Anchor Selection:** Select $M$ anchor views with distinct viewing positions from the training set [S1].
2.  **Cluster Formation:** For each anchor view, find the $K$ nearest neighbor views based on viewing position to form a cluster [S1]. Each cluster is assumed to share a common contributor identity [S1].
3.  **Network Modification:** Modify the classifier network $F_{\phi_c}$ to output $M$-class cluster predictions plus one class for identities outside the $M$ clusters [S1].
4.  **Loss Computation for Unmarked Views:** For poses outside the $M$ clusters, compute the decoding loss $L_{dec}$ and the reconstruction loss $L^{-dec}$ to ensure no information is recovered for unmarked identities, thereby preventing false positives [S1].

**Formulas:**
*   $L_{dec}$: Classification loss applied to unmarked poses to force the classifier to predict the "unmarked" class [S1].
*   $L^{-dec}$: Reconstruction loss applied to unmarked poses to ensure no hidden identity information is recoverable [S1].

**Parameters:**
*   $M$: Number of anchor views/clusters. Typical value: 3 [S1].
*   $K$: Number of nearest neighbours per anchor. Typical value: 20 [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def euclidean_distance(p1, p2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

def multi_identity_embedding(training_views, M=3, K=20):
    # Step 1: Select M anchor views with different viewing positions
    # [G] Sources specify random selection from the training set
    anchors = random.sample(training_views, M)
    
    # Step 2: Find K nearest neighbour views to each anchor to form clusters
    clusters = []
    for anchor in anchors:
        distances = [euclidean_distance(anchor['pose'], view['pose']) for view in training_views]
        sorted_indices = sorted(range(len(distances)), key=lambda i: distances[i])
        neighbors = [training_views[i] for i in sorted_indices[:K]]
        clusters.append(neighbors)
        
    # Step 3: Modify classifier network F_phi_c to output M+1 classes
    # M classes for clusters, 1 class for unmarked identities
    # [G] Standard neural network classification head implementation
    classifier = ClassifierNetwork(num_output_classes=M + 1)
    
    # Step 4: Compute losses for unmarked views to prevent false positives
    def compute_losses(batch):
        total_loss = 0.0
        unmarked_views = []
        for view in batch:
            is_marked = any(view in cluster for cluster in clusters)
            if not is_marked:
                unmarked_views.append(view)
                
        if unmarked_views:
            # L_dec ensures the classifier predicts the 'unmarked' class correctly
            # [G] Standard categorical cross-entropy computation
            loss_dec = cross_entropy(classifier(unmarked_views), target_class=M)
            # L^-dec ensures no hidden information is recoverable for unmarked views
            # [G] Standard reconstruction loss computation
            loss_minus_dec = reconstruction_loss(classifier(unmarked_views), target=None)
            total_loss += loss_dec + loss_minus_dec
        return total_loss
    return classifier, compute_losses
```

## Subtopics

### [MultiNeRF](17853-multinerf.md)
A 3D watermarking method that embeds multiple uniquely keyed watermarks within images rendered by a single NeRF model, specifically extending the TensoRF architecture. It solves the problem of scalable, robust digital watermarking in 3D scenes by allowing distinct messages to be identified by unique integer IDs at rendering time, without requiring model retraining for each new watermark. Unlike prior approaches that embed only a single watermark, MultiNeRF accommodates multiple distinct messages as an additional model input, maintaining high visual quality by isolating watermark features in a dedicated grid rather than entangling them with scene appearance. Choose it when scalable multi-message watermarking is required without retraining.

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources. [S1]
*   **Measured Performance:** The method was evaluated on the NeRF-W dataset using a network backbone similar to NeRFW [S1]. Qualitative results show successful recovery of User A, User B, and User C identities within their respective clusters, with low recovery scores for unmarked identities (e.g., 0.2368 for User A's identity in an unmarked region) [S1].
*   **Strengths:** Allows scalable, robust digital watermarking in 3D scenes by accommodating multiple distinct messages as an additional model input [S1].
*   **Limitations:** Requires careful selection of anchor views and nearest neighbours to ensure cluster separation [S1].
*   **When to use:** When identifying contributing users in collaborative NeRF projects is required [S1].
*   **When not to use:** Not given in the sources. [S1]

## Background
Multi-Identity Embedding was introduced in the paper "StegaNeRF: Embedding Invisible Information within Neural Radiance Fields" [S1]. It addresses the scenario where a collection of user-uploaded training images is used to generate a NeRF, and it is meaningful to identify the contributing users in the rendered output [S1]. The method extends the StegaNeRF framework to handle multiple identities simultaneously [S1].

## Sources
[S1] StegaNeRF: Embedding Invisible Information within Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.00047, fetched 2026-10-26
