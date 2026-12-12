# Local Data Models for Probabilistic Transfer Function Design

Also called: Local GMM Classification, Probabilistic Transfer Function Design

## Overview
Local Data Models for Probabilistic Transfer Function Design is an interactive method for multi-dimensional transfer function design that couples high-dimensional, probabilistic, data-centric segmentation with direct 3D spatial interaction [S1, unofficial]. It solves the problem of unintuitive histogram-based selection and the overgeneralization tendency of global Gaussian Mixture Models (GMMs) by fitting variable GMMs to user-specified local subsets of data [S1, unofficial]. Unlike global fitting methods that may produce numerous small Gaussians in high-density regions, this approach guides local feature classification, allowing users to define material types via spherical selection in volume space [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset containing scalar and gradient magnitude features, a user-defined spherical selection region in 3D space, a probability gradient threshold $\delta$, and a confidence threshold for initial classification [S1, unofficial].
*   **Output:** A probabilistic data model (a mixture of GMMs) representing a specific material class, and a classification mask for the volume voxels [S1, unofficial].

**Data Structures:**
*   **Histogram Selection:** A subset of the high-dimensional histogram corresponding to voxels within the user's spherical selection tool, serving as the training data for the local model [S1, unofficial].
*   **Local GMM:** A mixture of Gaussian components fitted to the selected histogram subset, following standard GMM definitions [G].
*   **Classification Mask:** A data structure storing the class membership probability for each voxel, with previously classified voxels marked to prevent re-classification [S1, unofficial].

**Algorithm Steps:**

1.  **User Selection:** The user moves a spherical selection tool along the surface of the unclassified volume to provide feature samples [S1, unofficial].
2.  **Histogram Mapping:** The selected voxels are mapped to their feature values, forming a partial histogram selection that serves as the basis for local data model estimation [S1, unofficial].
3.  **Local Model Estimation:** A mixture of GMMs is fitted to the selected histogram subset using unsupervised learning and one-class classification to model the selected samples as random variables from multiple probabilistic sources [S1, unofficial].
4.  **Initial Classification:** Samples within a predefined confidence interval of the extracted normal distributions are automatically classified with their respective probabilities [S1, unofficial].
5.  **Neighborhood Extension:** The classification is extended to neighboring data points by taking image connectivity and histogram continuity into account [S1, unofficial]. A data point $j$ with probability $P_j$ is included if: i) $P_j$ is significantly above zero; ii) it is a direct neighbor (in image space) to a member $i$ of the class; iii) $P_j > \delta P_i$, with $\delta < 1$ [S1, unofficial].
6.  **Verification and Saving:** After user verification, the local data model is saved to a list of valid classifiers [S1, unofficial]. Its members (for a given confidence value) are removed from the volume to prevent re-classification [S1, unofficial].

**Formulas:**
The classification extension condition is defined as [S1, unofficial]:
$$ P_j > \delta P_i $$
Where:
*   $P_j$ is the probability of voxel $j$ belonging to the current class.
*   $P_i$ is the probability of voxel $i$ (a direct neighbor in image space) belonging to the current class.
*   $\delta$ is the threshold parameter for the probability gradient constraint.

**Parameters:**
*   $\delta$: A threshold parameter for the probability gradient constraint, used to ensure neighborhood in the histogram by constraining the maximal probability gradient magnitude. Typical value: 0.5 [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def local_data_model_classification(volume, user_selection_sphere, delta=0.5, confidence_threshold=0.5, min_prob=1e-9):
    # Step 1: Identify voxels within the user's spherical selection
    selected_voxel_ids = []
    for voxel_id in volume.get_all_voxels():
        pos = voxel_id.position
        dist = math.sqrt(sum((p - c)**2 for p, c in zip(pos, user_selection_sphere.center)))
        if dist <= user_selection_sphere.radius:
            selected_voxel_ids.append(voxel_id)
            
    # Step 2: Extract feature values for selected voxels (partial histogram)
    selected_features = []
    for voxel_id in selected_voxel_ids:
        selected_features.append(volume.get_features(voxel_id))
        
    # Step 3: Fit a GMM to the selected features
    # [G] Standard Expectation-Maximization algorithm for GMM parameter estimation.
    gmm_model = fit_gmm_em(selected_features)
    
    # Step 4: Initial classification based on confidence interval
    classification_mask = {}
    for voxel_id in volume.get_all_voxels():
        features = volume.get_features(voxel_id)
        prob = evaluate_gmm_density(gmm_model, features)
        classification_mask[voxel_id] = prob
        
    # Step 5: Neighborhood extension
    # Initialize queue with definite members (high probability)
    queue = [vid for vid, prob in classification_mask.items() if prob >= confidence_threshold]
    visited = set(queue)
    
    while queue:
        current_voxel_id = queue.pop(0)
        current_prob = classification_mask[current_voxel_id]
        
        # Get direct neighbors in image space
        neighbors = volume.get_direct_neighbors(current_voxel_id)
        
        for neighbor_id in neighbors:
            if neighbor_id not in visited:
                neighbor_prob = classification_mask[neighbor_id]
                
                # Condition i: Probability significantly above zero
                if neighbor_prob < min_prob:
                    continue
                    
                # Condition iii: Pj > delta * Pi
                if neighbor_prob > delta * current_prob:
                    classification_mask[neighbor_id] = neighbor_prob
                    visited.add(neighbor_id)
                    queue.append(neighbor_id)
                    
    # Step 6: Remove classified members from volume to prevent re-classification
    for vid in visited:
        volume.mark_classified(vid)
        
    return classification_mask, gmm_model

def fit_gmm_em(features):
    # [G] Standard EM algorithm implementation for Gaussian Mixture Models.
    pass

def evaluate_gmm_density(model, features):
    # [G] Standard multivariate Gaussian density evaluation for mixture components.
    pass
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Large numbers of Gaussians evaluated per sample point on rays slow down volume rendering significantly [S1, unofficial]. This is alleviated by using pre-classified volume ray-casting, where each voxel is assigned class memberships during class construction [S1, unofficial].
*   **Strengths:** Interactive, intuitive 3D selection; avoids overgeneralization of global GMMs; handles multi-dimensional data effectively [S1, unofficial].
*   **Limitations:** Performance degrades with many Gaussians; requires user interaction for each class [S1, unofficial].

## Background
This method was presented by H. Obermaier and K. I. Joy in 2013 [S1, unofficial]. It addresses the limitations of histogram-based transfer function design, which can be unintuitive in high-dimensional spaces, and the overgeneralization issues of global GMM fitting [S1, unofficial]. It builds on the principles of Gaussian Mixture Models [G] and integrates them with direct volume interaction.

## Sources
[S1] Local Data Models for Probabilistic Transfer Function Design, https://doi.org/10.2312/pe.eurovisshort.eurovisshort2013.043-047, fetched 2026-10-26 (unofficial)
