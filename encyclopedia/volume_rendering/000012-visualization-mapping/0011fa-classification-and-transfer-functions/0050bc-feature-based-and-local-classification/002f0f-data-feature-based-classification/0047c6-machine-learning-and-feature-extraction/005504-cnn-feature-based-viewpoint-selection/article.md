# CNN-feature based viewpoint selection
Also called: weighted probability voting for viewpoint selection

## Overview
This method suggests the optimal viewpoint for features of interest in a given input volume and transfer function by considering the similarity between input features and features in a collected image set [S1]. It sets itself apart from image-based viewpoint selection models by separating viewpoint estimation and similarity calculation into distinct stages solved by Convolutional Neural Networks (CNNs), rather than applying a single similarity measure to mix these stages [S1].

## How it works
**Inputs:**
*   Input volume $V$ [S1].
*   Transfer function $T$ defining optical properties for volume rendering [S1].
*   Pre-trained category classification network (AlexNet-based) capable of extracting feature vectors $f(\cdot) \in \mathbb{R}^{4096}$ from the last hidden layer [S1].
*   Pre-trained viewpoint estimation network capable of estimating camera parameters from an image [S1].
*   Collected image set $C = \{I_1, I_2, \dots, I_n\}$ for a specific volume category, where $n = |C|$ is the number of images [S1].

**Outputs:**
*   Optimal viewpoint parameters (camera position, orientation, tilt, etc.) [S1].

**Data Structures:**
*   $C$: List of reference images for the determined category [S1].
*   $S$: Rendered image set generated for similarity comparison, size $k=40$ [S1].
*   $f(\cdot)$: Feature extractor returning a 4096-dimensional vector [S1].

**Steps:**

1.  **Category Determination:**
    *   Render several random images from volume $V$ using transfer function $T$ [S1].
    *   Classify each rendered image using the category classification network [S1].
    *   Determine the category of $V$ as the most voted category among the classifications. The network classifies volumes into seven categories: six specific types and one "others" category [S1].

2.  **Retrieve Reference Set:**
    *   Select the collected image set $C$ corresponding to the determined category [S1].

3.  **Estimate Reference Viewpoints:**
    *   For each image $I_i \in C$, estimate its viewpoint $v_i$ using the viewpoint estimation network [S1].

4.  **Generate Rendered Image Set:**
    *   For each $I_i \in C$ with estimated viewpoint $v_i$, render the input volume $V$ using transfer function $T$ under viewpoint $v_i$ [S1].
    *   Vary camera-tilt angles and background colors during rendering to generate a set $S = \{R_1, R_2, \dots, R_k\}$ of $k=40$ images [S1].

5.  **Compute Similarity Weights:**
    *   For each collected image $I_i \in C$:
        *   Extract feature vectors $f(I_i)$ and $f(R_j)$ for all $R_j \in S$ using the category classification network's last hidden layer [S1].
        *   Calculate the similarity $w_i$ between $I_i$ and the input volume as the maximum cosine similarity between $f(I_i)$ and any feature in $S$:
            $$ w_i = \max_{R_j \in S} \cos(f(R_j), f(I_i)) $$
            where $\cos(a, b) = \frac{a \cdot b}{\|a\| \|b\|}$ [S1].

6.  **Weight Probability Distribution:**
    *   Compute the exponential similarity weight $w_i'$ for each $I_i$:
        $$ w_i' = \exp\left( (w_i - 0.5) \cdot \frac{|C|}{10} \right) $$
        where $|C|$ is the number of images in the collected set [S1].
    *   Retrieve the viewpoint probability distribution $P_i$ associated with $I_i$ [S1].
    *   Weight the viewpoint probability distribution of $I_i$ by the similarity $w_i'$ to generate the voting probability distribution of $I_i$ [S1].

7.  **Select Optimal Viewpoint:**
    *   Sum all weighted voting probability distributions to generate the total voting probability distribution [S1].
    *   Select the viewpoint with the largest probability from the summed distribution as the optimal viewpoint [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two vectors."""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)

def cnn_feature_viewpoint_selection(volume, transfer_function, category_net, viewpoint_net, collected_images_C):
    """
    volume: Input volume data structure
    transfer_function: Function to render volume
    category_net: CNN model returning 4096-dim feature vector from last hidden layer
    viewpoint_net: CNN model estimating viewpoint from image
    collected_images_C: List of reference images {I_1, ..., I_n} for the category
    
    Returns: Optimal viewpoint parameters
    """
    
    # Step 1: Determine Category
    # Render several random images from volume using transfer function (Not given in the sources.)
    # Classify each rendered image using the category classification network [S1]
    # Determine the category of V as the most voted category among the classifications [S1]
    # Note: The exact number of random samples is not given in the sources.
    num_random_samples = 10  # [G] Sufficient number for stable mode estimation
    random_images = [render_volume(volume, transfer_function, random_viewpoint()) for _ in range(num_random_samples)]
    category_votes = [category_net.classify(img) for img in random_images]
    category = max(set(category_votes), key=category_votes.count)
    
    # Step 2: Get Collected Image Set C (already provided as input for this category)
    # C = collected_images_C
    
    # Step 3 & 4: Estimate Viewpoints and Generate Rendered Set S
    rendered_sets = []
    estimated_viewpoints = []
    
    for I_i in collected_images_C:
        # Estimate viewpoint from the collected image [S1]
        v_i = viewpoint_net.estimate_viewpoint(I_i)
        estimated_viewpoints.append(v_i)
        
        # Render volume under v_i with different camera-tilt angles and background colors [S1]
        # Generate k=40 images
        S_i = []
        for j in range(40):
            # Vary tilt and background based on index j or predefined variations
            current_view = apply_tilt_and_background(v_i, tilt_index=j, bg_index=j)
            R_j = render_volume(volume, transfer_function, current_view)
            S_i.append(R_j)
        rendered_sets.append(S_i)
        
    # Step 5: Compute Similarity Weights w_i
    similarities = []
    for idx, I_i in enumerate(collected_images_C):
        S_i = rendered_sets[idx]
        
        # Extract feature for collected image [S1]
        f_Ii = category_net.extract_features(I_i)  # 4096-dim vector
        
        # Find max cosine similarity with any R_j in S_i [S1]
        max_sim = -1.0
        for R_j in S_i:
            f_Rj = category_net.extract_features(R_j)  # 4096-dim vector
            sim = cosine_similarity(f_Rj, f_Ii)
            if sim > max_sim:
                max_sim = sim
        similarities.append(max_sim)
        
    # Step 6: Weight Probability Distribution
    n = len(collected_images_C)
    total_weighted_distribution = None
    
    for idx, I_i in enumerate(collected_images_C):
        w_i = similarities[idx]
        
        # Calculate exponential similarity weight w_i' [S1]
        w_i_prime = math.exp((w_i - 0.5) * (n / 10.0))
        
        # Get viewpoint probability distribution P_i for I_i [S1]
        P_i = viewpoint_net.get_viewpoint_probability_distribution(I_i)
        
        # Weight the distribution by w_i' to generate the voting probability distribution [S1]
        P_i_weighted = P_i * w_i_prime
        
        # Sum up distributions [S1]
        if total_weighted_distribution is None:
            total_weighted_distribution = P_i_weighted
        else:
            total_weighted_distribution = total_weighted_distribution + P_i_weighted
            
    # Step 7: Select Optimal Viewpoint
    # Select viewpoint with largest probability [S1]
    optimal_viewpoint_index = np.argmax(total_weighted_distribution)
    optimal_viewpoint = get_viewpoint_from_index(optimal_viewpoint_index)
    
    return optimal_viewpoint

def render_volume(volume, transfer_function, viewpoint):
    """Standard volume rendering engine call (Not given in the sources.)"""
    pass

def random_viewpoint():
    """Generate a random camera viewpoint [G]."""
    return {"position": np.random.uniform(-1, 1, 3), "target": np.array([0, 0, 0]), "up": np.array([0, 1, 0])}

def apply_tilt_and_background(viewpoint, tilt_index, bg_index):
    """Modify viewpoint with tilt and background variations [S1]."""
    # Standard variation logic based on index or predefined parameter sets
    return viewpoint

def get_viewpoint_from_index(index):
    """Map distribution index to viewpoint parameters [G]."""
    return {"index": index}
```

**Parameters:**
*   $k$: Number of rendered images in set $S$, set to 40 [S1].
*   Feature dimension: 4096 [S1].
*   Category count: 7 (6 specific + "others") [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Cosine similarity calculation must handle vector normalization correctly to avoid division by zero if feature vectors are zero (unlikely in CNN last hidden layers but possible with poor initialization or specific inputs) [G].
*   **Boundary:** The exponential weighting function $w_i'$ can produce very large or small values if $|C|$ is large or $w_i$ deviates significantly from 0.5 [S1].
*   **Degenerate Input:** If the category classification is incorrect, the wrong collected image set $C$ will be used, leading to poor viewpoint suggestions [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by CNN inference for feature extraction and viewpoint estimation [S1]. For each of the $n$ collected images, $k=40$ renderings and feature extractions are performed [S1]. Total CNN calls: $m$ (category voting) + $n$ (viewpoint estimation) + $n \times k$ (feature extraction for similarity) [S1].
*   **Memory Complexity:** Requires storing the collected image set $C$ and the rendered image set $S$ for similarity computation [S1]. Feature vectors are 4096-dimensional [S1].
*   **Measured Performance:** Evaluated on engine, vessel, and bonsai tree volumes [S1]. Results showed optimal viewpoints close to user-preferred views (e.g., three-quarter view for engine, aneurism-focused view for vessel, side view for bonsai tree to avoid clutter) [S1].
*   **Strengths:** Separates viewpoint estimation and similarity calculation, allowing specialized CNNs for each task [S1]. Considers input volume and transfer function via similarity voting, unlike generic viewpoint preference analysis [S1].
*   **Limitations:** Requires pre-trained CNNs and a collected image set $C$ for each category [S1]. Computationally expensive due to multiple renderings and CNN inferences [S1].

## Background
*   **Origin:** Proposed in "CNNs Based Viewpoint Estimation for Volume Visualization" [S1].
*   **History:** Builds upon similarity voting for viewpoint selection and image-based viewpoint selection models [S1]. The method addresses the limitation of previous approaches that either ignored the input volume (viewpoint preference analysis) or mixed estimation and similarity calculation (image-based model) [S1].
*   **Usage:** Used in volume visualization applications to suggest optimal viewpoints for features of interest [S1].

## Sources
[S1] CNNs Based Viewpoint Estimation for Volume Visualization, https://doi.org/10.1145/3309993, fetched 2026-10-29
