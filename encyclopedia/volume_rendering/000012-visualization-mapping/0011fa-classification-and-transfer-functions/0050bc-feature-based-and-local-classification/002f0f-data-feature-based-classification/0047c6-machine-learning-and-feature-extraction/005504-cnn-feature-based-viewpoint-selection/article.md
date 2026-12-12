# CNN-feature based viewpoint selection

Also called: weighted probability voting for viewpoint selection

## Overview
This method suggests the optimal viewpoint for features of interest in a given input volume and transfer function by considering the similarity between input features and features in a collected image set [S1]. It improves upon basic viewpoint preference analysis, which suggests the same representative viewpoint for different features of the same volume, by adapting the suggestion to the specific input data [S1]. Unlike image-based viewpoint selection models that apply a single similarity measure and mix viewpoint estimation with similarity calculation, this method separates these two stages and solves them using Convolutional Neural Networks (CNNs) [S1].

## How it works
**Inputs:**
1.  Input volume $V$ [S1].
2.  Transfer function $T$ defining optical properties for rendering [S1].
3.  Pre-trained Category Classification Network (AlexNet-based) capable of classifying rendered images into 7 categories (6 specific classes + "others") and extracting feature vectors from its last hidden layer [S1].
4.  Pre-trained Viewpoint Estimation Network capable of estimating camera parameters from a single image [S1].
5.  Collected Image Set $C = \{I_1, I_2, \dots, I_n\}$ for the determined category, where $n = |C|$ is the number of collected images [S1].

**Outputs:**
*   Optimal viewpoint parameters (camera position, orientation, tilt, background) [S1].

**Data Structures:**
*   **Feature Vector:** A vector $\mathbf{f} \in \mathbb{R}^{4096}$ extracted from the last hidden layer of the Category Classification Network [S1].
*   **Rendered Image Set $S$:** A set of $k=40$ rendered images $\{R_1, R_2, \dots, R_k\}$ generated for each collected image $I_i$ [S1].

**Algorithm Steps:**

1.  **Category Determination:**
    *   Render $m$ random images from volume $V$ using transfer function $T$ [S1].
    *   Classify each random image using the Category Classification Network [S1].
    *   Determine the category of $V$ as the most voted category among the $m$ classifications [S1].

2.  **Retrieve Collected Images:**
    *   Select the subset of the collected image set $C$ corresponding to the determined category [S1].

3.  **Iterate over Collected Images ($I_i \in C$):**
    *   **Estimate Viewpoint:** Use the Viewpoint Estimation Network to estimate the viewpoint $v_i$ of the collected image $I_i$ [S1].
    *   **Generate Rendered Set $S_i$:** Render the input volume $V$ using transfer function $T$ under viewpoint $v_i$. To account for variations, render with different camera-tilt angles and background colors to generate a set $S_i = \{R_1, R_2, \dots, R_k\}$ with $k=40$ images [S1].
    *   **Compute Similarity Weight ($w_i$):**
        *   Extract feature vectors $\mathbf{f}(R_j)$ for each $R_j \in S_i$ and $\mathbf{f}(I_i)$ for the collected image $I_i$ using the Category Classification Network [S1].
        *   Calculate the similarity $w_i$ as the maximum cosine similarity between $\mathbf{f}(I_i)$ and any rendered image in $S_i$:
            $$ w_i = \max_{R_j \in S_i} \cos(\mathbf{f}(R_j), \mathbf{f}(I_i)) $$
            where $\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \|\mathbf{b}\|}$ [S1].
    *   **Compute Exponential Weight ($w'_i$):**
        *   Apply an exponential weighting function to scale the probability distribution:
            $$ w'_i = \exp\left( (w_i - 0.5) \cdot \frac{|C|}{10} \right) $$
            where $|C|$ is the number of images in the collected image set for the determined category [S1].
    *   **Weighted Probability Distribution:**
        *   Let $P_i(v)$ be the viewpoint probability distribution associated with collected image $I_i$ (derived from the estimated viewpoint $v_i$ and potentially its neighborhood or voting plane as implied by the voting mechanism [S1]).
        *   Compute the weighted distribution $D_i(v) = w'_i \cdot P_i(v)$ [S1].

4.  **Aggregate and Select:**
    *   Sum the weighted probability distributions from all collected images in $C$:
        $$ D_{total}(v) = \sum_{I_i \in C} D_i(v) $$
    *   Select the viewpoint $v^*$ with the largest probability from $D_{total}(v)$ as the optimal viewpoint [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def cosine_similarity(vec_a, vec_b):
    """Compute cosine similarity between two vectors."""
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

def render_volume(volume, transfer_function, viewpoint, tilt_angle, background_color):
    """Render a 2D image from a 3D volume given camera parameters."""
    # Standard volume rendering step: project volume along viewpoint rays
    # using transfer_function for opacity/color mapping.
    # tilt_angle and background_color modify the camera projection.
    # Returns a 2D image array.
    pass # Implementation depends on specific renderer; standard rasterization or ray-marching.

def get_tilt_angles(count):
    """Generate a deterministic set of tilt angles."""
    # Not explicitly defined in the source.
    # Implementers must define a deterministic set of variations to ensure reproducibility.
    return np.linspace(-15, 15, count) # Example: 40 angles from -15 to 15 degrees.

def get_background_colors(count):
    """Generate a deterministic set of background colors."""
    # Not explicitly defined in the source.
    # Implementers must define a deterministic set of variations to ensure reproducibility.
    return np.random.rand(count, 3) # Example: 40 random RGB colors.

def random_viewpoint():
    """Generate a random camera viewpoint."""
    # Not explicitly defined in the source.
    # Implementers must define a deterministic set of variations to ensure reproducibility.
    return {"position": np.random.rand(3), "target": np.array([0, 0, 0]), "up": np.array([0, 1, 0])}

def cnn_feature_viewpoint_selection(volume, transfer_function, 
                                    category_net, viewpoint_net, 
                                    collected_images_by_category):
    """
    volume: Input 3D volume data
    transfer_function: Function to render volume
    category_net: CNN model for classification and feature extraction (AlexNet-based)
    viewpoint_net: CNN model for viewpoint estimation
    collected_images_by_category: Dict mapping category_id -> list of (image_data, viewpoint_params)
    
    Returns: Optimal viewpoint parameters
    """
    
    # Step 1: Determine Category
    # Render several random images from the volume
    num_random_samples = 10 # Not specified, assume sufficient number for voting
    random_images = [render_volume(volume, transfer_function, random_viewpoint()) 
                     for _ in range(num_random_samples)]
    
    # Classify random images
    category_votes = [category_net.classify(img) for img in random_images]
    
    # Most voted category
    category = max(set(category_votes), key=category_votes.count)
    
    # Step 2: Get Collected Images for Category
    if category not in collected_images_by_category:
        raise ValueError(f"No collected images for category {category}")
        
    collected_set = collected_images_by_category[category]
    n = len(collected_set)
    
    # Step 3: Aggregate Weighted Probabilities
    # Initialize total probability distribution (e.g., over a discretized viewpoint space or continuous)
    # For implementation, we assume a voting plane or discrete set of candidate viewpoints
    # Here we aggregate weights to select the best viewpoint directly from the collected set's estimated viewpoints
    # or a refined search around them. The source sums "viewpoint probability distributions".
    
    total_votes = {} # Map viewpoint_id -> accumulated weight
    
    for I_i, v_i in collected_set:
        # Estimate viewpoint of collected image
        # Note: The source says "estimate its viewpoint vi using the viewpoint estimation network"
        # We assume the network outputs a viewpoint parameter set
        estimated_v_i = viewpoint_net.estimate(I_i)
        
        # Render volume under estimated viewpoint with variations
        # k=40 images with different camera-tilt angles and background colors
        rendered_set_S = []
        for tilt_angle in get_tilt_angles(40):
            for bg_color in get_background_colors(40):
                # Render volume with transfer_function, viewpoint=estimated_v_i, tilt=tilt_angle, bg=bg_color
                R_j = render_volume(volume, transfer_function, estimated_v_i, tilt_angle, bg_color)
                rendered_set_S.append(R_j)
        
        # Calculate similarity w_i
        # Extract features from last hidden layer of category_net
        f_Ii = category_net.extract_features(I_i) # R^4096
        
        max_cos_sim = -1.0
        for R_j in rendered_set_S:
            f_Rj = category_net.extract_features(R_j) # R^4096
            cos_sim = cosine_similarity(f_Rj, f_Ii)
            if cos_sim > max_cos_sim:
                max_cos_sim = cos_sim
        
        w_i = max_cos_sim
        
        # Calculate exponential weight w'_i
        # w'_i = exp((w_i - 0.5) * |C| / 10)
        w_prime_i = math.exp((w_i - 0.5) * (n / 10.0))
        
        # Add weighted vote for the estimated viewpoint
        # The source mentions "viewpoint probability distribution of Ii". 
        # In practice, this often means voting for the estimated viewpoint and its neighbors.
        # For simplicity, we vote for the estimated viewpoint itself, weighted by w'_i.
        # A more robust implementation would spread this weight over a neighborhood.
        viewpoint_key = str(estimated_v_i)
        if viewpoint_key not in total_votes:
            total_votes[viewpoint_key] = 0.0
        total_votes[viewpoint_key] += w_prime_i
        
    # Step 4: Select Optimal Viewpoint
    if not total_votes:
        return None
        
    optimal_viewpoint_key = max(total_votes, key=total_votes.get)
    return optimal_viewpoint_key # Return the viewpoint parameters directly.

```

**Parameters:**
*   $k$: Number of rendered images in set $S$, set to 40 [S1].
*   Feature dimension: 4096 [S1].
*   Categories: 7 (6 specific + "others") [S1].

**Edge Cases and Pitfalls:**
*   **Category Mismatch:** If the input volume does not fit well into any of the 6 specific categories, it falls into "others" [S1]. The method relies on having a collected image set $C$ for this category [S1].
*   **Precision:** The similarity calculation uses cosine distance on 4096-dimensional vectors. Floating-point precision in the dot product and normalization should be maintained [S1].
*   **Rendering Variations:** The choice of "different camera-tilt angles and background colors" for the $k=40$ renders is not explicitly defined in the source [S1].

## Operating characteristics
*   **Time Complexity:** High. Requires multiple forward passes through two CNNs (Category and Viewpoint Estimation) for each collected image [S1]. For each collected image, $k=40$ renders are generated, and features are extracted for each [S1]. If $|C|$ is large, this is computationally expensive [G].
*   **Memory Complexity:** Requires storing the collected image sets $C$ for all categories and the pre-trained CNN models [G]. The feature vectors are $\mathbb{R}^{4096}$ [S1].
*   **Strengths:** Adapts viewpoint selection to the specific input volume and transfer function, unlike static preference methods [S1]. Separates viewpoint estimation and similarity calculation, allowing for specialized CNNs for each task [S1].
*   **Limitations:** Requires a pre-collected dataset of images with known viewpoints for each category [G]. Performance depends on the quality and coverage of the collected image set [G]. The method assumes the input volume belongs to one of the predefined categories [S1].
*   **When to Use:** When a user wants a viewpoint suggestion that is tailored to the specific content and transfer function of a volume, and a dataset of reference images is available [S1].
*   **When Not to Use:** When real-time performance is critical and the overhead of CNN inference and rendering is prohibitive [G]. When no collected image dataset is available [G].

## Background
This method was proposed by the authors of [S1] as an improvement over the image-based viewpoint selection model [38] (referenced in [S1]). The image-based model [38] applies a single similarity measure and mixes viewpoint estimation and similarity calculation [S1]. The CNN-feature based method separates these stages [S1]. It was evaluated on volumes such as an engine, a vessel, and a bonsai tree, showing that it can select viewpoints that avoid occlusion and highlight semantically important features (e.g., aneurysm in the vessel, side view for bone/skin clarity) [S1]. The category classification network is based on AlexNet [S1].

## Sources
[S1] CNNs Based Viewpoint Estimation for Volume Visualization, https://doi.org/10.1145/3309993, fetched 2026-10-29
