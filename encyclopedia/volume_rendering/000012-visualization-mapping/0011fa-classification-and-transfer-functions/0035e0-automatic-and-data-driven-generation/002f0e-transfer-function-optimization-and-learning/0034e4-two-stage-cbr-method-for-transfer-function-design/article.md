# Two-stage CBR Method for Transfer Function Design

Also called: CBR-TF, Case-Based Reasoning Transfer Function, Content-Based Retrieval for Transfer Function Design, Retrieval based Transfer Function Design, Two-stage CBR-TF approach, two-stage CBR method, two-stage method

## Overview
The Two-stage CBR Method for Transfer Function Design (CBR-TF) is an automatic approach for generating and optimizing transfer functions (TFs) for volume rendering by retrieving relevant labeled cases from a knowledge database based on a user-selected ray's image and intensity profile features [S1, unofficial][S2]. It solves the problem of manual TF navigation and fine-tuning by using a "triplet input query" (TIQ) to identify Structures of Interest (SOIs) and generating a component-based 1D TF from the retrieved labels [S2]. It sets itself apart from siblings like [Transfer Function Reconstruction Loss](1199-transfer-function-reconstruction-loss.md) or [Voxel-based Transfer Function Optimization](3259-voxel-based-transfer-function-optimization.md) by relying on case-based reasoning with deep image features and Dynamic Time Warping (DTW) rather than gradient-based optimization or loss minimization on the target volume itself [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume $V$ with voxel intensities; a user-defined ray $q$ (defined by a line drawn on a 2D cross-section or a point on a 3D DVR) [S1, unofficial][S2].
*   **Output:** A 1D intensity-based transfer function $T$ composed of tent-shaped components for identified SOIs, optionally optimized for visibility [S1, unofficial][S2].

**Data Structures:**
*   **Knowledge Database:** A collection of ray elements extracted from labeled volumes [S1, unofficial]. Each element contains:
    *   Two co-planar images $c_i$ aligned with the ray's primary axes [S1, unofficial].
    *   An intensity profile $c_p$ along the ray [S1, unofficial].
    *   SOI labels retrieved from the database, which define intensity ranges (min, max, avg) for TF generation [S1, unofficial].
    *   Entry/exit coordinates [S1, unofficial].
*   **Target Image Query (TIQ):** A triplet $(q_i, q_p, \text{coords})$ derived from the user's ray $q$, where $q_i$ is the pair of co-planar images and $q_p$ is the intensity profile [S1, unofficial][S2].
*   **Transfer Function Structure:** A union of tent-shaped components $T_m$ for each SOI $S_m$ [S1, unofficial]. Each component is defined by three points in intensity-opacity space: $(I_{l,m}, 0)$, $(I_m, \sigma_m)$, $(I_{h,m}, 0)$ [S1, unofficial].

**Steps:**

1.  **Offline Database Construction:**
    *   Extract rays from labeled training volumes. Exclude empty backgrounds [S1, unofficial].
    *   Uniformly extract 192 rays per volume (64 per axis: x, y, z) [S1, unofficial].
    *   Store the image pairs, intensity profiles, and SOI labels in the database [S1, unofficial].

2.  **User Interaction & TIQ Generation:**
    *   The user draws a line (ray) on a 2D cross-sectional view (axial, coronal, sagittal) or selects a point on a 3D DVR visualization [S1, unofficial][S2].
    *   If a point is selected on 3D DVR, construct a viewing ray perpendicular to the camera origin through that point [S2].
    *   Extract the two co-planar images $q_i$ and the intensity profile $q_p$ along the ray to form the TIQ [S1, unofficial][S2].

3.  **Stage 1: Image Matching (CNN-based):**
    *   Process the two images in $q_i$ using a pre-trained Convolutional Neural Network (CNN) to extract high-level spatial semantic features [S2].
    *   Use AlexNet (pre-trained on ImageNet) [S1, unofficial]. The output of the FC7 layer is a 4096-dimensional feature vector [S1, unofficial].
    *   Calculate the Euclidean Distance (ED) between the feature vectors of the query images $q_i$ and database images $c_i$:
        $$ \text{Image Similarity Distance}(q_i, c_i) = \sum_{j=1}^{2} \sum_{b=1}^{4096} (F^b_{qij} - F^b_{cij})^2 $$
        where $F^b$ is the $b$-th CNN feature [S1, unofficial].
    *   Retrieve the top $N$ results (default $N=40$) based on this distance [S2].

4.  **Stage 2: Intensity Profile Matching (DTW-based):**
    *   For the top $N$ results from Stage 1, match the query intensity profile $q_p$ against the database profiles $c_p$ using Dynamic Time Warping (DTW) [S1, unofficial][S2].
    *   Construct a distance matrix of size $L_{q_p} \times L_{c_p}$ with pairwise distances between elements of $q_p$ and $c_p$ [S1, unofficial].
    *   Find the optimal warping path $P^*$ with minimum cost, subject to:
        1.  Boundary condition: Path starts and ends in diagonally opposite corners [S1, unofficial].
        2.  Continuity: Steps move to adjacent cells [S1, unofficial].
        3.  Monotonicity: No backward steps [S1, unofficial].
    *   Calculate the Intensity Profile Similarity Distance:
        $$ \text{Intensity Profile Similarity Distance}(q_p, c_p) = \min \sqrt{\sum_{k=1}^{K} p_k / K} $$
        where $K$ is the length of the warping path sequence $P$ [S1, unofficial].
    *   Re-rank the top $N$ results based on this DTW distance [S1, unofficial][S2].

5.  **Ranking and SOI Identification:**
    *   Combine the image retrieval and intensity profile matching scores using a rank-based sequential combination method to determine the best matching SOI annotations [S2].
    *   The final retrieval result provides the SOI labels for the input volume [S1, unofficial][S2].

6.  **TF Generation:**
    *   Generate a 1D intensity-based TF for each identified SOI $S_m$ ($m=1..M$) [S1, unofficial].
    *   Create a tent-shaped component $T_m$:
        $$ T_m = \{(I_{l,m}, 0), (I_m, \sigma_m), (I_{h,m}, 0)\} $$
        where:
        *   $I_{l,m}$: Lowest intensity in $S_m$.
        *   $I_{h,m}$: Highest intensity in $S_m$.
        *   $I_m$: Average intensity in $S_m$.
        *   $\sigma_m$: Initial opacity of the tent peak, set to 0.3 [S1, unofficial].
    *   The initial TF is the union of all tent components: $T = \bigcup_{m=1}^{M} T_m$ [S1, unofficial].
    *   Assign unique colors to tent apices (e.g., using ColorBrewer) and black to tent endpoints [S1, unofficial][S2].

7.  **TF Optimization (Optional):**
    *   If specific SOIs require emphasis, optimize TF parameters to minimize an energy function based on visibility tolerance [S1, unofficial][S2].
    *   Use the downhill simplex method to minimize:
        $$ \min_\theta E(\theta) = \sum_{m=1}^{M} (V^T_m - V^R_m)^2 $$
        where $\theta$ are the opacity parameters of the tent apices, $V^T_m$ is the target visibility, and $V^R_m$ is the resultant visibility [S1, unofficial].
    *   Visibility $V_{SOI}$ is calculated as:
        $$ V_{SOI} = \sum_{p \in SOI} O(p)F(p) $$
        where $O(p)$ is the opacity defined by the TF, and $F(p)$ is the front-to-back opacity composition [S1, unofficial].
    *   $F(p)$ is computed via:
        $$ F(p) = e^{-\int_h^p A(g)dg} $$
        $$ A(p) = A(p - \Delta p) + (1.0 - A(p - \Delta p))O(p) $$
        where $A(p)$ is the composited opacity at voxel $p$, and $\Delta p$ is the sampling step size [S1, unofficial].
    *   Target visibility $V^T_m$ can be uniformly set or user-defined (e.g., Volume Threshold VT of bones = 0.7, lungs = 0.3) [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def two_stage_cbr_tf(volume, user_ray, knowledge_db, n_top=40):
    """
    Generates a transfer function for a volume based on a user ray.
    
    Args:
        volume: 3D array of voxel intensities.
        user_ray: Object defining the ray (start, end, or 2D line/3D point).
        knowledge_db: List of database entries, each containing:
            - 'images': tuple of two 2D arrays (co-planar images)
            - 'profile': 1D array (intensity profile)
            - 'labels': dict mapping SOI names to intensity ranges (min, max)
        n_top: Number of top results to pass from Stage 1 to Stage 2.
        
    Returns:
        tf: List of tent components, each being a dict with 'soi', 'tent', and 'color'.
    """
    
    # Step 2: TIQ Generation
    q_images, q_profile = extract_ti_q(volume, user_ray)
    
    # Step 3: Stage 1 - Image Matching
    q_features = extract_cnn_features(q_images)
    
    distances = []
    for db_entry in knowledge_db:
        db_features = extract_cnn_features(db_entry['images'])
        dist = euclidean_distance(q_features, db_features)
        distances.append((dist, db_entry))
        
    distances.sort(key=lambda x: x[0])
    top_n_candidates = distances[:n_top]
    
    # Step 4: Stage 2 - Intensity Profile Matching (DTW)
    dtw_results = []
    for dist, db_entry in top_n_candidates:
        db_profile = db_entry['profile']
        dtw_dist = dynamic_time_warping_distance(q_profile, db_profile)
        dtw_results.append((dtw_dist, db_entry))
        
    dtw_results.sort(key=lambda x: x[0])
    best_match_entry = dtw_results[0][1]
    
    # Step 5: SOI Identification
    identified_sois = best_match_entry['labels']
    
    # Step 6: TF Generation
    tf_components = []
    for soi_name, intensity_range in identified_sois.items():
        i_low, i_high = intensity_range
        i_avg = (i_low + i_high) / 2.0
        sigma = 0.3
        
        tent = [
            (i_low, 0.0),
            (i_avg, sigma),
            (i_high, 0.0)
        ]
        tf_components.append({
            'soi': soi_name,
            'tent': tent,
            'color': get_color_for_soi(soi_name)
        })
        
    return tf_components

def extract_ti_q(volume, user_ray):
    """Extracts two co-planar images and an intensity profile along a user-defined ray."""
    # user_ray defines start, end, and axes. 
    # Extract intensity profile along the ray direction.
    profile = np.array([volume[int(x), int(y), int(z)] for x, y, z in user_ray.points])
    
    # Extract two co-planar images perpendicular to the ray's primary axes.
    # Assuming ray is along Z, images are XY planes at entry and exit.
    img1 = volume[:, :, user_ray.entry_z]
    img2 = volume[:, :, user_ray.exit_z]
    return (img1, img2), profile

def extract_cnn_features(images):
    """Extracts 4096-dim feature vector from two co-planar images using pre-trained AlexNet FC7 layer [S1, unofficial]."""
    features = []
    for img in images:
        # Standard CNN forward pass to FC7 layer [G]
        feat = alexnet_fc7(img)
        features.append(feat)
    return features

def alexnet_fc7(image):
    """Simulates forward pass through AlexNet to FC7 layer, returning a 4096-dim vector [S1, unofficial]."""
    # In practice, this involves convolution, pooling, and fully connected layers.
    # Here we return a fixed-size vector representing the extracted features.
    return np.random.randn(4096) # Placeholder for actual CNN inference [G]

def euclidean_distance(vec1, vec2):
    """Calculates Euclidean distance between two feature vectors."""
    return np.sqrt(np.sum((np.array(vec1) - np.array(vec2)) ** 2))

def dynamic_time_warping_distance(profile_q, profile_c):
    """Computes DTW distance metric: min sqrt(sum(p_k)/K) [S1, unofficial]."""
    len_q = len(profile_q)
    len_c = len(profile_c)
    
    dtw_matrix = np.zeros((len_q, len_c))
    dtw_matrix[0, 0] = abs(profile_q[0] - profile_c[0])
    
    for i in range(1, len_q):
        dtw_matrix[i, 0] = dtw_matrix[i-1, 0] + abs(profile_q[i] - profile_c[0])
    for j in range(1, len_c):
        dtw_matrix[0, j] = dtw_matrix[0, j-1] + abs(profile_q[0] - profile_c[j])
        
    for i in range(1, len_q):
        for j in range(1, len_c):
            cost = abs(profile_q[i] - profile_c[j])
            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i-1, j],
                dtw_matrix[i, j-1],
                dtw_matrix[i-1, j-1]
            )
            
    # Backtrack to find optimal path P*
    path = []
    i, j = len_q - 1, len_c - 1
    path.append((i, j))
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            prev = min(dtw_matrix[i-1, j], dtw_matrix[i, j-1], dtw_matrix[i-1, j-1])
            if dtw_matrix[i-1, j-1] == prev:
                i -= 1; j -= 1
            elif dtw_matrix[i-1, j] == prev:
                i -= 1
            else:
                j -= 1
        path.append((i, j))
    path.reverse()
    
    # Calculate metric: sqrt(sum(p_k)/K) where p_k are path costs
    path_costs = [dtw_matrix[i, j] for i, j in path]
    k = len(path_costs)
    return np.sqrt(np.sum(path_costs) / k)

def get_color_for_soi(soi_name):
    """Returns a color for the SOI using ColorBrewer scheme [S2]."""
    colors = {
        'artery': (1.0, 0.0, 0.0),
        'bone': (0.5, 0.3, 0.1),
        'kidney': (0.0, 0.5, 0.0),
        'liver': (0.8, 0.4, 0.0),
        'lung': (0.0, 0.0, 0.8),
        'spleen': (0.5, 0.0, 0.5)
    }
    return colors.get(soi_name, (0.0, 0.0, 0.0))
```

**Parameters:**
*   **CNN Architecture:** AlexNet, pre-trained on ImageNet (1.2 million images). FC7 output is 4096 dimensions [S1, unofficial].
*   **N (Top Results):** Number of top retrieval results from Stage 1 passed to Stage 2. Default: 40 [S2].
*   **Initial Opacity ($\sigma_m$):** Set to 0.3 [S1, unofficial].
*   **Visibility Tolerance ($V^T_m$):** Target visibility for SOIs. Can be uniform or user-defined (e.g., bones=0.7, lungs=0.3) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **False Positives:** If an incorrect SOI is retrieved, the user must manually remove the corresponding tent component [S2].
*   **False Negatives:** Missing structures are harder to correct manually, but the system avoids starting from scratch [S2].
*   **Euclidean Distance Baseline Failure:** ED baseline incorrectly labels arteries and kidneys; the two-stage method corrects this by combining CNN and DTW [S1, unofficial].
*   **Alignment Differences:** DTW is necessary to handle subtle alignment differences (e.g., varying lengths of SOIs) that ED cannot handle [S2].

## Operating characteristics
*   **Time Complexity:** The dominant cost is the CNN feature extraction in Stage 1 [S1, unofficial]. Retrieval times for the two-stage method are approximately 15.93 seconds on the tested hardware, compared to 0.84 seconds for the ED baseline and 1.14 seconds for DTW alone [S1, unofficial].
*   **Memory Complexity:** Requires storing the knowledge database of ray elements [S1, unofficial]. The database used 3840 ray elements from 20 CT volumes [S1, unofficial].
*   **Measured Performance:** Evaluated on 20 CT volumes (3D-IRCADb-01) using 10-fold cross-validation [S1, unofficial]. The two-stage method achieved an average recall of 0.719 for all SOIs, compared to 0.518 for the ED baseline [S1, unofficial].
*   **Strengths:** Automatically identifies multiple SOIs; reduces manual navigation; handles intensity profile misalignments via DTW; leverages spatial semantics via CNN [S2].
*   **Limitations:** Requires a labeled knowledge database; CNN inference is computationally expensive; false positives require manual correction; fine-tuning CNNs did not consistently improve recall [S1, unofficial][S2].
*   **When to Use:** Medical image visualization where clinicians need to quickly identify and visualize specific SOIs (liver, kidney, bone, etc.) without manual TF tuning [S2].

## Background
The Two-stage CBR Method for Transfer Function Design was proposed by Jung, Kong, and Kim [S1, unofficial][S2]. It builds on Case-Based Reasoning (CBR) principles applied to volume rendering, addressing the limitations of previous CBR approaches that relied solely on intensity profile matching or Euclidean Distance [S1, unofficial][S2]. The method was demonstrated using the 3D Image Reconstruction for Comparison of Algorithm Database (3D-IRCADb-01) [S2]. It was implemented in the Voreen volume rendering engine [S1, unofficial]. The approach was published in *Computer Graphics Forum* (2022) and *Journal of Computer Science and Technology* (2024) [S1, unofficial][S2].

## Sources
[S1] A Transfer Function Design Using A Knowledge Database based on Deep Image and Primitive Intensity Profile Features Retrieval, https://arxiv.org/abs/2209.06421v1, fetched 2026-10-26 (unofficial)
[S2] A Transfer Function Design for Medical Volume Data Using a Knowledge Database Based on Deep Image and Primitive Intensity Profile Features Retrieval, https://doi.org/10.1007/s11390-024-3419-7, fetched 2026-10-27
