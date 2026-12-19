# Semantic Voxel Labelling

Also called: Categorical Bayesian Fusion, Closed-Set Semantic Fusion via Dirichlet-Categorical Conjugacy, Component labelling, Dirichlet Update, ROI distinction, Voxel semantic labeling

## Overview
Semantic Voxel Labelling assigns discrete integer identifiers to 3D volume elements to represent semantic categories, solving the problem of mapping continuous or sparse sensor data into structured, class-aware volumetric representations [S1, S2, S3]. Unlike [Semantic Label Colormap Generation](4667-semantic-label-colormap-generation.md) which focuses on visual mapping, or [Semantic Transfer Function Design](9493-semantic-transfer-function-design.md) which defines opacity/color functions, this method establishes the foundational discrete label field $S$ itself [G]. It differs from [Semantic Rendering](14232-semantic-rendering.md) by focusing on the construction and fusion of the label volume rather than the final image synthesis [G].

## How it works
The method operates on two primary paradigms found in the literature: a probabilistic Bayesian fusion for closed-set labels and a deterministic grid-based prediction for neural radiance field (NeRF) contexts [S1, S2].

### Inputs and Outputs
*   **Inputs:** Sensor measurements (e.g., depth, signed distance) or feature grids [S1, S2]. A set of $n$ semantic categories (classes) [S2]. Optional user annotations (clicks, scribbles) or text prompts for open-vocabulary variants [S4, S5].
*   **Outputs:** A 3D grid $S$ where each voxel $(i, j, k)$ holds an integer label $S_{i,j,k} \in \{1, 2, \dots, n\}$ [S2]. Alternatively, a probability distribution over classes for each voxel if using Bayesian fusion [S1].

### Data Structures
1.  **Voxel Grid:** A 3D array of dimensions $W \times H \times D$ [S2].
2.  **Bayesian Storage:** Each voxel stores a Dirichlet parameter vector $\boldsymbol{\alpha} \in \mathbb{R}^n$ [S1].
3.  **Grid Storage:** Each voxel stores an integer class ID [S2].

### Algorithm: Bayesian Closed-Set Fusion
This approach maintains a Dirichlet distribution over class probabilities, leveraging conjugacy to update beliefs with new measurements [S1].

**Parameters:**
*   $n$: Number of semantic categories [S2].
*   $\boldsymbol{\alpha}_0$: Initial Dirichlet prior parameters (hyperparameters), typically uniform [S1].

**Steps:**
1.  **Initialization:** For each voxel $\mathbf{x}_*$, initialize the Dirichlet parameters $\boldsymbol{\alpha}^{(0)} = \boldsymbol{\alpha}_0$ [S1].
2.  **Measurement Update:** Upon receiving a new measurement indicating class $c_t$, update the Dirichlet hyperparameters by incrementing the count for class $c_t$ [S1].
3.  **Label Assignment:** The semantic label for the voxel is the class with the highest expected probability or mode:
    $$ S_{\mathbf{x}_*} = \arg \max_{k \in \{1, \dots, n\}} \alpha_k $$
    [S1, S2].

**Formula Details:**
The Dirichlet probability density function is defined as:
$$ p(\boldsymbol{\theta} | \boldsymbol{\alpha}) = \frac{\Gamma(\sum_{j=1}^n \alpha_j)}{\prod_{j=1}^n \Gamma(\alpha_j)} \prod_{j=1}^n \theta_j^{\alpha_j - 1} $$
where $\boldsymbol{\theta}$ is the probability vector for the classes [S1]. Note: Source [S1] contains a typo in the exponent ($\alpha_{j-1}$), but the standard definition uses $\alpha_j$ [S1].

### Algorithm: Deterministic Grid Prediction (NeRF/Grid)
This approach predicts labels directly from a feature grid using an encoder-decoder network to accelerate upsampling compared to implicit MLP queries [S2].

**Steps:**
1.  **Feature Extraction:** Extract features from an input grid $G$ of dimensions $W \times H \times D \times 4$ using an encoder-decoder network (e.g., U-Net style) [S2].
2.  **Classification Head:** Pass features through a classification head to predict logits for $n$ classes [G].
3.  **Label Assignment:** Assign the integer label corresponding to the maximum logit:
    $$ S_{i,j,k} = \arg \max_{c \in \{1, \dots, n\}} \text{Logit}_{c}(i,j,k) $$
    [S2].

### Algorithm: Open-Vocabulary Label Generation (Variant)
For scenarios without ground truth, open-vocabulary models generate labels from text prompts [S4].

**Steps:**
1.  **Prompt Engineering:** Determine prompts for a grounding model (e.g., Grounding DINO) using synonymous substitution (e.g., 'car' $\to$ 'sedan'), splitting single words into multiple entities (e.g., 'manmade' $\to$ 'building', 'billboard', 'bridge'), and incorporating additional information (e.g., 'bicyclist' for person on bike) [S4].
2.  **Detection:** Obtain detection bounding boxes and corresponding logits/phrases from the grounding model [S4].
3.  **Segmentation:** Feed bounding boxes and phrases to a segmentation model (e.g., SAM) to generate $M$ precise binary masks [S4].
4.  **Logit Multiplication:** Multiply Grounding DINO logits with binary masks so every pixel has $M$ logits $\{l_i\}_{i=1}^M$ [S4].
5.  **Label Mapping:** Compute the per-pixel label:
    $$ S_{\text{pix}} = \psi(\arg \max_i l_i) $$
    where $\psi(\cdot)$ maps the index of $l_i$ to the category label according to the phrases [S4]. If a pixel gets $M$ zero logits, it is assigned an 'uncertain' label [S4].

**Parameters:**
*   Text and box thresholds for Grounding DINO: 0.2 [S4].

### Edge Cases and Pitfalls
*   **Interpolation:** Interpolation must be avoided during classification to prevent "color bleeding" between distinct semantic regions [G]. Nearest-neighbor interpolation is required during ray casting to maintain label integrity [G].
*   **Unseen Labels:** Deterministic algorithms require a fallback for unseen labels, often using NaN colors or a dedicated 'unknown' class [G].
*   **Precision:** In Bayesian fusion, small updates to $\boldsymbol{\alpha}$ may lead to numerical instability if not handled; however, the conjugate update is generally stable [S1].
*   **Degenerate Input:** In open-vocabulary methods, if no prompts match the scene, all logits may be zero, resulting in 'uncertain' labels [S4].

## Subtopics

### [Semantic Loss](15403-semantic-loss.md)
Semantic Loss is a regularization term used in semantic voxel labeling and neural radiance field (NeRF) reconstruction to enforce consistency between rendered semantic labels and provided labels. It solves the problem of aligning 3D semantic predictions with image-space annotations. It differs from standard geometric losses by operating on the discrete class probability distribution rather than continuous RGB or depth values.

### Open-Vocabulary Semantic Label Generation
A method to generate 2D semantic segmentation labels without ground truth data using a pretrained open-vocabulary model (Grounded-SAM) based on category names. It differs from closed-set methods by not requiring predefined class lists, relying instead on text prompts and large vision-language models. It is chosen when ground truth annotations are unavailable or when the scene contains arbitrary, unseen categories. See Open-Vocabulary Semantic Label Generation for details.

### iLabel
Integrates semantic label-propagation into an online, interactive 3D scene-capturing system. It enables segmentation of coherent 3D entities using minimal user click annotations. It differs from batch processing methods by supporting interactive, real-time refinement. It is chosen for interactive 3D editing and annotation tasks. See iLabel for details.

### [Semantic Loss](15403-semantic-loss.md)
Trains a 3D segmentation network to classify each voxel as foreground or background using partial user scribbles as supervision. It refines segmentation with a 3D graph-cut leveraging the 3D distance field of the scribble. It differs from full-supervision methods by requiring only sparse user input. It is chosen for efficient 3D object extraction with minimal annotation effort. See [NVOS](15403-semantic-loss.md) for details.

## Operating characteristics
*   **Time Complexity:** Bayesian fusion updates Dirichlet hyperparameters per measurement [S1]. Grid prediction requires a forward pass through a neural network [S2]. Open-vocabulary methods are dominated by the grounding and segmentation models (e.g., Grounding DINO + SAM), which are computationally expensive [S4].
*   **Memory Complexity:** Bayesian methods require $O(V \cdot n)$ to store $\boldsymbol{\alpha}$ vectors [S1]. Grid methods require $O(V)$ to store integer labels [S2]. Open-vocabulary methods require additional memory for bounding boxes, masks, and logits [S4].
*   **Performance:** Bayesian methods maintain probabilistic confidence over class distributions through conjugate updates [S1]. Grid-based methods consistently outperform baselines in downstream 3D object detection tasks on datasets like Front3D and ScanNet [S2]. Open-vocabulary methods achieve precision comparable to LiDAR point projection labels but depend on the quality of the pretrained models [S4].
*   **Strengths:** Grid-based methods consistently outperform baselines in downstream 3D object detection tasks [S2]. Bayesian approach handles uncertainty naturally [S1]. Open-vocabulary methods generalize to unseen categories [S4].
*   **Limitations:** Bayesian methods require defining a closed set of classes [S1]. Grid-based methods may struggle with generalization if priors are weak [S2]. Open-vocabulary methods are slow and require significant computational resources [S4].
*   **When to Use:** Use Bayesian fusion for real-time probabilistic mapping with known classes [S1]. Use Grid prediction for self-supervised NeRF training [S2]. Use Open-vocabulary methods when ground truth is unavailable or classes are arbitrary [S4].

## Background
*   **Origin:** The Bayesian approach was introduced in SLIM-VDB (2026) as a real-time 3D probabilistic semantic mapping framework [S1]. The grid-based approach was proposed in NeRF-MAE (2024) for self-supervised 3D representation learning [S2]. The open-vocabulary method was introduced in OccNeRF (2025) for LiDAR-free occupancy prediction [S4].
*   **History:** The concept of labeling components and distinguishing Regions of Interest (ROIs) has been used in tomographic inspection for THz wave analysis (2024) [S3]. Interactive labeling methods like iLabel and NVOS have been developed to reduce annotation effort in 3D scenes [S5].
*   **Usage:** Used in 3D object detection, semantic mapping, occupancy prediction, and interactive 3D editing [S1, S2, S4, S5].

## Sources
[S1] SLIM-VDB: A Real-Time 3D Probabilistic Semantic Mapping Framework, https://doi.org/10.1109/lra.2026.3652875, fetched 2026-10-26
[S2] NeRF-MAE: Masked AutoEncoders for Self-Supervised 3D Representation Learning for Neural Radiance Fields, https://arxiv.org/abs/2404.01300v3, fetched 2026-10-26
[S3] Skeletonization and 3D rendering with real time terahertz tomography, https://doi.org/10.1364/OPTCON.486227, fetched 2026-10-26
[S4] OccNeRF: Advancing 3D Occupancy Prediction in LiDAR-Free Environments, https://doi.org/10.1109/tip.2025.3567828, fetched 2026-10-29
[S5] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
