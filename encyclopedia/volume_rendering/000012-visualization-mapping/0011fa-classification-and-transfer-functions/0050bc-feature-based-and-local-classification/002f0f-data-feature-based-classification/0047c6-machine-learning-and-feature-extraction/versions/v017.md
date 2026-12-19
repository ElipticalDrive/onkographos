# Machine Learning and Feature Extraction


## Overview
Machine Learning and Feature Extraction methods automate the construction of transfer functions by mapping multi-dimensional voxel features to class labels using learned models, such as Support Vector Machines (SVMs) or neural networks [S1]. This family sets itself apart from sibling methods like [Curvature-based Transfer Function](5452-curvature-based-transfer-function.md) or [Local Histogram-based Classification Probability](14137-local-histogram-based-classification-probability.md) by explicitly employing supervised or unsupervised learning algorithms (e.g., AdaBoost, K-means, CNNs) to discover decision boundaries in high-dimensional feature spaces, often enabling real-time performance through Look-Up Table (LUT) optimization [G].

## Shared principles
All methods in this family share the following mechanism:
1. **Feature Vector Construction:** Each voxel (or streamline/region) is represented by a feature vector $\boldsymbol{\rho}$ that extends beyond scalar intensity [G]. Common features include spatial coordinates, gradient components, gradient magnitude, and texture or shape metrics, as detailed in [K-means-based hybrid segmentation](7597-k-means-based-hybrid-segmentation.md) and [Two-stage k-means Streamline Clustering](14478-two-stage-k-means-streamline-clustering.md).
2. **Model Training/Inference:** A learning algorithm processes a dataset of labeled examples (supervised) or unlabeled data (unsupervised) to define a classification rule [G].
3. **Application:** The trained model is applied to the entire volume to generate a classification map, which drives the transfer function for rendering [G].

## Subtopics

### [K-means-based hybrid segmentation](7597-k-means-based-hybrid-segmentation.md)
Enhances ray casting object distinction by assigning ID tags to cubical vertices via a hybrid algorithm combining Self-Organizing Maps (SOM) and K-means clustering with statistical optimization. It sets itself apart by using SOM to initialize cluster centers to avoid local optima and employing Fisher discriminant ratio for segment optimization. Choose when unsupervised segmentation of color/texture data is required without manual labeling.

### [AdaBoost Look Up Table (LUT) Classification](12547-adaboost-look-up-table-lut-classification.md)
Maps voxel attributes to class labels using a pre-trained ensemble of weak classifiers stored in a compact lookup structure. It solves the problem of interactive, multi-class segmentation by replacing iterative model evaluation with direct table access. Choose when real-time testing is critical and training complexity must be decoupled from rendering latency.

### [AdaBoost Volume Classification](12549-adaboost-volume-classification.md)
An interactive, supervised method for segmenting multiple regions of interest using Error-Correcting Output Codes (ECOC) with Discrete AdaBoost classifiers. It differs from graph-based methods by avoiding complex optimization, making it suitable for real-time applications. Choose when user-provided sample labels on 2D slices are available for immediate volume classification.

### [Two-stage k-means Streamline Clustering](14478-two-stage-k-means-streamline-clustering.md)
Abstracts 3D vector fields by decomposing streamlines into coherent bundles using spatial and entropy-based feature vectors. It sets itself apart by using a hierarchical two-stage partitioning (spatial then shape) to avoid the complexity of clustering raw point-based line data. Choose for efficient visualization of complex flow structures.

### [CNN-feature based viewpoint selection](15365-cnn-feature-based-viewpoint-selection.md)
Selects optimal viewpoints for features of interest by comparing input volume features against a collected image set using Convolutional Neural Networks. It sets itself apart by separating viewpoint estimation and similarity calculation into distinct CNN stages. Choose when automatic camera positioning is needed for specific volume categories.

### [Hybrid Approaches (3D)](24458-hybrid-approaches-3d.md)
Combines two or more distinct classification techniques (e.g., global statistical models with local geometric refinements) to improve accuracy. It sets itself apart by integrating disparate mechanisms, though it is rare in 3D due to computational overhead. Choose when single-method accuracy is insufficient.
*   #### Classifier Reuse
    *   **Definition**: Saving a trained neural network or SVM configuration to apply it to new datasets with similar characteristics, reducing classification time.
    *   **Step**: Apply the saved classifier to the new dataset. If misclassification occurs, the user can refine it by supplying additional training data.
    *   **Parameter**: Saved classifier size is under 30 kilobytes.
    *   **Pitfall**: Position information is specific to a given dataset; using it reduces reusability because location changes between scans. It should be excluded if reusability is intended. Reused classifiers may misclassify materials if the new dataset does not share similar characteristics (e.g., data value ranges or material locations).
*   #### DINO Features for SVM/RF Classification
    *   **Number**: SVM IoU on CT-ORG dataset with DINO features: 0.24 (liver), 0.36 (bones), 0.0 (other classes), mean 0.09. Fit time: 407s. Inference time: 2077s.
*   #### ICA-based Transfer Function Design
    *   **Definition**: A technique using Independent Component Analysis (ICA) to represent voxel signatures via linear transformation into a space where manual classification is simpler, often achievable using separator planes perpendicular to the new coordinate axes. ICA infers the linear transformation coefficients to simplify the signature representation.
    *   **Step**: 1. Apply ICA to voxel signatures. 2. Infer appropriate linear transformation coefficients. 3. Transform voxel signatures into the new space. 4. Perform manual classification using separator planes perpendicular to the new axes.
*   #### DINO Feature Descriptor Construction
    *   **Step**: Extract semantic object parts by applying K-means clustering on image collections. Number of parts: 10 by default. Build image descriptor similar to Histogram-of-Gradients (HoG): evenly split part segmentation maps into 4x4 grid, compute part histogram within each cell, normalize histogram per cell into unit vector, concatenate 16 histograms as image descriptor. Use cosine distance between descriptors to build MST and final graph.
*   #### SAM Segment Merging via Region Adjacency Graph
    *   **Definition**: Merging 2D SAM segments belonging to the same 3D plane using a Region Adjacency Graph (RAG) partitioned by normal vector similarity and planar distance.
    *   **Step**: Construct RAG where nodes are SAM segments and edges connect adjacent regions. Partition the RAG by cutting edges between nodes from different planes. Compute planar distance $d_p$ for each pixel using the point-normal equation $n \cdot p + d_p = 0$, where $p$ is the 3D point derived from depth and camera intrinsics. Assign average normal and planar distance values within each SAM segment to the corresponding node in the RAG. Threshold these values to cut edges.
    *   **Formula**: $d_p = d_{(u,v)} \cdot (\frac{n_1}{f_x}(u_0-u) + \frac{n_2}{f_y}(v_0-v) - n_3)$. Where $d_p$ is the planar distance, $d_{(u,v)}$ is the depth, $n$ is the normal vector, $f_x, f_y$ are focal lengths, $u_0, v_0$ is the principal point.
*   #### Contrastive Lift
    *   **Step**: Perform labeling in a low-dimensional Euclidean space to reduce the dimensions required for pairwise distance calculations. Apply a slow-fast clustering objective function for scalable instance grouping.
    *   **Parameter**: Maximum number of objects per scene: up to 500.

## Background
Tzeng et al. implemented multi-dimensional transfer functions as neural networks of the back propagation type and Support Vector Machines (SVMs) to classify volume data based on multi-dimensional features [S1]. Subsequent developments included the integration of AdaBoost with Error-Correcting Output Codes (ECOC) for real-time interactive classification [12549-adaboost-volume-classification.md] and the use of Self-Organizing Maps (SOM) for unsupervised segmentation [7597-k-means-based-hybrid-segmentation.md] [G]. More recently, deep learning techniques such as CNNs for viewpoint selection [15365-cnn-feature-based-viewpoint-selection.md] and self-supervised features like DINO for segmentation [S2] have expanded the capabilities of this family. Independent Component Analysis (ICA) has also been applied to simplify high-dimensional signature spaces for manual classification [S3, unofficial].

## Sources
[S1] An Intelligent System Approach to Higher-Dimensional Classification of Volume Data, https://doi.org/10.1109/tvcg.2005.38, fetched 2026-10-27
[S2] Leveraging Self-Supervised Vision Transformers for Segmentation-Based Transfer Function Design., https://doi.org/10.1109/tvcg.2024.3401755, fetched 2026-10-26
[S3] Especificação de funções de transferência unidimensionais e multidimensionais para visualização volumétrica direta, http://hdl.handle.net/10183/12077, fetched 2026-10-30 (unofficial)
[S4] LU-NeRF: Scene and Pose Estimation by Synchronizing Local Unposed NeRFs, https://doi.org/10.1109/iccv51070.2023.01679, fetched 2026-10-26
[S5] Planar Gaussian Splatting, https://doi.org/10.1109/wacv61041.2025.00863, fetched 2026-10-26
[S6] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
