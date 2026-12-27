# Machine Learning and Feature Extraction
## Overview
This family applies machine learning and feature extraction techniques to classify volume data and design transfer functions [G]. It solves the problem of manually defining classification boundaries in high-dimensional feature spaces by automating the learning of these boundaries from data [G]. It sets itself apart from its siblings, such as [Curvature-based Transfer Function](5452-curvature-based-transfer-function.md) and [Local Histogram-based Classification Probability](14137-local-histogram-based-classification-probability.md), by relying on algorithmic learning paradigms (e.g., K-means, AdaBoost, CNNs) rather than heuristic geometric measures or statistical histogram analysis [G].

## Shared principles
All methods in this family share the core mechanism of evaluating a classification function $C(\mathbf{x})$ for each sample point $\mathbf{x}$ in the volume to produce optical properties [G]. The function $C$ maps a feature vector $\mathbf{f}(\mathbf{x})$—derived from the raw data $V(\mathbf{x})$ and its neighborhood—to color and opacity [G]. The feature vector may include scalar values, gradients, color components, or statistical measures [S1][S2].

## Subtopics

### [K-means-based hybrid segmentation](7597-k-means-based-hybrid-segmentation.md)
Enhances ray casting object distinction by combining Self-Organizing Map (SOM) initialization with K-means clustering and Fisher discriminant analysis. It sets itself apart by using texture features (Diagonal Busyness Factor) and avoiding local optima through neural map initialization. Choose it for unsupervised segmentation of volumes with complex texture and color characteristics.

### [AdaBoost Look Up Table (LUT) Classification](12547-adaboost-look-up-table-lut-classification.md)
Uses a Look Up Table to store trained AdaBoost weak classifiers for rapid GPU inference. It sets itself apart by pre-computing parameters into a static LUT, enabling real-time testing. Choose it for interactive, multi-class segmentation requiring high performance.

### [AdaBoost Volume Classification](12549-adaboost-volume-classification.md)
An interactive, supervised framework using Error Correcting Output Codes (ECOC) with Discrete AdaBoost. It sets itself apart by avoiding complex optimization procedures (like Graph Cuts) and handling thinned structures effectively. Choose it for real-time, user-guided multi-class segmentation.

### [Two-stage k-means Streamline Clustering](14478-two-stage-k-means-streamline-clustering.md)
Abstracts 3D vector fields by clustering streamlines into coherent bundles using spatial and entropy-based shape metrics. It sets itself apart by targeting streamline topology specifically. Choose it for visualizing flow fields in vector data.

### [CNN-feature based viewpoint selection](15365-cnn-feature-based-viewpoint-selection.md)
Selects optimal viewpoints by matching input volume features to a collected image set using Convolutional Neural Networks. It sets itself apart by separating viewpoint estimation from similarity calculation. Choose it for automatic camera positioning in volume visualization.

### [Hybrid Approaches (3D)](24458-hybrid-approaches-3d.md)
Combines distinct classification techniques to leverage complementary strengths. It sets itself apart by integrating disparate mechanisms (e.g., probabilistic segmentation with geometric refinement). Choose it when single-method approaches fail to capture complex material boundaries.

### Classifier Reuse
Saving a trained neural network or SVM configuration to apply it to new data sets with similar characteristics, reducing classification time [S1]. Apply the saved classifier to the new data set [S1]. If misclassification occurs, the user can refine it by supplying additional training data [S1]. The saved classifier size is under 30 kilobytes [S1]. Position information is specific to a given data set; using it reduces reusability because location changes between scans [S1]. It should be excluded if reusability is intended [S1]. Reused classifiers may misclassify materials if the new data set does not share similar characteristics (e.g., data value ranges or material locations) [S1].

### DINO Features for SVM/RF Classification
SVM IoU on CT-ORG dataset with DINO features: 0.24 (liver), 0.36 (bones), 0.0 (other classes), mean 0.09. Fit time: 407s. Inference time: 2077s [S2].

### ICA-based Transfer Function Design
A technique using Independent Component Analysis (ICA) to represent voxel signatures via linear transformation into a space where manual classification is simpler, often achievable using separator planes perpendicular to the new coordinate axes [S3, unofficial]. ICA infers the linear transformation coefficients to simplify the signature representation [S3, unofficial]. 1. Apply ICA to voxel signatures. 2. Infer appropriate linear transformation coefficients [S3, unofficial]. 3. Transform voxel signatures into the new space [S3, unofficial]. 4. Perform manual classification using separator planes perpendicular to the new axes [S3, unofficial].

### DINO Feature Descriptor Construction
Extract semantic object parts by applying K-means clustering on image collections [S4]. Number of parts: 10 by default [S4]. Build image descriptor similar to Histogram-of-Gradients (HoG): evenly split part segmentation maps into 4x4 grid, compute part histogram within each cell, normalize histogram per cell into unit vector, concatenate 16 histograms as image descriptor [S4]. Use cosine distance between descriptors to build MST and final graph [S4].

### SAM Segment Merging via Region Adjacency Graph
Merging 2D SAM segments belonging to the same 3D plane using a Region Adjacency Graph (RAG) partitioned by normal vector similarity and planar distance [S5]. Construct RAG where nodes are SAM segments and edges connect adjacent regions [S5]. Partition the RAG by cutting edges between nodes from different planes [S5]. Compute planar distance $d_p$ for each pixel using the point-normal equation $n \cdot p + d_p = 0$, where $p$ is the 3D point derived from depth and camera intrinsics [S5]. Assign average normal and planar distance values within each SAM segment to the corresponding node in the RAG [S5]. Threshold these values to cut edges [S5]. $d_p = d_{(u,v)} \cdot (\frac{n_1}{f_x}(u_0-u) + \frac{n_2}{f_y}(v_0-v) - n_3)$. Where $d_p$ is the planar distance, $d_{(u,v)}$ is the depth, $n$ is the normal vector, $f_x, f_y$ are focal lengths, $u_0, v_0$ is the principal point [S5].

### Contrastive Lift
Perform labeling in a low-dimensional Euclidean space to reduce the dimensions required for pairwise distance calculations [S6]. Apply a slow-fast clustering objective function for scalable instance grouping [S6]. Maximum number of objects per scene: up to 500 [S6].

## Background
The approach originated from the need to automate the tedious process of designing multi-dimensional transfer functions for volume data [G]. Tzeng et al. introduced the "Intelligent System Approach" in 2005, utilizing Support Vector Machines (SVMs) and neural networks for higher-dimensional classification [S1]. Earlier work by Takanashi et al. (2002) explored using Independent Component Analysis (ICA) to simplify voxel signature spaces for manual classification [S3, unofficial]. The field has since expanded to include ensemble methods like AdaBoost [12549-adaboost-volume-classification.md], deep learning architectures like CNNs for viewpoint selection [15365-cnn-feature-based-viewpoint-selection.md], and self-supervised features like DINO for segmentation [S2].

## Sources
[S1] An Intelligent System Approach to Higher-Dimensional Classification of Volume Data, https://doi.org/10.1109/tvcg.2005.38, fetched 2026-10-27
[S2] Leveraging Self-Supervised Vision Transformers for Segmentation-Based Transfer Function Design., https://doi.org/10.1109/tvcg.2024.3401755, fetched 2026-10-26
[S3] Especificação de funções de transferência unidimensionais e multidimensionais para visualização volumétrica direta, http://hdl.handle.net/10183/12077, fetched 2026-10-30 (unofficial)
[S4] LU-NeRF: Scene and Pose Estimation by Synchronizing Local Unposed NeRFs, https://doi.org/10.1109/iccv51070.2023.01679, fetched 2026-10-26
[S5] Planar Gaussian Splatting, https://doi.org/10.1109/wacv61041.2025.00863, fetched 2026-10-26
[S6] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
