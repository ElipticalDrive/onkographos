# Data Feature-Based Classification

Also called: Multi-Dimensional Transfer Function (MDTF) design, Feature-based classification

## Overview
Data Feature-Based Classification methods determine the optical properties of volume rendering samples by evaluating classification functions that utilize derived data features—such as gradients, curvature, color ratios, or statistical distributions—rather than relying solely on raw scalar intensity values [S1, unofficial][S2]. The approach employs attributes like 'range weight' and 'local variance' to capture domain knowledge and enable additional visualization possibilities [S1, unofficial]. It sets itself apart from global histogram-based or simple intensity-threshold methods by incorporating local neighborhood information and domain-specific attributes into the classification decision [S1, unofficial].

## Shared principles
All methods in this family share the core mechanism of evaluating a classification function $C(\mathbf{x})$ for each sample point $\mathbf{x}$ in the volume to produce optical properties [G]. The function $C$ maps a feature vector $\mathbf{f}(\mathbf{x})$—derived from the raw data $V(\mathbf{x})$ and its neighborhood—to color and opacity [G]. The feature vector may include scalar values, gradients, color components, or statistical measures [S1, unofficial][S2].

## Subtopics

### [Curvature-based Transfer Function](5452-curvature-based-transfer-function.md)
The Curvature-based Transfer Function (cbTF) is a feature-based classification method that maps data values and local surface curvature to optical properties (color and opacity) to distinguish structural transitions, particularly in medical imaging. It sets itself apart from gradient-based methods by utilizing second-order derivative information to highlight contours, ridges, and valleys, making it especially effective for non-photorealistic rendering that emphasizes surface geometry. Unlike [Data Feature-Based Classification](5934-data-feature-based-classification.md) methods that rely primarily on intensity or first-order gradients, cbTF explicitly models the shape of isosurfaces to differentiate features of similar intensity but different curvature.

### [Shape-based Transfer Function Generation](5941-shape-based-transfer-function-generation.md)
Shape-based Transfer Function Generation is a classification method that assigns optical properties to volumetric features based on their 3D shape rather than just intensity or gradient magnitude. It solves the problem of distinguishing features with overlapping intensity ranges (e.g., contrast-filled vessels vs. bones) by using a shape descriptor derived from curve-skeletons. Unlike per-voxel classification methods such as [Curvature-based Transfer Function](5452-curvature-based-transfer-function.md) which rely on local filters, this method classifies complete volumetric features using curve-skeletons, allowing for a more intuitive user interface where optical properties are assigned to shape classes rather than individual voxels.

### [High-Dimensional Classification with Color Data](6327-high-dimensional-classification-with-color-data.md)
This method classifies color volume data by assigning opacity based on a classification function that utilizes RGB values, neighbor colors, and spatial position, thereby avoiding the difficulty of specifying three-dimensional transfer functions for RGB data. Unlike methods using Independent Component Analysis (ICA) that require users to work in a derived data space, this method allows users to work directly with original RGB data.

### [Robust Material Graph Deduction](7459-robust-material-graph-deduction.md)
Robust Material Graph Deduction automatically discovers material interiors and their spatial interconnectivity within a volume to generate transfer functions, solving the problem of manual classification by moving beyond interface-only analysis. It constructs a graph $G(M, I)$ where nodes $M$ represent materials defined by intensity distributions and occlusion, and edges $I$ represent interfaces between adjacent materials.

### [Feature Graph](8595-feature-graph.md)
The Feature Graph is a hierarchical data structure that represents classified voxel models as a directed acyclic graph (DAG). It solves the problem of managing complex, multi-criteria classifications where voxels belong to multiple overlapping semantic classes simultaneously. Unlike standard single-criterion classification, it explicitly models the inclusion relationships between disjoint classes of different criteria, enabling efficient multiresolution storage and focus+context rendering. It builds on [Data Feature-Based Classification](5934-data-feature-based-classification.md) [G].

### [Attribute Ranking Heuristic](11691-attribute-ranking-heuristic.md)
A greedy heuristic that ranks volumetric attributes by relevance to guide the construction of voxel signatures for classification. It selects attributes sequentially, using entropy to choose the first attribute and multiple correlation to rank subsequent ones.

### [Feature Visualization](12064-feature-visualization.md)
Feature Visualization maps high-dimensional feature vectors extracted from training images into a 3D RGB color space to enable visual inspection of latent representations. It solves the problem of interpreting abstract, high-dimensional feature spaces by reducing them to a viewable format using Principal Component Analysis (PCA). Unlike direct scalar visualization, this method reveals semantic or geometric relationships within the feature space, distinguishing object parts from background noise based on learned feature consistency.

### [Machine Learning and Feature Extraction](12097-machine-learning-and-feature-extraction.md)
This family applies machine learning and feature extraction techniques to classify volume data and design transfer functions [G]. It solves the problem of manually defining classification boundaries in high-dimensional feature spaces by automating the learning of these boundaries from data [G]. It sets itself apart from its siblings, such as [Curvature-based Transfer Function](5452-curvature-based-transfer-function.md) and [Local Histogram-based Classification Probability](14137-local-histogram-based-classification-probability.md), by relying on algorithmic learning paradigms (e.g., K-means, AdaBoost, CNNs) rather than heuristic geometric measures or statistical histogram analysis [G].

### [Similarity-based Classification](12242-similarity-based-classification.md)
Similarity-based classification methods determine the optical properties of volume rendering samples by measuring the similarity between a local feature vector and a reference set, rather than relying on absolute scalar values or simple gradient magnitudes. This approach solves the problem of classifying complex, high-dimensional, or semantically rich data where intensity alone is insufficient to distinguish materials or features. It sets itself apart from global histogram-based or intensity-threshold methods by focusing on the relational structure or geometric alignment of feature vectors, allowing for robust segmentation of regions with similar functional or structural characteristics even if their absolute values differ.

### [Local Histogram-based Classification Probability](14137-local-histogram-based-classification-probability.md)
This method separates overlapping tissues in volume rendering by using local histogram range weights as a second attribute (classification probability) alongside intensity, allowing a 2D Transfer Function to distinguish materials with identical intensity values but different neighborhood contexts. It extends standard intensity-based classification by evaluating the "narrowness" or concentration of intensity values within a local neighborhood, enabling the differentiation of structures like contrast-filled vessels and spongy bone which share similar scalar values.

### [Critical Point Classification](14338-critical-point-classification.md)
Critical Point Classification identifies and categorizes stationary points (where the gradient vanishes) in a differentiable scalar field to define the topological skeleton of the data. It builds on [Data Feature-Based Classification](5934-data-feature-based-classification.md) by evaluating local differential properties rather than raw intensity values [G].

### [Subspace Clustering via Spectral Clustering](20056-subspace-clustering-via-spectral-clustering.md)
This method identifies low-dimensional linear subspaces within high-dimensional attribute spaces by representing each data sample as a linear combination of other samples, thereby revealing underlying subspace structures. It distinguishes itself from sibling methods like [Similarity-based Classification](12242-similarity-based-classification.md) by explicitly modeling data as a union of non-uniform dimensional subspaces rather than relying on pairwise distance metrics or fixed-dimensional clusters.

### Domain Knowledge Attributes for Classification
- [S1, unofficial] Attributes that capture domain knowledge to complement gradient-based measures. The paper specifically employs 'range weight' and 'local variance' as examples of these attributes to enable additional visualization possibilities.

### Color-based Feature Detectors
- [S2] Feature detectors that exploit color separation in RGB image data to highlight specific tissues by computing normalized ratios of individual color channels.
- [S2] $c_R = R / (R + G + B)$, where $c_R$ is the red feature detector, and $R, G, B$ are the red, green, and blue channel values respectively.
- [S2] $c_G = G / (R + G + B)$, where $c_G$ is the green feature detector.
- [S2] $c_B = B / (R + G + B)$, where $c_B$ is the blue feature detector.
- [S2] $c_{BR} = 0.5 * c_R + 1.0 * c_G$, a brown feature detector created by a weighted linear combination of red and green feature detectors.
- [S2] Brown color composition: Brown is composed of 0.5*R + 1.0*G + 0.0*B.

## Background
The concept of using attributes beyond intensity for classification was formalized in the context of Multi-Dimensional Transfer Function (MDTF) design. The paper "Multi-Dimensional Transfer Function Design Using Sorted Histograms" introduced a set of classifying attributes, including range weight and local variance, to complement common gradient-based measures [S1, unofficial]. This approach allows any type of classifying information to be incorporated in a uniform way, enabling users to dynamically define attributes and select regions in sorted histograms to define classification criteria [S1, unofficial].

In the context of color cryo-imaging, "Enhanced volume rendering techniques for high-resolution color cryo-imaging data" demonstrated the utility of color-based feature detectors [S2]. These detectors exploit the rich color separation of cryo-images using ratio-based features (e.g., $c_R, c_G, c_B$) to highlight specific tissues such as organs or stained cells [S2]. The method also showed how these basic detectors can be combined (e.g., for brown color) to segment complex structures [S2].

## Sources
[S1] Multi-Dimensional Transfer Function Design Using Sorted Histograms, https://doi.org/10.2312/vg/vg06/001-008, fetched 2026-10-26 (unofficial)
[S2] Enhanced volume rendering techniques for high-resolution color cryo-imaging data, https://doi.org/10.1117/12.813756, fetched 2026-11-08
