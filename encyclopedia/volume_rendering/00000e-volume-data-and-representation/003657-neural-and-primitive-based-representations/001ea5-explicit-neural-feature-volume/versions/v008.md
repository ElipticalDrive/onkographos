# Explicit Neural Feature Volume


## Overview
Explicit Neural Feature Volume stores neural feature data as a large, explicitly allocated tensor, as opposed to a hybrid explicit-implicit model where features are compressed into a secondary neural network [S1]. It solves the problem of reconstruction quality degradation in limited-angle tomography, where hybrid methods encourage blur in the missing wedge direction [S1]. It sets itself apart from sibling methods by prioritizing reconstruction fidelity over final model compactness, yielding higher PSNR and lower intermediate training memory at the cost of larger final storage size [S1].

## How it works
**Inputs and Outputs:** Not given in the sources.
**Data Structures:** The core data structure is an explicit tensor storing neural features directly in memory, rather than encoding them into the weights of a secondary network [S1]. Hierarchical implementations may apply an octree structure for optimization, where leaf nodes store feature vectors and are merged, split, or culled to skip empty space [S1].
**Steps:** Not given in the sources.
**Formulas:** Not given in the sources.
**Parameters:** Grid resolution, feature dimension, and decoder depth are not given in the sources.
**Edge Cases and Pitfalls:** Using a hybrid explicit-implicit model increases training time and intermediate memory consumption because all feature volumes must be decoded to trace rays for one view [S1]. Hybrid models worsen PSNR in limited-angle tomography by encouraging blur in the missing wedge direction, whereas explicit representations avoid this additional regularization-induced blur [S1].

## Subtopics

### [Decoder Network](2301-decoder-network.md)
Transforms multi-element feature vectors into scalar density values, acting as a regularizer for difficult reconstruction conditions. It sets itself apart from hybrid models by operating on explicitly stored volumes rather than compressed implicit networks. Choose it when regularization is needed to improve reconstruction quality.

### [Density Activation](2421-density-activation.md)
Maps raw neural network outputs to volumetric density and opacity for volume rendering. It sets itself apart by ensuring non-negative density and accounting for the sampling interval during ray marching. Choose it when accurate opacity modeling is required.

### [DINO ViT Feature Extraction](6425-dino-vit-feature-extraction.md)
Extracts high-level semantic features from volumetric data using a frozen Vision Transformer to overcome intensity-based ambiguity. It sets itself apart by providing a one-time feature extraction pipeline that enables interactive exploration without model training. Choose it when semantic segmentation is needed without extensive annotation.

### [Neural Volume Construction](8453-neural-volume-construction.md)
Aggregates multi-view or temporal information into a unified 3D explicit feature structure. It sets itself apart from implicit MLPs by explicitly constructing a voxel grid or sparse tensor. Choose it when geometric and semantic coherence must be preserved in a unified 3D structure.

### [TensoRF Vector-Matrix Decomposition](9759-tensorf-vector-matrix-decomposition.md)
Factorizes 4D feature volumes into sums of outer products between matrices and vectors. It sets itself apart by using vector, matrix, and time components to represent 4D volumes with stronger regularization. Choose it for few-shot radiance field reconstruction where basis functions improve quality over single-factor models.

### [BackEnd Neural Network Module](11274-backend-neural-network-module.md)
Processes point features using a PointTransformerV3 architecture with downsampling and zero-convolution blocks. It sets itself apart by incorporating a gating mechanism within the explicit neural feature volume pipeline. Choose it for explicit pipelines requiring advanced point cloud processing.

## Operating characteristics
- **Time Complexity:** Training time is lower than hybrid explicit-implicit models because it avoids the overhead of decoding an implicit network for every ray trace [S1].
- **Memory Complexity:** Final model size is larger than hybrid models, but intermediate memory consumption during training is lower than hybrid models, which must decode all features for ray tracing [S1].
- **Performance:** Provides higher PSNR than hybrid methods, especially in limited-angle tomography scenarios [S1].
- **Strengths:** Better reconstruction quality in difficult conditions (e.g., missing wedge); acts as a regularizer via the decoder [S1].
- **Limitations:** Higher final storage size compared to compressed implicit representations; requires careful management of explicit memory [S1].

## Background
The approach is detailed in NeAT (Neural Adaptive Tomography) [S1]. It was developed to address limitations in hybrid explicit-implicit representations like ACORN, which suffered from blur in limited-angle tomography and high intermediate memory usage [S1]. The approach leverages the explicit storage of features to allow for structural optimizations like octree refinement, which merges, splits, and culls leaf nodes every few epochs to skip empty space and reduce reconstruction time [S1].

## Sources
[S1] NeAT: Neural Adaptive Tomography, https://doi.org/10.48550/arxiv.2202.02171, fetched 2026-10-26
