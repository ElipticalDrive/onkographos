# Semantic-aware mapping
## Overview
Semantic-aware mapping integrates 2D semantic information into the simultaneous localization and mapping (SLAM) process to guide the optimization of 3D scene representations, such as 3D Gaussians or Neural Radiance Fields (NeRFs) [S1, S2]. It addresses geometric ambiguity and dynamic object interference by distilling 2D semantic labels to constrain 3D structure [S1], or by using semantic priors to distinguish dynamic from static elements [S2]. It distinguishes itself from sibling methods by explicitly leveraging semantic cues or class-wise decomposition to guide reconstruction, rather than relying solely on photometric or geometric constraints [S1, S2].
## Shared principles
The family shares the mechanism of integrating 2D semantic segmentation outputs into the 3D reconstruction pipeline [S1, S2]. Common terms include "semantic distillation," "semantic priors," and "class-wise decomposition." A typical optimization objective combines photometric and semantic terms:
$$
\mathcal{L} = \mathcal{L}_{rgb} + \lambda_{sem} \mathcal{L}_{sem}
$$
where $\mathcal{L}_{rgb}$ is the photometric reconstruction loss, $\lambda_{sem}$ is a weighting factor, and $\mathcal{L}_{sem}$ measures the discrepancy between rendered semantic features (or projected labels) and 2D semantic masks [SemGauss-SLAM](9207-semgauss-slam.md). Gradients from this combined loss update the scene representation parameters and camera poses [G]. Specific implementations vary by representation, such as 3D Gaussians or NeRFs [S1, S2].
## Subtopics

### [SemGauss-SLAM](9207-semgauss-slam.md)
[SemGauss-SLAM](9207-semgauss-slam.md) is a SLAM method that integrates semantic information into the 3D Gaussian Splatting framework. It distinguishes itself from standard radiance-field optimization by distilling 2D semantic labels to guide the Gaussian representation, enabling semantic-aware mapping. It is chosen when semantic consistency is required to prevent redundant splitting in homogeneous regions and to refine camera poses using semantic cues.

### [Unsupervised Asset Grouping](20077-unsupervised-asset-grouping.md)
[Unsupervised Asset Grouping](20077-unsupervised-asset-grouping.md) is a method for categorizing discovered 3D objects by comparing the distributions of color and semantic features among patches using Jensen-Shannon Divergence (JSD) and agglomerative clustering. It solves the problem of object categorization in the absence of explicit object pose information, where pixel-wise comparison is suboptimal. It sets itself apart from sibling methods like SemGauss-SLAM by focusing on post-optimization asset mining and reconfiguration via feature plane discretization rather than joint semantic-geometric optimization during rendering.

### NEDS-SLAM
A SLAM method that considers Gaussian’s semantic information in the simultaneous localization and mapping process by distilling 2D semantic information which can be obtained using 2D segmentation methods or provided by the dataset [S1].

### DDN-SLAM
A SLAM system that integrates semantic priors with NeRF-based representation to distinguish between dynamic and static objects [S2]. It separates tracking and NeRF-based mapping into four threads: segmentation, tracking, mapping, and loop detection [S2]. The segmentation thread identifies and suppresses dynamic feature points and regions [S2]. The tracking thread extracts features, filters them via semantic and geometric cues, computes static optical flow, and produces camera poses and keyframes [S2]. The mapping thread integrates input sparse point cloud to guide NeRF-based ray sampling and uses dynamic-aware masks to drive keyframe selection and volume rendering, preserving static surface geometry [S2]. The loop detection thread detects revisited areas and performs global bundle adjustment, enhancing long-range consistency [S2].

### DNS-SLAM
A dense semantic-aware SLAM framework using class-wise scene decomposition with a hybrid point-based Neural Field mapping module [S2]. It introduces a multi-class neural scene representation that explicitly links object classes to NeRF camera poses [S2]. It leverages 2D semantic priors and multiview image features to strengthen pose estimation through back-projected geometric constraints [S2]. It trains a lightweight coarse model via self-supervision to accelerate tracking [S2]. It refines geometry by supervising occupancy with Gaussian-distributed priors [S2].

### vMAP
A vectorized object-level mapping where each object is detected through its 3D point cloud and instance segmentation map, represented by a separate MLP [S3]. It continually updates 3D bounds via data association across frames [S3]. It leads to improvements in object-level reconstruction quality and runtime efficiency compared to traditional SLAM systems [S3].

## Background
Semantic-aware mapping in the context of Gaussian Splatting and NeRF-based SLAM emerged as a response to the limitations of purely geometric or photometric optimization, particularly in dynamic scenes or textureless regions [G]. Early works initialized Gaussians with LiDAR, while subsequent methods such as SGS-SLAM, NEDS-SLAM, and SemGauss-SLAM integrated 2D semantic information to improve mapping consistency [S1]. The field expanded to include NeRF-based approaches like DDN-SLAM and DNS-SLAM, which use semantic priors to handle dynamic objects and class-wise decomposition [S2]. Object-level mapping methods like vMAP further refined this by representing objects as separate MLPs with continually updated 3D bounds [S3]. These methods are used in robotics for relocalization, navigation, and 6D pose estimation [S1].
## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
