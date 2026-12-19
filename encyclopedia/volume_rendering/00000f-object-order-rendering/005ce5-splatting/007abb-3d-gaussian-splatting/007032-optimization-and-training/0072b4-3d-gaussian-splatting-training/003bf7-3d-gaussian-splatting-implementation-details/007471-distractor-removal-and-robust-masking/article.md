# Distractor Removal and Robust Masking

Also called: SpotLessSplats, Adaptive Masking, Utilization-Based Pruning

## Overview
Distractor removal and robust masking addresses the failure of standard 3D Gaussian Splatting (3DGS) in casual captures where transient objects violate the static scene assumption [S1]. These methods enable high-quality novel view synthesis by identifying and ignoring outlier pixels during optimization, either through semantic feature analysis [SpotLessSplats (SLS)](18423-spotlesssplats-sls.md) or gradient-based attribute suppression [Adaptive Masking](24338-adaptive-masking.md).

## Shared principles
The core mechanism involves modifying the standard 3DGS optimization loop to exclude or down-weight contributions from pixels or Gaussians identified as distractors or redundant [G].

**Robust Masking via Semantic Features**
Methods like SpotLessSplats (SLS) leverage pre-trained 2D foundation models to extract semantic feature maps from input images [S1]. Distractors are identified by exploiting these semantic features without explicit supervision [S1]. An initial inlier mask is derived from image residuals and tracked via a histogram to compute a generalized median threshold [S1]. A lightweight MLP classifier is trained simultaneously with the 3DGS model to predict pixel-wise inlier probabilities using a supervision loss derived from different percentile thresholds of the residual mask, alongside a Lipschitz regularization term [S1]. The MLP architecture uses approximately 30K parameters and two nonlinear activations [S1].

**Utilization-Based Pruning (UBP)**
UBP replaces the standard opacity reset to compress the scene representation [S1]. It computes utilization based on accumulated squared gradients of rendered color with respect to projected splat positions, weighted by the inlier mask [S1]. Pruning reduces the Gaussian count by 2× to 6×, cutting training time by at least 2× and inference by 3×, while reducing floaters [S1].

**Adaptive Masking**
Adaptive masking reduces parameter count by selectively disabling attributes for splats that do not require high-fidelity representation [24338-adaptive-masking.md]. It employs a point-wise learnable mask optimized with sparsity and KL losses to align with a target mask ratio, binarized at inference [24338-adaptive-masking.md]. Alternatively, gradient-based adaptive masking applies a hard threshold to attribute gradients during backpropagation, suppressing updates for attributes below a magnitude threshold [24338-adaptive-masking.md].

## Subtopics

### [SpotLessSplats (SLS)](18423-spotlesssplats-sls.md)
A robust 3DGS framework that enables high-quality reconstruction from casually captured video data containing transient distractors. It uses unsupervised detection of outliers in training images by leveraging pre-trained text-to-image features and robust optimization to ignore these distractors. It sets itself apart from sibling methods like [DeSplat](12925-desplat.md) or [360 Gaussian Splatting](12929-360-gaussian-splatting.md) by specifically addressing the problem of semantic outlier modeling in casual captures, using feature-space similarities rather than just photometric residuals to identify inliers and outliers.

### [Adaptive Masking](24338-adaptive-masking.md)
Adaptive masking reduces the parameter count and memory footprint of 3D Gaussian Splatting (3DGS) representations by selectively disabling attributes for specific splats that do not require high-fidelity representation [24338-adaptive-masking.md]. It solves the problem of over-parameterization where many splats contribute negligibly to the final image, particularly those with static appearance or low-order spherical harmonic (SH) coefficients [24338-adaptive-masking.md]. Unlike sibling methods that may apply uniform pruning, adaptive masking identifies content-specific requirements, offering superior rate-distortion outcomes compared to hard decision-based gradient thresholding [24338-adaptive-masking.md].

### SLS-mlp
A robust masking method using an MLP to predict distractor masks, compared against SLS-agg (agglomerative clustering) and RobustFilter [S1]. It is a spatio-temporal learned clustering method that trains a lightweight MLP simultaneously with the 3DGS model to allow for higher precision grouping of semantically associated pixels [S1]. The MLP architecture uses an MLP instead of a small CNN, with both having roughly 30K parameters and two nonlinear activations [S1]. SLS-mlp uses an MLP instead of a small CNN to better adapt to subtle transients like shadows, but is marginally slower than the clustering-based SLS-agg [S1]. The regularization coefficient $\lambda$ in eq. (6) has minimal impact on performance [S1].

### SLS-agg
A robust masking method using agglomerative clustering to remove distractors [S1]. It is a fast masking strategy for transient distractor suppression that exploits semantic features to identify distractors without explicit supervision, using spatial clustering to assign an inlier-outlier classification to each cluster [S1]. It performs agglomerative clustering on semantic features extracted from the scene [S1]. The number of agglomerative clusters $C$ affects performance; results improve with more clusters, plateauing for $C \ge 100$ [S1]. SLS-agg is faster than SLS-mlp because it does not require further training, whereas SLS-mlp trains a lightweight MLP simultaneously with the 3DGS model [S1].

## Background
SpotLessSplats was introduced to address the challenge of transient distractors in casual 3DGS captures [S1]. The work establishes a class of masking strategies that exploit semantic features to effectively identify transient distractors without any explicit supervision [S1]. It introduces Utilization-Based Pruning (UBP) as a complementary technique to compress the scene representation while maintaining quality [S1]. The method is designed for widespread adoption of 3DGS in real-world in-the-wild applications [S1].

## Sources
[S1] SpotLessSplats: Ignoring Distractors in 3D Gaussian Splatting, https://doi.org/10.1145/3727143, fetched 2026-10-27
