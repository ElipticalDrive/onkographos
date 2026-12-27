# Semantic and Structure Priors
## Overview
Semantic and Structure Priors augment radiance-field optimization with external supervision derived from pre-trained vision models or geometric consistency constraints, addressing the ambiguity and overfitting inherent in sparse-view or single-view reconstruction . Unlike sibling methods that optimize transfer functions or handle dynamic scenes, this family enforces global semantic consistency or geometric plausibility to stabilize training and improve generalization .

## Shared principles
This family relies on auxiliary losses computed from rendered images or depth maps, leveraging pre-trained encoders or geometric reprojection to guide the optimization of the radiance field parameters $\Theta$ . The core mechanism involves comparing a rendered view against a reference view (either ground-truth or pseudo-labeled) using a metric that is robust to pixel-wise misalignment or geometric inconsistency .

The general optimization objective includes a semantic or geometric term $\mathcal{L}_{prior}$:
$$
\mathcal{L}_{total} = \mathcal{L}_{rgb} + \lambda \mathcal{L}_{prior}
$$
where $\mathcal{L}_{rgb}$ is the standard photometric loss and $\lambda$ is a weighting factor [G]. The prior $\mathcal{L}_{prior}$ is typically derived from:
1. **Global Feature Matching:** Comparing high-level embeddings (e.g., [CLS] tokens or CLIP vectors) of rendered and reference images .
2. **Geometric Consistency:** Enforcing reprojection consistency between depth maps of different views .

## Subtopics

### [Geometry Pseudo Label via Image Warping](11450-geometry-pseudo-label-via-image-warping.md)
Reconstructs 3D geometry from a single reference view by warping depth to unseen views, serving as pseudo ground truth to prevent collapse. It differs from semantic methods by enforcing 3D geometric reprojection consistency rather than semantic feature matching. Choose when single-view depth supervision is needed to prevent geometric collapse.

### [Semantic Pseudo Label with Global Structure Prior](11460-semantic-pseudo-label-with-global-structure-prior.md)
Enforces semantic consistency using the [CLS] token from a pre-trained DINO-ViT, addressing pixel-wise misalignment by comparing global image representations. It differs from CLIP-based methods by using DINO-ViT and direct [CLS] extraction. Choose when global semantic consistency is required and pixel-wise alignment is unreliable.

### [Hierarchical Semantic Guidance](11870-hierarchical-semantic-guidance.md)
Uses a coarse-to-fine sampling strategy with CLIP features to stabilize training, addressing the failure of standard CLIP priors on blurry early-stage renders. It differs from global priors by adapting the sampling stride to the training stage. Choose when training starts with blurry renders and requires progressive semantic refinement.

## Background
The use of semantic and structure priors emerged to address the limitations of NeRF in sparse-view and single-view scenarios, where photometric loss alone leads to overfitting or geometric collapse . Early approaches like DietNeRF used projected image embeddings from CLIP-ViT . Subsequent work introduced DINO-ViT for global structure and hierarchical strategies to handle resolution mismatches . Geometric pseudo-labeling via image warping was developed to provide depth supervision from single views .

## Sources
