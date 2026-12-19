# Distractor Removal and Robust Masking

Also called: SpotLessSplats, Adaptive Masking, Utilization-Based Pruning

## Overview
Distractor removal and robust masking addresses the failure of standard 3D Gaussian Splatting (3DGS) in casual captures where transient objects violate the static scene assumption [S1]. These methods enable high-quality novel view synthesis by identifying and ignoring outlier pixels during optimization, either through semantic feature analysis or gradient-based attribute suppression [S1].

## Shared principles
The core mechanism involves modifying the standard 3DGS optimization loop to exclude or down-weight contributions from pixels or Gaussians identified as distractors or redundant.

**Robust Masking via Semantic Features**
Methods like SpotLessSplats (SLS) leverage pre-trained 2D foundation models (e.g., Stable Diffusion) to extract semantic feature maps $F$ from input images [S1]. Distractors are identified by analyzing the consistency of these features across views or their deviation from the rendered image [S1].
*   **Photometric Baseline:** An initial mask is derived from the 1-norm residual $R_n = \|I_n - \hat{I}_n\|_1$ between the input image $I_n$ and the rendered image $\hat{I}_n$ [S1]. A generalized median $\rho$ is computed using a histogram with $B$ buckets of width $10^{-3}$, updated via a discounted update to maintain a moving estimate of the distribution [S1]. The initial inlier mask $M_n^{(t)}$ is computed as:
    $$ M_n^{(t)} = \mathbb{1}\{R_n > \rho\} \circledast B_{3\times3} > 0.5 $$
    where $\mathbb{1}$ is the indicator function, $\circledast$ denotes convolution with a normalized $3 \times 3$ box filter $B_{3\times3}$, and the condition $> 0.5$ implies a majority vote within the filter window [S1].
*   **Spatio-Temporal Clustering:** A lightweight MLP classifier $H$ with parameters $\theta^{(t)}$ is trained to predict pixel-wise inlier probabilities $M_{mlp}^{(t)} = H(F; \theta^{(t)})$ [S1]. The architecture uses $1 \times 1$ convolutions, acting i.i.d. across pixels, with approximately 30K parameters and two nonlinear activations [S1]. The loss function is:
    $$ L(\theta^{(t)}) = L_{sup}(\theta^{(t)}) + \lambda L_{reg}(\theta^{(t)}) $$
    where the supervision loss $L_{sup}$ uses labels $U^{(t)}$ (mask with $\tau=0.5$) and $L^{(t)}$ (mask with $\tau=0.9$):
    $$ L_{sup}(\theta^{(t)}) = \max(U^{(t)} - H(F; \theta^{(t)}), 0) + \max(H(F; \theta^{(t)}) - L^{(t)}, 0) $$
    The regularization term $L_{reg}$ is a standard regularization with coefficient $\lambda$ that has minimal impact on performance [S1]. The MLP is trained interleaved with 3DGS optimization [S1].

**Utilization-Based Pruning (UBP)**
UBP replaces the standard opacity reset to compress the scene representation by pruning Gaussians that contribute negligibly to the rendered image [S1].
*   **Utilization Metric:** The utilization $u_g$ of a Gaussian $g$ is computed as the expected squared gradient of the rendered color $\hat{I}_{h,w}$ with respect to the projected splat position $x_g$, weighted by the inlier mask $M_{h,w}^{(t)}$:
    $$ u_g = \sum_{t \in N_T(t)} \mathbb{E}_{w,h} \left[ M_{h,w}^{(t)} \cdot \left( \frac{\partial \hat{I}_{h,w}^{(t)}}{\partial x_g} \right)^2 \right] $$
    The expectation is over pixels $(w,h)$ in the image, and the sum is over the accumulated set of $|N_T(t)|=100$ images [S1].
*   **Pruning:** Gaussians with $u_g < \kappa$ (where $\kappa = 10^{-8}$) are pruned [S1]. This reduces the number of Gaussians by 2× to 6×, reducing training time by at least 2× and inference time by 3×, while maintaining reconstruction quality and reducing floaters [S1].

**Adaptive Masking**
Adaptive masking reduces parameter count by selectively disabling attributes for splats that do not require high-fidelity representation [S1].
*   **Learnable Mask:** A continuous mask $m_{i, attr} \in [0, 1]$ is introduced for each attribute $attr$ of each Gaussian $i$ [S1]. The attribute is modified as $A'_{i, attr} = A_{i, attr} \times m_{i, attr}$ [S1]. Optimization includes a sparsity loss and a KL loss to align the proportion of active points with a target mask ratio [S1]. At inference, the mask is binarized (e.g., threshold 0.5) [S1].
*   **Gradient-Based Masking:** Gradients $\nabla_{attr}$ are computed during backpropagation. Gradients below a threshold $\tau$ are set to zero:
    $$ \nabla'_{attr} = \begin{cases} \nabla_{attr} & \text{if } |\nabla_{attr}| > \tau \\ 0 & \text{otherwise} \end{cases} $$
    This retains only high-magnitude gradients, effectively identifying points that require specific attribute values [S1].

## Subtopics

### [SpotLessSplats (SLS)](18423-spotlesssplats-sls.md)
A robust 3DGS framework that enables high-quality reconstruction from casually captured video data containing transient distractors. It uses unsupervised detection of outliers in training images by leveraging pre-trained text-to-image features and robust optimization to ignore these distractors. It sets itself apart from sibling methods like [DeSplat](12925-desplat.md) or [360 Gaussian Splatting](12929-360-gaussian-splatting.md) by specifically addressing the problem of semantic outlier modeling in casual captures, using feature-space similarities rather than just photometric residuals to identify inliers and outliers.

### [Adaptive Masking](24338-adaptive-masking.md)
Adaptive masking reduces the parameter count and memory footprint of 3D Gaussian Splatting (3DGS) representations by selectively disabling attributes for specific splats that do not require high-fidelity representation. It solves the problem of over-parameterization where many splats contribute negligibly to the final image, particularly those with static appearance or low-order spherical harmonic (SH) coefficients. Unlike sibling methods that may apply uniform pruning, adaptive masking identifies content-specific requirements, offering superior rate-distortion outcomes compared to hard decision-based gradient thresholding.

### SLS-mlp
A robust masking method using an MLP to predict distractor masks, compared against SLS-agg (agglomerative clustering) and RobustFilter [S1]. It is a spatio-temporal learned clustering method that trains a lightweight MLP simultaneously with the 3DGS model to allow for higher precision grouping of semantically associated pixels [S1]. The MLP architecture uses an MLP instead of a small CNN, with both having roughly 30K parameters and two nonlinear activations [S1]. SLS-mlp uses an MLP instead of a small CNN to better adapt to subtle transients like shadows, but is marginally slower than the clustering-based SLS-agg [S1]. The regularization coefficient $\lambda$ in eq. (6) has minimal impact on performance [S1].

### SLS-agg
A robust masking method using agglomerative clustering to remove distractors [S1]. It is a fast masking strategy for transient distractor suppression that exploits semantic features to identify distractors without explicit supervision, using spatial clustering to assign an inlier-outlier classification to each cluster [S1]. It performs agglomerative clustering on semantic features extracted from the scene [S1]. The number of agglomerative clusters $C$ affects performance; results improve with more clusters, plateauing for $C \ge 100$ [S1]. SLS-agg is faster than SLS-mlp because it does not require further training, whereas SLS-mlp trains a lightweight MLP simultaneously with the 3DGS model [S1].

## Background
SpotLessSplats was introduced to address the challenge of transient distractors in casual 3DGS captures [S1]. The work establishes a class of masking strategies that exploit semantic features to effectively identify transient distractors without any explicit supervision [S1]. It introduces Utilization-Based Pruning (UBP) as a complementary technique to compress the scene representation while maintaining quality [S1]. The method is designed for widespread adoption of 3DGS in real-world in-the-wild applications [S1].

## Sources
[S1] SpotLessSplats: Ignoring Distractors in 3D Gaussian Splatting, https://doi.org/10.1145/3727143, fetched 2026-10-27
