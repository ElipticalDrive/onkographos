# Uncertainty and Probabilistic Modeling


## Overview
Uncertainty and Probabilistic Modeling in 3D Gaussian Splatting (3DGS) estimates the reliability of predicted colors, depths, and geometric parameters [G]. It differs from sibling methods like [DeSplat](12925-desplat.md) or [360 Gaussian Splatting](12929-360-gaussian-splatting.md) by explicitly modeling parameter distributions or post-hoc error statistics rather than just refining geometry or appearance [G]. It enables active view selection [S1], robust reconstruction under sparse or asynchronous data [S2], and detection of out-of-distribution regions [S3, unofficial].

## Shared principles
The family shares the goal of quantifying uncertainty in 3DGS, but the mechanisms vary significantly:
1. **Fisher Information / Hessian-based:** Uses the curvature of the loss landscape (Fisher Information Matrix) to approximate parameter uncertainty [S1].
2. **Variational Inference:** Frames 3DGS as a Gaussian Mixture Model (GMM) and optimizes a variational posterior over parameters using Coordinate Ascent Variational Inference (CAVI), avoiding gradient-based optimization through the renderer [S4, unofficial].
3. **Post-hoc Feature Aggregation:** Computes primitive-level statistics (coverage, error) from training views and aggregates them into feature maps, which are then regressed to predict uncertainty for novel views without retraining [S3, unofficial].
4. **Probabilistic Generative Frameworks:** Treats learnable parameters and camera poses as latent random variables inferred via Maximum a Posteriori (MAP), allowing for general handling of data uncertainty (missing views, asynchrony) [S2].

## Subtopics

### [FisherRF](15865-fisherrf.md)
Estimates predictive uncertainty in 3DGS parameters and selects the next-best view by maximizing Expected Information Gain (EIG). It differs from [Variational Bayes Gaussian Splatting](17968-variational-bayes-gaussian-splatting.md) by not modifying the model architecture to infer a full posterior, and from [PRIMU](18660-primu.md) by not relying on post-hoc feature aggregation. Choose it when efficient active view selection and uncertainty quantification are needed without retraining [15865-fisherrf.md].

### [Variational Bayes Gaussian Splatting](17968-variational-bayes-gaussian-splatting.md)
Frames the training of Gaussian splats as variational inference over the parameters of a Gaussian Mixture Model (GMM), rather than optimizing for a maximum likelihood solution via backpropagation. It differs from [FisherRF](15865-fisherrf.md) by deriving closed-form update rules that enable continual learning from sequentially streamed 2D and 3D data without catastrophic forgetting or the need for replay buffers. Choose it for continual learning scenarios [17968-variational-bayes-gaussian-splatting.md].

### [PRIMU](18660-primu.md)
A post-hoc uncertainty estimation (UE) framework for 3D Gaussian Splatting (GS) that constructs primitive-level representations of error and visibility/coverage from training views, renders them to produce uncertainty feature maps, and aggregates them via pixel-wise regression on holdout data to estimate uncertainties for novel views. It differs from sibling methods by operating entirely as post-processing without requiring GS retraining, allowing it to be applied to existing trained models. Choose it for uncertainty estimation on pre-trained models [18660-primu.md].

### 3DGS Uncertainty Calculation via Fisher Information
Computes an uncertainty attribute for 3D Gaussians based on the negative log-likelihood of the rendered pixel value, interpreted as Fisher information [S1]. It computes the dot product of the gradient with itself to obtain the uncertainty value $\bar{C}_{V;G}$ [S1]. The uncertainty is defined as $\bar{C}_{V;G} = -\log p_f(\pi|V; G)$, where $p_f$ is the probability density function of the rendered pixel $\pi$ given view $V$ and Gaussian parameters $G$ [S1]. The derivation assumes volume rendering of 3D Gaussians meets regularity conditions: partial derivative exists almost everywhere, integral differentiability, and support independence from $G$ [S1].

### Graphical X Splatting (GraphiXS)
A probabilistic framework that incorporates data uncertainty (view sparsity, missing frames, camera asynchronization) into Gaussian Splatting by treating learnable parameters as latent variables and camera poses/times as random variables, inferred via Maximum a Posteriori (MAP) [S2]. The 'X' in GraphiXS is not necessarily Gaussian; the framework uses the general term 'component' to allow instantiation with different primitives like Gaussians or Student’s-t [S2]. It formulates GraphiXS as a generative process by introducing stochasticity into the individual steps of 4DGS, treating all learnable parameters (e.g., component location) as latent variables to be inferred via MAP [S2]. It treats camera pose and frame time as samples of random variables, rather than fixed observations, to incorporate uncertainty in them [S2], and imposes various prior distributions to regulate the behaviors of the components [S2]. GraphiXS is a general framework that can upgrade existing methods, whereas prior works often consider data uncertainty specific to one application scenario [S2].

### Training-View Coverage Representation
A scalar uncertainty feature per Gaussian primitive $k$ representing the number of training views that observe the primitive [S3, unofficial]. Another scalar uncertainty feature per Gaussian primitive $k$ captures how strongly the primitive is covered in at least one training view, based on its contribution factors [S3, unofficial]. The FoV count is $F(k) = |\Omega_k|$, where $\Omega_k$ is the set of training views where the $k$-th Gaussian primitive lies within the viewing cone [S3, unofficial]. The coverage is $V(k) = \max_{v \in \Omega} \text{agg}_{\bar{x} \in v^{(k)}} \alpha_k(\bar{x}) T_k(\bar{x})$, where $v^{(k)}$ denotes the pixels of view $v$ in which the opacity of the $k$-th Gaussian exceeds a small threshold, and agg is an aggregation function [S3, unofficial]. The aggregation function agg can be 'max', 'sum', or 'mean' [S3, unofficial]. Gaussians are considered visible if $\alpha_k(\bar{x}) \ge 1/255$ and $T_k(\bar{x}) \ge 10^{-3}$ [S3, unofficial]. To highlight low-opacity Gaussians that still influence reconstruction quality, the opacity term $\alpha_k(\bar{x})$ can be omitted from the aggregation [S3, unofficial].

### Uncertainty Visualization
Renders the standard deviation $\sigma$ of variational Gaussian features to visualize model uncertainty, with background regions explicitly handled [S4, unofficial]. It sets the background standard deviation to one for empty regions outside reference camera frustums, matching the feature map sampling strategy [S4, unofficial]. It renders darker regions as higher uncertainty; main objects show lower uncertainty than background, with higher uncertainty at edges/fur compared to uniform surfaces [S4, unofficial].

## Background
Early work adapted Fisher Information Matrix (FIM) concepts from neural radiance fields to 3DGS for efficient view selection [S1]. Variational approaches extended Gaussian Mixture Models to 3DGS to enable continual learning and explicit uncertainty modeling [S4, unofficial]. Post-hoc methods like PRIMU addressed the need for uncertainty estimation in existing trained models without retraining [S3, unofficial]. More recently, probabilistic frameworks like GraphiXS have been proposed to handle complex data uncertainties such as camera asynchrony and missing frames in 4DGS [S2].

## Sources
[S1] FreeFix: Boosting 3D Gaussian Splatting via Fine-Tuning-Free Diffusion Models, https://doi.org/10.1109/3dv69130.2026.00109, fetched 2026-10-30
[S2] Graphical X Splatting (GraphiXS): A Graphical Model for 4D Gaussian Splatting under Uncertainty, https://doi.org/10.1145/3799902.3811085, fetched 2026-11-05
[S3] PRIMU: Uncertainty Estimation for Novel Views in Gaussian Splatting from Primitive-Based Representations of Error and Coverage, https://arxiv.org/abs/2508.02443v2, fetched 2026-10-26 (unofficial)
[S4] latentSplat, https://arxiv.org/abs/2403.16292, fetched 2026-10-27 (unofficial)
