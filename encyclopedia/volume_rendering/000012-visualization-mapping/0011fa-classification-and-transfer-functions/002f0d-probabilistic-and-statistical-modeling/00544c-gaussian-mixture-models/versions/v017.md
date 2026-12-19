# Gaussian Mixture Models

Also called: EM for GMM, Gaussian Mixture Model (GMM) Classification, Scalar GMM

## Overview
Gaussian Mixture Models (GMM) classify volume data by modeling the probability distribution of scalar or vectorial voxel values as a weighted sum of multiple Gaussian components [S1, S3, unofficial]. It provides a smooth, probabilistic classification by fitting a parametric mixture to the data distribution, contrasting with hard-boundary methods like [Support Vector Machine (SVM) Classification](6287-support-vector-machine-svm-classification.md) or interactive local selection techniques like [Local Data Models for Probabilistic Transfer Function Design](5862-local-data-models-for-probabilistic-transfer-function-design.md).

## Shared principles

## Subtopics

### [Gaussian Sum Transfer Function](1812-gaussian-sum-transfer-function.md)
The Gaussian Sum Transfer Function maps a scalar volume field value to opacity and color by computing a weighted sum of multiple Gaussian components. It approximates a 1D signal by combining $N$ Gaussian functions, each defined by a mean, variance, and weight. It serves as the default transfer function representation in the yt visualization library.

### [Local Data Models for Probabilistic Transfer Function Design](5862-local-data-models-for-probabilistic-transfer-function-design.md)
Local Data Models for Probabilistic Transfer Function Design is an interactive method for multi-dimensional transfer function design that couples high-dimensional, probabilistic, data-centric segmentation with direct interaction in 3D space. It solves the problem of unintuitive histogram-based selection in high dimensions by allowing users to select data subsets via a spherical tool in the volume, which are then modeled as variable Gaussian Mixture Models (GMMs). Unlike global fitting methods that may overgeneralize or require complex clipping, this approach fits GMMs locally to user-specified subsets, ensuring class membership respects both spatial connectivity and histogram continuity. It builds on [Probabilistic and Statistical Modeling](5932-probabilistic-and-statistical-modeling.md).

### [Neighborhood Weighted Gaussian Mixture Model](20039-neighborhood-weighted-gaussian-mixture-model.md)
The Neighborhood Weighted Gaussian Mixture Model (NW-GMM) is a statistical classification method for vectorial volumes that integrates spatial neighborhood information into the probability estimation of tissue classes to solve noise sensitivity and boundary misclassification. Unlike standard GMM which relies solely on voxel intensity distributions, NW-GMM weights class probabilities by the likelihood of neighboring voxels belonging to the same class, producing more homogeneous regions and reducing partial volume effects. It builds on [Gaussian Mixture Models](15189-gaussian-mixture-models.md) by modifying the Expectation-Maximization (EM) update step to include spatial priors [G].

### [Splat Regression](20292-splat-regression.md)
Splat Regression is a function approximator that represents a target function as a weighted superposition of heterogeneous, anisotropic bump functions called "splats". It solves low-dimensional regression and physics-informed fitting problems by optimizing the parameters of these splats using Wasserstein-Fisher-Rao gradient flows. Unlike standard neural networks that use fixed activation functions, Splat Regression treats the shape, position, and scale of each basis function as learnable parameters on a Bures-Wasserstein manifold, allowing for multi-scale feature adaptation. It significantly outperforms Multilayer Perceptrons (MLP) and Kolmogorov-Arnold Networks (KAN) in terms of parameter efficiency and convergence speed for low-dimensional tasks.

### [Gabor Fields](22711-gabor-fields.md)
Gabor Fields represent volumetric data as a mixture of Gaussian and Gabor kernels, enabling continuous, orientation-selective level-of-detail (LOD) and frequency filtering without re-fitting or extra storage. Unlike Gaussian-based representations that require expensive energy-based optimizations or mipmapping for downsampling, Gabor Fields achieve LOD by simply pruning primitives, preserving smooth transitions and avoiding discontinuities. This method builds on [Gaussian Mixture Models](15189-gaussian-mixture-models.md) by introducing harmonic modulation to enable spectral localization and ray-space masking.

### Gaussian Mixture Model Visualization
A parametric statistical model for uncertainty visualization using a mixture of Gaussians [S2]. It uses four Gaussians per mixture, chosen to consume memory comparable to quantile interpolation with eight quantiles [S2]. Memory consumption is three times the number of Gaussians in a GMM, storing mean, variance, and weight per Gaussian [S2]. It is used as a baseline parametric model for comparison against nonparametric models; RMSE is sensitive to parameter choice [S2]. Estimation of parameters such as number of Gaussians, regularization value, covariance matrix estimation, and number of MC samples can be improved to enhance quality [S2].

### Gaussian Mixture Model (GMM) Probability Estimation for Attributes
A method to estimate the probability distribution of compressed attribute values ($\hat{y}$) using a Gaussian Mixture Model (GMM) to adaptively weight mixing of distributions for geometry and color, providing more accurate probability estimation than single distributions [S3, unofficial]. The probability is calculated as:
$$ p(\hat{y}_{i,j}) = \sum_{l \in \{h,s,c\}} \theta_{i,j}^l \left( \Phi\left(\frac{\hat{y}_{i,j} + \exp(\pi_{i,j}^l)}{|\mu_{i,j}^l, \sigma_{i,j}^l|}\right) - \Phi\left(\frac{\hat{y}_{i,j} - \exp(\pi_{i,j}^l)}{|\mu_{i,j}^l, \sigma_{i,j}^l|}\right) \right) $$
where $\theta_{i,j}^l = \frac{\exp(\pi_{i,j}^l)}{\sum_{v \in \{h,s,c\}} \exp(\pi_{i,j}^v)}$ [S3, unofficial]. The index $l \in \{h, s, c\}$ represents three sets of distributions (e.g., for geometry attributes $f_{geo}$, $l \in \{h, s\}$) [S3, unofficial]. $\mu_{i,j}^l$ and $\sigma_{i,j}^l$ are the mean and standard deviation parameters for the $l$-th Gaussian component at position $(i,j)$ [S3, unofficial].

## Background
The Gaussian Mixture Model (GMM) is a statistical classification method for scalar data where each voxel's value is modeled as a linear combination of $K$ Normal distributions (one per tissue class), with parameters estimated via Expectation Maximization (EM) [S1, unofficial]. It is already used in medical image segmentation, particularly for MRI [S1, unofficial]. The main disadvantage of this method is that it is based only on the distribution of values and does not take into account any spatial information [S1, unofficial]. Spatial information, particularly from the immediate neighborhood of a voxel, is an essential source of information in image or volume processing [S1, unofficial].

In the context of uncertainty visualization, GMMs are used as parametric models where the RMSE is sensitive to the choice of parameter values [S2]. For example, adjusting the Gaussian variance estimated from noise samples can significantly improve classification results [S2]. The study regarding the choice of the noise model in the context of Direct Volume Rendering (DVR) and analytical identification of optimal parameter values for data with arbitrary complexity of noise distributions is nontrivial [S2].

GMMs are also applied in compressed attribute estimation, where they adaptively weight the mixing of distributions for geometry and color to provide more accurate probability estimation than single distributions [S3, unofficial].

## Sources
[S1] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
[S2] Direct Volume Rendering with Nonparametric Models of Uncertainty, https://doi.org/10.1109/tvcg.2020.3030394, fetched 2026-10-26
[S3] Fast Feedforward 3D Gaussian Splatting Compression, https://doi.org/10.48550/arxiv.2410.08017, fetched 2026-10-26 (unofficial)
