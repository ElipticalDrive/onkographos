# Gaussian Mixture Models

Also called: EM for GMM, Gaussian Mixture Model (GMM) Classification, Scalar GMM

## Overview
Gaussian Mixture Models (GMM) are probabilistic statistical methods that model the probability density of volume data (scalar or vectorial) as a weighted sum of multiple Gaussian distributions [S1, unofficial][S2][S3, unofficial]. They classify voxels into distinct material or tissue classes by estimating the likelihood that a voxel's feature vector belongs to each class, enabling segmentation masks [S1, unofficial]. In visualization, GMMs serve as baseline parametric models for uncertainty visualization [S2]. They are also used to estimate probability distributions for compressed attribute values in neural rendering frameworks, adaptively weighting the mixing of distributions for geometry and color [S3, unofficial].

## Shared principles
All methods in this family share the core mechanism of evaluating a classification function $C(\mathbf{x})$ for each sample point $\mathbf{x}$ in the volume to produce optical properties [G].

The fundamental model assumes that the data $\mathbf{x}$ is generated from a mixture of $K$ Gaussian components [G]. The probability density function (PDF) for a voxel $\mathbf{x}$ is given by:
$$ p(\mathbf{x} | \Theta) = \sum_{k=1}^{K} \alpha_k \mathcal{N}(\mathbf{x} | \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) $$
Where:
*   $K$ is the number of classes or components [G].
*   $\alpha_k$ is the mixing coefficient (weight) for class $k$, such that $\sum_{k=1}^{K} \alpha_k = 1$ and $\alpha_k \ge 0$ [G].
*   $\mathcal{N}(\mathbf{x} | \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$ is the multivariate Gaussian density for class $k$ [G].
*   $\boldsymbol{\mu}_k$ is the mean vector of class $k$ [G].
*   $\boldsymbol{\Sigma}_k$ is the covariance matrix of class $k$ [G].

The parameters $\Theta = \{\alpha_k, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k\}_{k=1}^K$ are typically estimated using the Expectation-Maximization (EM) algorithm [S1, unofficial][S2][S3, unofficial]. The EM algorithm iterates between:
1.  **E-step:** Computing the posterior probability (responsibility) $\gamma_{ik}$ that component $k$ generated data point $i$:
    $$ \gamma_{ik} = \frac{\alpha_k \mathcal{N}(\mathbf{x}_i | \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}{\sum_{j=1}^{K} \alpha_j \mathcal{N}(\mathbf{x}_i | \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)} $$
2.  **M-step:** Updating the parameters to maximize the expected log-likelihood:
    $$ \alpha_k^{new} = \frac{1}{N} \sum_{i=1}^{N} \gamma_{ik} $$
    $$ \boldsymbol{\mu}_k^{new} = \frac{\sum_{i=1}^{N} \gamma_{ik} \mathbf{x}_i}{\sum_{i=1}^{N} \gamma_{ik}} $$
    $$ \boldsymbol{\Sigma}_k^{new} = \frac{\sum_{i=1}^{N} \gamma_{ik} (\mathbf{x}_i - \boldsymbol{\mu}_k^{new})(\mathbf{x}_i - \boldsymbol{\mu}_k^{new})^T}{\sum_{i=1}^{N} \gamma_{ik}} $$

## Subtopics

### [Gaussian Sum Transfer Function](1812-gaussian-sum-transfer-function.md)
Maps scalar values to RGBA by summing Gaussian components, offering smooth, differentiable boundaries defined by user control points rather than statistical fitting.

### [Local Data Models for Probabilistic Transfer Function Design](5862-local-data-models-for-probabilistic-transfer-function-design.md)
Fits GMMs to user-selected local subsets of data to avoid overgeneralization, using neighborhood probability gradients to extend classification.

### [Neighborhood Weighted Gaussian Mixture Model](20039-neighborhood-weighted-gaussian-mixture-model.md)
Extends standard GMM to vectorial volumes by weighting class probabilities with spatial neighborhood information to reduce noise sensitivity and boundary misclassification.

### [Splat Regression](20292-splat-regression.md)
Uses heterogeneous, anisotropic "splat" functions (often Gaussian-based) as mixture components for high-accuracy, interpretable regression, optimized via Wasserstein-Fisher-Rao gradient flows.

### [Gabor Fields](22711-gabor-fields.md)
Represents volume density as a mixture of Gaussians (low-pass) and Gabor kernels (high-pass), enabling efficient level-of-detail rendering through kernel pruning and analytical integration.

### Gaussian Mixture Model Visualization
A parametric statistical model for uncertainty visualization using a mixture of Gaussians [S2]. It uses four Gaussians per mixture, consuming memory comparable to quantile interpolation with eight quantiles [S2]. Memory consumption is three times the number of Gaussians in a GMM, storing mean, variance, and weight per Gaussian [S2]. It is used as a baseline parametric model for comparison against nonparametric models, though RMSE is sensitive to parameter choice [S2]. Estimation of parameters such as the number of Gaussians, regularization value, covariance matrix estimation, and number of MC samples can be improved to enhance quality [S2].

### Gaussian Mixture Model (GMM) Probability Estimation for Attributes
A method to estimate the probability distribution of compressed attribute values ($\hat{y}$) using a GMM to adaptively weight mixing of distributions for geometry and color, providing more accurate probability estimation than single distributions [S3, unofficial]. The probability is calculated as:
$$ p(\hat{y}_{i,j}) = \sum_{l \in \{h,s,c\}} \theta_{i,j}^l \left( \Phi\left(\frac{\hat{y}_{i,j} + \exp(\pi_{i,j}^l)}{|\mu_{i,j}^l, \sigma_{i,j}^l|}\right) - \Phi\left(\frac{\hat{y}_{i,j} - \exp(\pi_{i,j}^l)}{|\mu_{i,j}^l, \sigma_{i,j}^l|}\right) \right) $$
$$ \theta_{i,j}^l = \frac{\exp(\pi_{i,j}^l)}{\sum_{v \in \{h,s,c\}} \exp(\pi_{i,j}^v)} $$
Where $l \in \{h, s, c\}$ indexes the three sets of distributions (likely representing different channels or components), and for geometry attributes $f_{geo}$, $l \in \{h, s\}$ [S3, unofficial]. $\mu_{i,j}^l$ and $\sigma_{i,j}^l$ are the mean and standard deviation parameters for the $l$-th Gaussian component at position $(i,j)$ [S3, unofficial].

## Background
Gaussian Mixture Models were originally applied in medical image segmentation, particularly for MRI, to classify tissues based on intensity distributions [S1, unofficial]. The method was extended to vectorial data to incorporate spatial neighborhood information, addressing the limitation that standard GMMs rely solely on intensity distributions and ignore spatial context [S1, unofficial]. In visualization, GMMs serve as baseline parametric models for uncertainty visualization [S2]. They are also used as part of compressed attribute probability estimation in neural rendering frameworks [S3, unofficial].

## Sources
[S1] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
[S2] Direct Volume Rendering with Nonparametric Models of Uncertainty, https://doi.org/10.1109/tvcg.2020.3030394, fetched 2026-10-26
[S3] Fast Feedforward 3D Gaussian Splatting Compression, https://doi.org/10.48550/arxiv.2410.08017, fetched 2026-10-26 (unofficial)
