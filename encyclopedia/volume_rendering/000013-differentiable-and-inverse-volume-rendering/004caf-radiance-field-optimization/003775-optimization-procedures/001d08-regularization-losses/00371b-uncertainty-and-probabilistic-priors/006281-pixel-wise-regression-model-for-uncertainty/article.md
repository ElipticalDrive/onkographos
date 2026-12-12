# Pixel-wise Regression Model for Uncertainty

Also called: Meta-regression, Uncertainty prediction

## Overview
This method estimates pixel-wise rendering or depth error for novel views by training a regression model on rendered uncertainty feature maps [S1, unofficial]. It differs from direct probabilistic parameterization (e.g., [Beta Distribution Prior on Exit Opacity](2274-beta-distribution-prior-on-exit-opacity.md)) by treating uncertainty as a post-hoc prediction task rather than an intrinsic property of the scene representation. It builds on [Uncertainty and Probabilistic Priors](7917-uncertainty-and-probabilistic-priors.md) by using the probabilistic primitives to generate input features for a supervised learner.

## How it works
**Inputs:**
1.  **Uncertainty Feature Maps:** Rendered maps where the standard Gaussian color term is replaced by specific Gaussian primitive representations (e.g., Field of View count, coverage, or error metrics) [S1, unofficial].
2.  **Ground Truth Views:** A small set of hold-out views (typically one per scene) with known ground-truth images or depth maps [S1, unofficial].

**Outputs:**
1.  **Predicted Error Maps:** Dense, pixel-wise estimates of rendering error ($\bar{e}$) or depth error for novel viewpoints [S1, unofficial].

**Data Structures:**
*   **Feature Maps:** 2D arrays corresponding to image resolution. Each pixel contains values derived from the Gaussian splatting primitives (e.g., spherical harmonics coefficients for direction-dependent features, or scalar coverage metrics) [S1, unofficial].
*   **Regression Model:** A gradient boosting regressor (default) or linear regressor [S1, unofficial]. For the CNN variant, a 4-layer fully convolutional network with uniform channel depth $h \in \{32, 64, 128, 256\}$ and kernel sizes $k_i \in \{1, 3, 5\}$ satisfying $k_j + 2 \ge k_i \ge k_j$ for $i < j$ [S1, unofficial].

**Steps:**
1.  **Render Feature Maps:** For each hold-out view, render the chosen uncertainty feature maps. This involves replacing the Gaussian color term in the standard rendering equation with the respective Gaussian primitive representation (e.g., using von Mises-Fisher distribution with $\kappa=8$ and spherical harmonics of degree four for direction-dependent features) [S1, unofficial].
2.  **Compute Target Error:** Calculate the true error for the hold-out view. For rendering, the target is the $\ell_1$ error:
    $$ \bar{e} = \| R(\bar{x}) - \hat{R}(\bar{x}) \|_1 $$
    where $R(\bar{x})$ is the ground-truth value and $\hat{R}(\bar{x})$ is the rendered value for pixel $\bar{x}$ [S1, unofficial].
3.  **Train Regressor:** Train a separate regressor for rendering error and another for depth error using the feature maps as input and the true error as the target [S1, unofficial].
    *   *Gradient Boosting:* Trained on one hold-out view per scene [S1, unofficial].
    *   *CNN Variant:* Trained on 13 direction-independent primitive representations from the first three hold-out views to predict error on the fourth view. Batch size 1, 2000 iterations, learning rate decay from $10^{-3}$ to $10^{-5}$, weight decay $10^{-5}$ [S1, unofficial].
4.  **Predict Uncertainty:** Apply the trained model to feature maps rendered from novel viewpoints or scenes to produce dense uncertainty maps [S1, unofficial].

**Parameters:**
*   **Regression Algorithm:** Gradient boosting (default), linear regression (tested) [S1, unofficial].
*   **Training Data:** One hold-out view per scene for gradient boosting; three hold-out views for training, one for testing in CNN variant [S1, unofficial].
*   **CNN Hyperparameters:** Batch size 1, 2000 iterations, LR schedule $10^{-3} \to 10^{-5}$, weight decay $10^{-5}$ [S1, unofficial].

**Pitfalls:**
*   Separate regressors must be trained for rendering error and depth error; they are not shared [S1, unofficial].
*   UE evaluations must be performed on views not used for training the splatting or meta-regression models to avoid data leakage [S1, unofficial].

## Subtopics

### CNN-based Spatial Interaction for Uncertainty Estimation
Replaces pixel-wise gradient boosting with lightweight fully convolutional neural networks (CNNs) to incorporate uncertainty features from neighboring pixels [S1, unofficial]. It uses 13 direction-independent primitive representations from the first three hold-out views to predict rendering and depth errors on foreground objects for the fourth hold-out view [S1, unofficial]. It is chosen when spatial context improves uncertainty estimation over pixel-wise methods [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the regressor. Gradient boosting is fast to train on small datasets (one view) but requires inference time per pixel. CNNs require more training time (2000 iterations) but offer dense prediction [S1, unofficial].
*   **Memory Complexity:** Low for gradient boosting (stores tree structures). Higher for CNNs (stores weights for 4 layers with up to 256 channels) [S1, unofficial].
*   **Performance:** Evaluated using Area Under the Sparsification Error (AUSE) and Pearson correlation (Pears.) [S1, unofficial]. Lower AUSE and higher Pears. indicate better alignment between uncertainty and error [S1, unofficial].
*   **Strengths:** Decouples uncertainty estimation from scene optimization; works on existing Gaussian Splatting models without modifying the training loop [S1, unofficial].
*   **Limitations:** Requires hold-out views for training; performance depends on the quality of the rendered feature maps [S1, unofficial].

## Background
Originated in PRIMU (Primitive-based Uncertainty Meta-regression for Uncertainty estimation) [S1, unofficial]. It addresses the need for reliable uncertainty quantification in novel view synthesis, particularly for Gaussian Splatting, where traditional methods lack calibrated uncertainty estimates [S1, unofficial].

## Sources
[S1] PRIMU: Uncertainty Estimation for Novel Views in Gaussian Splatting from Primitive-Based Representations of Error and Coverage, https://arxiv.org/abs/2508.02443v2, fetched 2026-10-26 (unofficial)
