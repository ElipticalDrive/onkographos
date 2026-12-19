# Pixel-wise Regression Model for Uncertainty

Also called: Meta-regression, Uncertainty prediction

## Overview
This method estimates pixel-wise rendering or depth error for novel views by training a regression model on rendered uncertainty feature maps [S1, unofficial]. It treats uncertainty as a post-hoc prediction task trained on hold-out views, rather than an intrinsic property of the scene representation, allowing for dense uncertainty maps without modifying the primary splatting optimization [S1, unofficial].

## How it works
**Inputs:**
1.  **Uncertainty Feature Maps:** Rendered maps where the standard Gaussian color term is replaced by direction-independent primitive representations (e.g., Field of View count, coverage, or error metrics) [S1, unofficial]. These representations are encoded using spherical harmonics consistent with the color encoding in Gaussian Splatting [S1, unofficial].
2.  **Ground Truth Views:** A small set of hold-out views (typically one per scene for the default method) used for training [S1, unofficial].

**Outputs:**
1.  **Predicted Error Maps:** Dense, pixel-wise estimates of rendering error (e.g., $\ell_1$) or depth error for novel viewpoints [S1, unofficial].

**Data Structures:**
*   **Feature Map:** A 2D tensor per pixel containing the values of the chosen primitive representations (e.g., coverage, error indicators) [S1, unofficial]. For the CNN variant, 13 direction-independent primitive representations from multiple hold-out views are concatenated as input channels [S1, unofficial].
*   **Regressors:** Separate models are trained for rendering error and depth error [S1, unofficial].

**Steps:**
1.  **Render Uncertainty Features:** For each hold-out view, render the chosen uncertainty feature maps by modifying the standard volume rendering equation to output the primitive representation instead of color [S1, unofficial]. Direction-dependent Gaussian primitive features are encoded using a von Mises-Fisher distribution with concentration parameter $\kappa = 8$ and spherical harmonics of degree four [S1, unofficial].
2.  **Compute Target Error:** Calculate the true error for the hold-out views [S1, unofficial]. The rendering error target $\bar{e}$ for a pixel $\bar{x}$ is defined as:
    $$ \bar{e} = \| R(\bar{x}) - \hat{R}(\bar{x}) \|_1 $$
    where $R(\bar{x})$ is the ground-truth value and $\hat{R}(\bar{x})$ is the rendered value [S1, unofficial].
3.  **Train Regressor:** Train the regression model using the rendered feature maps as input and the computed error as the target [S1, unofficial]. The default algorithm is Gradient Boosting Regression, though linear regression is also supported [S1, unofficial]. Training uses one hold-out view per scene [S1, unofficial].
4.  **Predict Uncertainty:** Apply the trained model to feature maps from novel viewpoints or scenes to generate dense uncertainty maps [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_pixel_l1_error(rendered_pixel, gt_pixel):
    """Computes L1 error for a single pixel across all channels."""
    return sum(abs(rendered_pixel[k] - gt_pixel[k]) for k in range(len(rendered_pixel)))

def train_pixelwise_regression(holdout_uncertainty_maps, holdout_rendered_views, holdout_gt_views):
    """
    Trains a regressor to predict rendering/depth error from uncertainty features.
    Args:
        holdout_uncertainty_maps: List of arrays, shape (H, W, C_features).
        holdout_rendered_views: List of arrays, shape (H, W, C_render).
        holdout_gt_views: List of arrays, shape (H, W, C_render).
    Returns:
        trained_regressor: A trained model (gradient boosting or linear regression).
    """
    H, W, C_features = holdout_uncertainty_maps[0].shape
    X_train = []
    y_train = []
    
    for feat_map, rendered_view, gt_view in zip(holdout_uncertainty_maps, holdout_rendered_views, holdout_gt_views):
        for i in range(H):
            for j in range(W):
                X_train.append(feat_map[i][j])
                y_train.append(compute_pixel_l1_error(rendered_view[i][j], gt_view[i][j]))
                
    # Train regressor (default: Gradient Boosting; alternative: Linear Regression)
    # Standard empirical risk minimization is applied to fit the model parameters.
    # The exact training routine is not specified in the sources.
    regressor = None  # Placeholder for trained model
    return regressor

def predict_uncertainty(regressor, novel_view_features):
    """
    Predicts pixel-wise error for a novel view.
    Args:
        regressor: Trained regressor.
        novel_view_features: Rendered uncertainty feature maps for the novel view, shape (H, W, C_features).
    Returns:
        predicted_error_map: Dense uncertainty map, shape (H, W).
    """
    H, W, C = novel_view_features.shape
    flat_feats = [novel_view_features[i][j] for i in range(H) for j in range(W)]
    predicted_errors = regressor.predict(flat_feats)
    predicted_error_map = [[predicted_errors[i * W + j] for j in range(W)] for i in range(H)]
    return predicted_error_map
```

**Parameters:**
*   **Regression Algorithm:** Gradient Boosting (default), Linear Regression [S1, unofficial].
*   **Training Data:** One hold-out view per scene [S1, unofficial].
*   **Primitive Encoding:** von Mises-Fisher distribution with $\kappa = 8$, spherical harmonics degree 4 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Separate regressors must be trained for rendering error and depth error [S1, unofficial].
*   UE evaluations must be performed on views not used for training the splatting or meta-regression models [S1, unofficial].

## Subtopics

### CNN-based Spatial Interaction for Uncertainty Estimation
Replaces pixel-wise gradient boosting with lightweight fully convolutional neural networks (CNNs) to incorporate uncertainty features from neighboring pixels [S1, unofficial].
*   **Definition:** Uses CNNs to predict rendering and depth errors on foreground objects by leveraging spatial context from neighboring pixels [S1, unofficial].
*   **Inputs/Outputs:** Input consists of 13 direction-independent primitive representations from the first three hold-out views of a scene [S1, unofficial]. Output is the predicted rendering and depth errors for the fourth hold-out view [S1, unofficial].
*   **Parameters:** Batch size: 1 [S1, unofficial]. Training iterations: 2000 [S1, unofficial]. Learning rate schedule: decreases from $10^{-3}$ to $10^{-5}$ [S1, unofficial]. Weight decay: $10^{-5}$ [S1, unofficial].
*   **Architecture:** 4 layers [S1, unofficial]. Kernel sizes $(k_1, k_2, k_3, k_4)$ must satisfy $k_i \in \{1, 3, 5\}$ and $k_j + 2 \ge k_i \ge k_j$ for $i < j$ [S1, unofficial]. Channel depths are uniform across layers: $(h, h, h, h)$ where $h \in \{32, 64, 128, 256\}$ [S1, unofficial]. 1×1 kernels reduce the network to pixel-wise fully connected baselines [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Evaluated using Area Under the Sparsification Error (AUSE) and Pearson correlation (Pears.) [S1, unofficial]. AUSE measures the area between filtration curves for mean absolute error (MAE) as high-error or high-uncertainty pixels are removed [S1, unofficial]. Lower AUSE indicates better alignment between uncertainty and error [S1, unofficial].
*   **Strengths:** Produces dense, pixel-wise uncertainty maps without modifying the primary scene optimization. Can leverage spatial context via CNNs [S1, unofficial].
*   **Limitations:** Requires hold-out views for training. Evaluations are restricted to views not used for training the splatting or meta-regression models [S1, unofficial].
*   **When to use:** When post-hoc uncertainty estimation is preferred over probabilistic parameterization, or when spatial context improves uncertainty prediction [S1, unofficial].

## Background
Originated in the PRIMU method for uncertainty estimation in Gaussian Splatting [S1, unofficial]. The approach builds on the idea that primitive-based representations (coverage, error) can serve as effective features for predicting rendering errors in novel views [S1, unofficial].

## Sources
[S1] PRIMU: Uncertainty Estimation for Novel Views in Gaussian Splatting from Primitive-Based Representations of Error and Coverage, https://arxiv.org/abs/2508.02443v2, fetched 2026-10-26 (unofficial)
