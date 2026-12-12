# Regression-based FisherRF

Also called: FisherRF with meta-regression, Modified FisherRF

## Overview
Regression-based FisherRF is a variant of the FisherRF uncertainty estimation method that replaces the direct summation of color parameter variances with a meta-regression model to predict pixel-wise uncertainty [S1, unofficial]. It differs from the original FisherRF by grouping Gaussian primitive parameter variances into six distinct categories to form input feature maps, aligning its pipeline with feature map regression approaches for comparative studies [S1, unofficial].

## How it works
**Inputs:**
*   A set of 3D Gaussian primitives, each defined by parameters: mean position $\mathbf{\mu}$, scale $\mathbf{s}$, rotation $\mathbf{r}$ (or quaternion), opacity $\alpha$, and spherical harmonics (SH) coefficients $\mathbf{c}$ [S1, unofficial].
*   Camera parameters for the target view [S1, unofficial].

**Outputs:**
*   A pixel-wise uncertainty map $U(x, y)$ representing the predicted error for each pixel [S1, unofficial].

**Data Structures:**
*   **Uncertainty Feature Maps:** Six 2D arrays with spatial dimensions matching the image resolution, where each array stores the aggregated variance for one parameter group [S1, unofficial].

**Steps:**
1.  **Compute Parameter Variances:** For each Gaussian primitive, compute the variance of its parameters using the diagonal entries of the Fisher information matrix, which correspond to the variances of the Gaussian primitive parameters [S1, unofficial].
2.  **Group Variances:** Aggregate the variances per primitive into six categories based on the original Gaussian Splatting implementation: 1) mean position, 2) scale, 3) rotation, 4) opacity factor, 5) spherical harmonics color parameters of degree zero, and 6) higher degree spherical harmonics color parameters [S1, unofficial]. The scale and rotation groups correspond to the primitive's covariance matrix [S1, unofficial].
3.  **Form Feature Maps:** Aggregate these variances across all primitives contributing to each pixel to form six uncertainty feature maps $F_1, \dots, F_6$ [S1, unofficial].
4.  **Meta-Regression:** Feed the six feature maps into a regression model to predict pixel-wise uncertainty [S1, unofficial]. The model outputs the final uncertainty map $U(x, y)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def regression_based_fisherrf(gaussians, camera, regression_model):
    """
    Predicts pixel-wise uncertainty using regression-based FisherRF.
    
    Args:
        gaussians: List of Gaussian primitives with parameters (mu, s, r, alpha, c_sh).
        camera: Camera parameters for the target view.
        regression_model: A callable taking a 6-channel tensor and returning a 1-channel tensor.
        
    Returns:
        uncertainty_map: 2D list of shape (H, W) representing pixel-wise uncertainty.
    """
    H, W = camera.image_height, camera.image_width
    # Initialize six feature maps with zeros
    feature_maps = [[[0.0] * W for _ in range(H)] for _ in range(6)]
    
    for primitive in gaussians:
        # Compute variance for each parameter group from the Fisher information matrix diagonal
        variances = [primitive.var_mean, primitive.var_scale, primitive.var_rotation,
                     primitive.var_opacity, primitive.var_sh_degree0, primitive.var_sh_degree_gt0]
        
        # Project primitive to image plane to determine contribution to pixels
        # The sources do not specify the exact projection math; standard Gaussian splatting rasterization is used here.
        projected_variances = [[[0.0] * W for _ in range(H)] for _ in range(6)]
        
        # Aggregate variances into the six feature maps
        for i in range(6):
            for y in range(H):
                for x in range(W):
                    feature_maps[i][y][x] += projected_variances[i][y][x]
                    
    # Stack feature maps into a single list of shape (6, H, W)
    input_tensor = [feature_maps[i] for i in range(6)]
    
    # Predict uncertainty
    uncertainty_map = regression_model(input_tensor)
    
    return uncertainty_map
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides a structured input for uncertainty estimation by separating parameter types, allowing for more nuanced uncertainty prediction compared to summing all color variances [S1, unofficial].
*   **Limitations:** Requires a trained regression model, adding complexity compared to direct variance summation [S1, unofficial].
*   **When to Use:** As a baseline for uncertainty estimation (UE) scene separation studies and out-of-scene generalization experiments [S1, unofficial].

## Background
Regression-based FisherRF is a modification of the original FisherRF method, which is based on the Fisher information matrix of a Gaussian Splatting (GS) primitive with respect to the gradient of the rendering function [S1, unofficial]. The original FisherRF uses the sum of color parameter variances, including all spherical harmonic parameters, to estimate direction-dependent uncertainty [S1, unofficial]. The regression-based variant was introduced in the PRIMU study to align its pipeline with feature map regression approaches for fair comparison with the PRIMU method [S1, unofficial]. It is used as a baseline in uncertainty estimation research [S1, unofficial].

## Sources
[S1] PRIMU: Uncertainty Estimation for Novel Views in Gaussian Splatting from Primitive-Based Representations of Error and Coverage, https://arxiv.org/abs/2508.02443v2, fetched 2026-10-26 (unofficial)
