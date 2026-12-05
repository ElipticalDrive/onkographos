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
*   **Gaussian Primitive Parameters:** Stored per primitive. The covariance matrix $\Sigma$ is derived from scale and rotation [S1, unofficial].
*   **Uncertainty Feature Maps:** Six 2D feature maps, one for each parameter group, with spatial dimensions matching the image resolution [S1, unofficial].

**Steps:**
1.  **Compute Parameter Variances:** For each Gaussian primitive, compute the variance of its parameters. The original FisherRF uses the diagonal entries of the Fisher Information Matrix, which correspond to the variances of the Gaussian primitive parameters [S1, unofficial].
2.  **Group Variances:** Aggregate the variances per primitive into six categories based on the original Gaussian Splatting implementation [14]:
    1.  Mean position variance [S1, unofficial].
    2.  Scale variance [S1, unofficial].
    3.  Rotation variance [S1, unofficial].
    4.  Opacity factor variance [S1, unofficial].
    5.  Spherical harmonics color parameters of degree zero ($c_0$) variance [S1, unofficial].
    6.  Higher degree spherical harmonics color parameters ($c_{k>0}$) variance [S1, unofficial].
    *   Note: The scale and rotation groups correspond to the primitive's covariance matrix [S1, unofficial].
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
        regression_model: A neural network or regression function taking 6 input channels.
        
    Returns:
        uncertainty_map: 2D array of shape (H, W) representing pixel-wise uncertainty.
    """
    # Step 1 & 2: Compute variances and group them
    # Initialize six feature maps with zeros
    H, W = camera.image_height, camera.image_width
    feature_maps = [torch.zeros((H, W)) for _ in range(6)]
    
    # Group indices: 0:mean, 1:scale, 2:rotation, 3:opacity, 4:SH_degree_0, 5:SH_degree_>0
    group_indices = [0, 1, 2, 3, 4, 5]
    
    for primitive in gaussians:
        # Compute variance for each parameter group
        # Note: In practice, these variances are derived from the Fisher Information Matrix
        # or optimization state. Here we assume a function `get_variances` exists.
        variances = get_variances(primitive)
        
        # Project primitive to image plane to determine contribution to pixels
        # This step involves rasterization or splatting logic to map 3D variances to 2D feature maps
        projected_variances = project_to_image(variances, primitive, camera)
        
        # Aggregate variances into the six feature maps
        for i, group in enumerate(group_indices):
            feature_maps[i] += projected_variances[group]
            
    # Step 3 & 4: Feed feature maps into regression model
    # Stack feature maps into a single tensor of shape (6, H, W)
    input_tensor = torch.stack(feature_maps, dim=0)
    
    # Predict uncertainty
    uncertainty_map = regression_model(input_tensor)
    
    return uncertainty_map
```

**Edge Cases and Pitfalls:**
*   **Precision:** Variance values may be small; ensure numerical stability in the regression model input [S1, unofficial].
*   **Boundaries:** Handle primitives that do not project to any pixel (ignore or handle gracefully) [S1, unofficial].
*   **Degenerate Input:** If a primitive has zero variance in a group, the corresponding feature map value for that pixel will be zero [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of Gaussian primitives $N$, image resolution $H \times W$, and the complexity of the regression model. The variance computation and aggregation are $O(N)$, while the regression is $O(H \times W)$ [S1, unofficial].
*   **Memory Complexity:** $O(N + H \times W)$ for storing primitive parameters and feature maps [S1, unofficial].
*   **Strengths:** Provides a structured input for uncertainty estimation by separating parameter types, allowing for more nuanced uncertainty prediction compared to summing all color variances [S1, unofficial].
*   **Limitations:** Requires a trained regression model, adding complexity compared to direct variance summation [S1, unofficial].
*   **When to Use:** As a baseline for uncertainty estimation (UE) scene separation studies and out-of-scene generalization experiments [S1, unofficial].

## Background
Regression-based FisherRF is a modification of the original FisherRF method, which is based on the Fisher information matrix of a Gaussian Splatting (GS) primitive with respect to the gradient of the rendering function [S1, unofficial]. The original FisherRF uses the sum of color parameter variances, including all spherical harmonic parameters, to estimate direction-dependent uncertainty [S1, unofficial]. The regression-based variant was introduced in the PRIMU study to align its pipeline with feature map regression approaches for fair comparison with the PRIMU method [S1, unofficial]. It is used as a baseline in uncertainty estimation research [S1, unofficial].

## Sources
[S1] PRIMU: Uncertainty Estimation for Novel Views in Gaussian Splatting from Primitive-Based Representations of Error and Coverage, https://arxiv.org/abs/2508.02443v2, fetched 2026-10-26 (unofficial)
