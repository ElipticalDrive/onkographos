# Reconstruction Error (RE) Metric
Also called: L2 Reconstruction Error, Mixture Graph Error Measurement, Pixel-wise L2 Error

## Overview
The Reconstruction Error (RE) metric quantifies the pixel-wise discrepancy between a rendered image and a ground truth target image using the L2 norm [S2]. It serves as a primary data fidelity term in differentiable rendering and inverse rendering pipelines to evaluate the accuracy of reconstructed geometry and material properties [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of ground truth images $I^{gt}$ and their corresponding rendered images $I^{rendered}$ [S2].
*   **Output:** A scalar value representing the mean squared error across all pixels [S2].

**Data Structures:**
*   Images are represented as 2D arrays or tensors of pixel values [G].

**Formula:**
The Reconstruction Error is defined as:
$$ RE = \frac{1}{N} \sum_{i=1}^{N} \| I_i^{gt} - I_i^{rendered} \|_2^2 $$
Where:
*   $N$ is the total number of pixels in the image [S2].
*   $I_i^{gt}$ is the ground truth pixel value at index $i$ [S2].
*   $I_i^{rendered}$ is the rendered pixel value at index $i$ [S2].
*   $\| \cdot \|_2^2$ denotes the squared L2 norm (sum of squared differences) for the color vector at pixel $i$ [S2].

**Steps:**
1.  Compute the difference vector $d_i = I_i^{gt} - I_i^{rendered}$ for each pixel $i$ [S2].
2.  Compute the squared Euclidean norm $\| d_i \|_2^2 = \sum_{c=1}^{C} (d_{i,c})^2$, where $C$ is the number of color channels [S2].
3.  Sum the squared norms for all $N$ pixels [S2].
4.  Divide the sum by $N$ to obtain the mean squared error [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_reconstruction_error(ground_truth, rendered):
    """
    Computes the mean squared error between ground truth and rendered images.
    Args:
        ground_truth: 2D array or tensor of pixel values, shape (H, W, C).
        rendered: 2D array or tensor of pixel values, shape (H, W, C).
    Returns:
        float: The mean squared error.
    """
    height, width, channels = ground_truth.shape
    total_pixels = height * width
    total_error = 0.0
    for h in range(height):
        for w in range(width):
            diff = [ground_truth[h][w][c] - rendered[h][w][c] for c in range(channels)]
            total_error += sum(d * d for d in diff)
    return total_error / total_pixels
```

**Parameters:**
*   $N$: Total number of pixels, determined by image resolution [S2].
*   Color channels: Not given in the sources.

**Edge Cases and Pitfalls:**
*   Not given in the sources.

## Subtopics

### Material Property Estimation Accuracy (MPEA) Metric
The Material Property Estimation Accuracy (MPEA) metric is an L2 norm-based metric that evaluates the accuracy of recovered material properties by comparing estimated parameters against known ground truth values [S2]. It is defined as:
$$ MPEA = \frac{1}{M} \sum_{j=1}^{M} \| p_j^{gt} - p_j^{estimated} \|_2^2 $$
Where $p_j^{gt}$ is the ground truth value for material parameter $j$, $p_j^{estimated}$ is the estimated value for material parameter $j$, and $M$ is the total number of material parameters being evaluated [S2]. This metric is used to assess how well the inverse rendering method recovers specific physical properties such as specularity, albedo, or roughness [S2].

### [Error-Capture Energy Fraction (Ecap)](24362-error-capture-energy-fraction-ecap.md)
Error-Capture Energy Fraction (Ecap) is a field-space consistency metric that projects the signed reconstruction error onto the subspace spanned by ensemble deviations to measure the fraction of error energy captured by seed variations. It quantifies the directional alignment of the error with the ensemble deviations, complementing magnitude-based metrics like the parent Reconstruction Error (RE) Metric by evaluating whether ensemble uncertainty structurally explains the reconstruction error.

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of pixels [S2].
*   **Memory Complexity:** $O(N)$ to store intermediate difference arrays, or $O(1)$ if computed in a streaming fashion [G].
*   **Strengths:** Simple to implement, differentiable with respect to scene parameters $\Theta$, and provides a direct measure of reconstruction accuracy [S2].
*   **Limitations:** Does not account for perceptual quality or structural similarity [G]. Sensitive to misalignment of high-frequency details [G].
*   **When to use:** When minimizing pixel-wise differences is the primary goal and ground truth is accurate [S2].
*   **When not to use:** When perceptual quality is prioritized over pixel accuracy, or when ground truth is noisy [G].

## Background
The Reconstruction Error (RE) metric is a standard evaluation tool in differentiable rendering and inverse rendering [S2]. It is based on the Mean Squared Error (MSE) loss, which is a common objective function in optimization problems [S2]. The metric is used to assess technique productivity by quantifying the discrepancy between produced images and ground truth [S2]. It is often used alongside Material Property Estimation Accuracy (MPEA), convergence speed, and gradient noise to provide a comprehensive evaluation of inverse rendering methods [S2].

## Sources
[S1] The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms, https://doi.org/10.1109/tvcg.2020.3030451, fetched 2026-10-26
[S2] Physics Based Differentiable Rendering for Inverse Problems and Beyond, https://doi.org/10.52783/jes.7210, fetched 2026-10-26
