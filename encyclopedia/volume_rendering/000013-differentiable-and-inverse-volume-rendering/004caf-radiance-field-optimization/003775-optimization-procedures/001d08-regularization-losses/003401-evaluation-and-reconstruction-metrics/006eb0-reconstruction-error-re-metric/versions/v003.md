# Reconstruction Error (RE) Metric
Also called: L2 Reconstruction Error, Mixture Graph Error Measurement, Pixel-wise L2 Error

## Overview
The Reconstruction Error (RE) metric quantifies the pixel-wise discrepancy between a rendered image and a ground truth target image using the L2 norm [S2]. It serves as an indicator of geometry and material reconstruction accuracy in differentiable rendering pipelines [S2]. A related variant, the Mixture Graph Error Measurement, quantifies error as the maximum L1 distance between an original histogram and its reconstruction [S1].

## How it works
**Inputs and Outputs:**
- **Input:** Rendered image $I^{rendered}$ and ground truth image $I^{gt}$ of identical dimensions [G].
- **Output:** Scalar mean squared error [S2].

**Data Structures:**
- Images are represented as 2D arrays or tensors of pixel values [G]. Each pixel $i$ contains $C$ color channels [G].

**Numbered Steps:**
1. Flatten both input images into lists of pixel vectors [G].
2. Initialize a cumulative error accumulator to zero [G].
3. Iterate over each pixel index $i$ from $0$ to $N-1$ [G].
4. Compute the element-wise difference between the rendered and ground truth pixel vectors [G].
5. Compute the squared L2 norm of the difference vector [G].
6. Add the squared norm to the accumulator [G].
7. Divide the accumulator by the total pixel count $N$ and return the result [G].

**Formula:**
The Reconstruction Error is calculated as [S2]:
$$RE = \frac{1}{N} \sum_{i=1}^{N} \| I_i^{gt} - I_i^{rendered} \|_2^2$$

Where:
- $N$ is the total number of pixels in the image [S2].
- $I_i^{gt}$ is the ground truth image pixel value at index $i$ [S2].
- $I_i^{rendered}$ is the rendered image pixel value at index $i$ [S2].
- $\| \cdot \|_2$ denotes the L2 norm of the color vector at pixel $i$ [G]. For a pixel with $C$ channels, $\| \mathbf{v} \|_2^2 = \sum_{c=1}^{C} v_c^2$ [G].

**Parameters:**
- $N$: Total pixel count. Not given in the sources.

**Edge Cases and Pitfalls:**
- Not given in the sources.

## Subtopics

### Material Property Estimation Accuracy (MPEA) Metric
An L2 norm-based metric evaluating the accuracy of recovered material properties (e.g., specularity, albedo, roughness) by comparing estimated parameters against known ground truth values [S2]. It is chosen when the optimization goal includes recovering physical material parameters rather than just geometry or color [S2].
**Formula:**
$$MPEA = \frac{1}{M} \sum_{j=1}^{M} \| p_j^{gt} - p_j^{estimated} \|_2^2$$
Where $p_j^{gt}$ is the ground truth value for material parameter $j$ [S2], $p_j^{estimated}$ is the estimated value for material parameter $j$ [S2], and $M$ is the total number of material parameters being evaluated [S2].

## Operating characteristics
**Time and Memory Complexity:**
- Time complexity is $O(N)$, where $N$ is the number of pixels, requiring a single pass over all pixel values [G].
- Memory complexity is $O(1)$ auxiliary space if computed incrementally, or $O(N)$ if storing intermediate differences [G].

**Measured Performance:**
- Not given in the sources.

**Strengths and Limitations:**
- Strengths include simplicity of implementation and direct differentiability with respect to rendered pixels, making it suitable as a loss function in differentiable rendering [G].
- Limitations include insensitivity to perceptual quality and structural similarity, and sensitivity to absolute pixel value scales [G].

**When to use it and when not:**
- Not given in the sources.

## Background
The metric is used in physics-based differentiable rendering for inverse problems to assess the productivity of techniques by quantifying the discrepancy between produced and ground truth images [S2]. It is applied to evaluate optimization performance and reconstruction accuracy on artificial and real-world datasets [S2].

## Sources
[S1] The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms, https://doi.org/10.1109/tvcg.2020.3030451, fetched 2026-10-26
[S2] Physics Based Differentiable Rendering for Inverse Problems and Beyond, https://doi.org/10.52783/jes.7210, fetched 2026-10-26
