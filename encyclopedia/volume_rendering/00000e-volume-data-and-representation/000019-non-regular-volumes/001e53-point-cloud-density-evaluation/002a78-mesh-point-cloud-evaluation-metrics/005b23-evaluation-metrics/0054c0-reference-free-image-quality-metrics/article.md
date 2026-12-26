# Reference-free Image Quality Metrics

Also called: First evaluation method, Image Entropy, Image Mean, Image Quality Evaluation Metrics, Mean Gradient, Reference-free evaluation indices, Reference-free image quality evaluation

## Overview
Reference-free image quality metrics provide an objective assessment of rendered volume images when a ground-truth reference image is unavailable, a common constraint in scientific visualization where ideal states are unknown [S1, S2]. Unlike [Evaluation Metrics](9899-evaluation-metrics.md) which rely on pixel-wise comparison with a reference, this method evaluates quality based on intrinsic statistical properties of the image itself, specifically focusing on chaos, clarity, and contrast [S1, S2].

## How it works
The method computes four distinct indices from the rendered image to quantify different aspects of visual quality: Image Entropy ($H$), Mean Gradient ($G$), Image Mean ($U$), and Standard Deviation ($Std$) [S1, S2].

**Inputs and Outputs:**
*   **Input:** A rendered 2D image $I$ of dimensions $m \times n$ pixels, where each pixel $I(i,j)$ has a gray value (or intensity) [S2].
*   **Output:** Four scalar values: $H, G, U, Std$ [S1, S2].

**Data Structures:**
*   The image is treated as a 2D array or grid of pixel values [S2].
*   For entropy calculation, a histogram of gray levels is required [S2].
*   Let $L$ be the maximum gray level of the image [S2].
*   Let $H_r$ be the count of pixels where gray level $r$ appears, where $r \in [0, L-1]$ [S2].

**Formulas:**
1.  **Image Mean ($U$):** The average pixel intensity [S2].
    $$ U = \frac{1}{m \times n} \sum_{i=1}^{m} \sum_{j=1}^{n} I(i,j) $$
2.  **Standard Deviation ($Std$):** The dispersion of pixel values around the mean [S2].
    $$ Std = \sqrt{ \frac{1}{m \times n} \sum_{i=1}^{m} \sum_{j=1}^{n} (I(i,j) - U)^2 } $$
3.  **Image Entropy ($H$):** Reflects the degree of "chaos" or randomness in pixel position and gray level distribution [S1, S2].
    $$ H = - \sum_{r=0}^{L-1} \frac{H_r}{m \times n} \log \left( \frac{H_r}{m \times n} \right) $$
4.  **Mean Gradient ($G$):** Reflects the rate of contrast change of tiny details, characterizing microstructure clarity [S1, S2]. It uses first-order gradients in the x and y directions ($\Delta I_x, \Delta I_y$) [S2].
    $$ G = \frac{1}{(m-1)(n-1)} \sum_{i=1}^{m-1} \sum_{j=1}^{n-1} \sqrt{ (\Delta I_x)^2 + (\Delta I_y)^2 } $$

**Parameters:**
*   $m, n$: Width and height of the image in pixels [S2].
*   $L$: Maximum gray level of the image [S2].
*   $H_r$: Number of pixels where gray level $r$ appears [S2].
*   $I(i,j)$: Pixel gray value at position $(i,j)$ [S2].
*   $\Delta I_x, \Delta I_y$: First-order gradients in x and y directions [S2].

**Interpretation and Edge Cases:**
*   **General Interpretation:** In general content-richness evaluation, larger $U$ and $Std$ indicate better quality (more information/variation) [S1]. Larger $H$ indicates more complexity/chaos, and larger $G$ indicates sharper details [S1, S2].
*   **Context-Specific Interpretation:** For specific applications like explosion field visualization, the goal is to eliminate visual occlusion and make specific phenomena (shock waves, jets) visible [S1]. In this context, smaller $U$ and $Std$ are preferred as they indicate reduced background chaos and occlusion [S1].
*   **Gradient Calculation:** The source defines $\Delta I_x$ and $\Delta I_y$ as first-order gradients but does not specify the finite difference scheme [S2]. Implementers typically use a forward difference scheme ($\Delta I_x = I(i+1,j) - I(i,j)$) as a standard default [G].
*   **Logarithm Base:** The source uses $\log$ without specifying the base [S2]. In information theory, base 2 is standard for bits, but natural log ($\ln$) is also common; the relative ordering of images remains invariant to the base [G].
*   **Zero Probability Handling:** When $H_r = 0$, the term $0 \log 0$ is mathematically defined as 0 [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_reference_free_metrics(image: list[list[float]]) -> dict:
    """
    Calculates Image Entropy (H), Mean Gradient (G), Image Mean (U), 
    and Standard Deviation (Std) for a 2D image.
    
    Args:
        image: A 2D list/array of pixel intensities. Dimensions m x n.
        
    Returns:
        A dictionary containing H, G, U, Std.
    """
    m = len(image)
    n = len(image[0])
    total_pixels = m * n
    
    # 1. Calculate Image Mean (U)
    u = sum(image[i][j] for i in range(m) for j in range(n)) / total_pixels
    
    # 2. Calculate Standard Deviation (Std)
    std = math.sqrt(sum((image[i][j] - u) ** 2 for i in range(m) for j in range(n)) / total_pixels)
    
    # 3. Calculate Image Entropy (H)
    # Determine range for L. For continuous floats, binning is required [G].
    # We assume discrete integer levels mapped to 0..L-1 as per source [S2].
    min_val = min(min(row) for row in image)
    max_val = max(max(row) for row in image)
    L = int(max_val - min_val) + 1 if max_val != min_val else 1
    histogram = [0] * L
    
    for i in range(m):
        for j in range(n):
            idx = int(round(image[i][j] - min_val))
            if 0 <= idx < L:
                histogram[idx] += 1
                
    h = 0.0
    for r in range(L):
        if histogram[r] > 0:
            p = histogram[r] / total_pixels
            h -= p * math.log(p)  # Natural log used as base is unspecified [G]
            
    # 4. Calculate Mean Gradient (G)
    # Forward difference scheme used as standard default [G]
    grad_sum = 0.0
    for i in range(m - 1):
        for j in range(n - 1):
            dx = image[i + 1][j] - image[i][j]
            dy = image[i][j + 1] - image[i][j]
            grad_sum += math.sqrt(dx ** 2 + dy ** 2)
            
    g = grad_sum / ((m - 1) * (n - 1)) if (m - 1) * (n - 1) > 0 else 0.0
    
    return {"H": h, "G": g, "U": u, "Std": std}
```

## Subtopics

### [Equivalent Number of Look (ENL)](15732-equivalent-number-of-look-enl.md)
Equivalent Number of Look (ENL) is a reference-free metric that quantifies the smoothness of homogeneous regions in a reconstructed image, primarily used to evaluate the denoising quality of volume reconstruction filters. It distinguishes itself from contrast-based metrics like CNR by focusing exclusively on noise variance in uniform areas rather than feature-background differentiation.

### [Multi-Scale Entropy for View Quality](17037-multi-scale-entropy-for-view-quality.md)
Multi-Scale Entropy for View Quality is a reference-free metric that quantifies the visual information content of a rendered volume image by analyzing the Shannon entropy of wavelet coefficients across multiple resolution levels. It distinguishes itself from standard histogram-based entropy by capturing spatial correlations and structural details, making it more sensitive to the quality of volume rendering viewpoints.

### Contrast-based Quality Metric
A method to evaluate image quality for radial graph layout using contrast, defined as the standard deviation of pixel intensities [S3]. It calculates the mean pixel intensity $\mu$ for the image $\Omega$, then calculates the standard deviation $\sigma$ of pixel intensities $v(i)$ around $\mu$ [S3]. The formula is $\sigma = \sqrt{ \frac{1}{|\Omega|} \sum_{i \in \Omega} (v(i) - \mu)^2 }$, where $\sigma$ is the standard deviation (contrast), $\Omega$ is the image, $v(i)$ is the intensity of pixel $i$, and $\mu$ is the mean value of all pixels in the image [S3]. This metric indicates the variation of pixel values; a homogeneous image results in low standard deviation, while higher contrast indicates better perception of features and details [S3].

## Operating characteristics
*   **Time Complexity:** $O(m \times n)$ for all four metrics, as each requires a single pass (or two passes for mean/variance) over the image pixels [S2].
*   **Strengths:** Does not require a ground-truth reference image, making it suitable for real-world scientific data where ideal states are unknown [S1, S2]. It provides objective, quantitative feedback on visual properties like clarity (Gradient) and chaos (Entropy) [S1].
*   **Limitations:** Interpretation is context-dependent. For example, while high entropy is generally "rich," in occlusion-heavy scenes (like explosion fields), lower mean and standard deviation are preferred [S1]. It does not account for perceptual factors like color harmony or specific feature recognition beyond statistical distribution [S1, S3].
*   **When to use:** When evaluating the effectiveness of rendering filters (e.g., denoising) or visualization parameters in the absence of ground truth [S1, S3].
*   **When not to use:** When a ground-truth reference is available and perceptual accuracy against that truth is the primary goal (use PSNR/SSIM instead) [S1, S2].

## Background
The reference-free method, also known as the "first evaluation method," originated in the context of evaluating volume rendering for explosion field data, where obtaining an ideal reference image is difficult [S1, S2]. It was widely adopted in this domain because it is completely detached from the dependence on an ideal reference image [S1, S2]. The method is based on image statistical properties and typically includes four indices: Image Entropy ($H$), Mean Gradient ($G$), Image Mean ($U$), and Standard Deviation ($Std$) [S1, S2]. It has been used to quantify improvements in rendering techniques, such as reducing visual occlusion in shock wave visualization [S1].

## Sources
[S1] A volume rendering visualization method oriented to explosion field features, https://doi.org/10.1063/5.0226283, fetched 2026-10-26
[S2] A Volume Rendering Visualization Method Oriented to Explosion Field ..., https://www.researchsquare.com/article/rs-4492344/v1, fetched 2026-10-29
[S3] Palette-Style Volume Visualization, https://doi.org/10.2312/vg/vg07/033-040, fetched 2026-10-26
