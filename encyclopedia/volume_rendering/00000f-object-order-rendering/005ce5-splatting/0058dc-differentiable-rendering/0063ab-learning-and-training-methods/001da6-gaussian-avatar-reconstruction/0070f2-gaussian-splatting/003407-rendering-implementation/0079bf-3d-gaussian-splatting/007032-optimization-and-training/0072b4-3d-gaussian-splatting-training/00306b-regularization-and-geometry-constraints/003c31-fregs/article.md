# FreGS

Also called: Frequency-aware regularization for 3DGS, Progressive frequency regularization

## Overview
FreGS addresses over-reconstruction and high-frequency artifacts in 3D Gaussian Splatting by applying progressive frequency regularization to the Gaussian primitives [S1, unofficial][S2]. Unlike sibling methods that focus on pixel-level gradients or geometric depth consistency, FreGS operates in the frequency domain to suppress noise and prevent the model from fitting high-frequency training data noise [S1, unofficial][S2]. It builds on [Regularization and Geometry Constraints](6269-regularization-and-geometry-constraints.md) by defining a regularization term based on spectral discrepancies [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current set of 3D Gaussians (position, covariance, opacity, color), camera parameters, training images, and ground truth counterparts [G].
*   **Outputs:** Updated Gaussian parameters with reduced high-frequency artifacts [G].

**Data Structures:**
*   Standard 3DGS Gaussian attributes: mean $\mu$, covariance $\Sigma$, opacity $\alpha$, spherical harmonics coefficients $c$ [G].
*   Rendered image $I_{\text{render}}$ and Ground Truth image $I_{\text{gt}}$ [G].

**Method Steps:**
1.  **Render:** Compute the rendered image $I_{\text{render}}$ from the current Gaussian set using standard differentiable rasterization [G].
2.  **Frequency Transform:** Compute frequency-domain representations of $I_{\text{render}}$ and $I_{\text{gt}}$ using a discrete Fourier transform or wavelet transform [G].
3.  **Compute Frequency Discrepancy:** Calculate the discrepancy between the frequency-domain representations to quantify over-reconstruction [S2].
4.  **Progressive Application:** Apply the regularization progressively during training, typically by expanding the considered frequency band or adjusting the regularization schedule as training progresses [S1, unofficial].
5.  **Loss Combination:** Combine with the standard photometric loss (L1 + SSIM) as per the parent framework:
    $$ \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{photo}} + \lambda \mathcal{L}_{\text{reg}} $$
    where $\lambda$ is the regularization weight [G].
6.  **Backpropagation:** Compute gradients with respect to Gaussian parameters and update them via gradient descent [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode not provided in the sources.
```

**Parameters:**
*   $\lambda$: Regularization weight. Not given in the sources.
*   Frequency band cutoff: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Over-smoothing:** Excessive regularization may remove fine details [G].
*   **Precision:** Frequency domain operations require careful handling of numerical precision to avoid artifacts in the gradient computation [G].

## Subtopics

### Frequency Regularization
Uses spectral analysis to constrain optimization [G]. Sets itself apart by operating directly in the frequency domain rather than pixel or spatial space [G]. Choose when high-frequency noise dominates training errors [G]. [Link](6130-frequency-regularization.md)

### Smoothed 2D Supervision
Applies spatial smoothing to 2D supervision signals [G]. Sets itself apart by avoiding explicit frequency transforms [G]. Choose when frequency domain operations are too costly or unstable [G]. [Link](7213-smoothed-2d-supervision.md)

### 3D Half-Gaussian Splatting Covariance Transformation and Regularization
Regularizes covariance matrices directly in 3D space [G]. Sets itself apart by constraining shape parameters rather than image residuals [G]. Choose when geometric consistency of primitives is the primary failure mode [G]. [Link](9150-3d-half-gaussian-splatting-covariance-transformation-and-reg.md)

### Hard and Soft Depth Regularization
Enforces geometric constraints using depth maps [G]. Sets itself apart by leveraging explicit depth supervision [G]. Choose when depth consistency is critical or multi-view geometry is sparse [G]. [Link](9178-hard-and-soft-depth-regularization.md)

### Cross-scale geometric adaptation
Adapts regularization strength across different geometric scales [G]. Sets itself apart by handling multi-scale structural errors [G]. Choose when artifacts appear at varying spatial frequencies [G]. [Link](10796-cross-scale-geometric-adaptation.md)

### Geometry Regularization
Applies general geometric constraints to the reconstruction [G]. Sets itself apart by using broad structural priors [G]. Choose when specific frequency or depth cues are unavailable [G]. [Link](14222-geometry-regularization.md)

## Operating characteristics
*   **Time Complexity:** Adds overhead for frequency domain calculations per iteration. Not given in the sources.
*   **Memory Complexity:** Requires storing frequency spectra. Not given in the sources.
*   **Strengths:** Effectively reduces high-frequency artifacts and over-reconstruction [S1, unofficial][S2].
*   **Limitations:** May require careful tuning of the progressive schedule and regularization weight. Not given in the sources.
*   **When to use:** When training results in noisy, over-fitted reconstructions with high-frequency artifacts [G].
*   **When not to use:** When fine high-frequency details are critical and the model is under-fitting [G].

## Background
FreGS was introduced to address the issue of over-reconstruction in 3D Gaussian Splatting [S2]. It applies progressive frequency regularization to primitives to prevent overfitting and high-frequency artifacts during training [S1, unofficial]. The method focuses on the frequency domain to regularize discrepancies between rendered and ground truth images [S2].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
