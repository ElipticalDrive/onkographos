# FreGS

Also called: Frequency-aware regularization for 3DGS, Progressive frequency regularization

## Overview
FreGS is a regularization method for 3D Gaussian Splatting that prevents overfitting and high-frequency artifacts during training by addressing over-reconstruction in the frequency domain [S1, unofficial][S2]. Unlike sibling methods such as [Frequency Regularization](6130-frequency-regularization.md) and [Smoothed 2D Supervision](7213-smoothed-2d-supervision.md) that focus on spatial gradient stabilization or structural similarity, FreGS explicitly regularizes frequency discrepancies between rendered and ground-truth images [S2].

## How it works
**Inputs and Outputs:**
- Input: Current 3D Gaussian primitives and ground-truth images [S1, unofficial][S2].
- Output: Updated Gaussian parameters with reduced over-reconstruction [S2].

**Data Structures:**
- Gaussian primitives: Standard 3DGS representation (mean, covariance, opacity, spherical harmonics) [S1, unofficial].
- Frequency domain representation: Implied by the method's focus on frequency discrepancies [S2].

**Steps:**
1. Render the scene to obtain a rendered image [S1, unofficial].
2. Compute frequency discrepancies between the rendered and ground-truth images in the frequency domain [S2].
3. Apply progressive frequency regularization to the Gaussian primitives based on the computed discrepancies [S1, unofficial].
4. Update the Gaussian parameters to reduce high-frequency artifacts and prevent overfitting [S1, unofficial].
Note: Exact implementation details for frequency discrepancy computation and regularization application are not given in the sources [S1, unofficial][S2].

**Formulas:**
- Not given in the sources [S1, unofficial][S2].

**Parameters:**
- Regularization weight: Not given in the sources [S1, unofficial][S2].

**Edge Cases and Pitfalls:**
- Not given in the sources [S1, unofficial][S2].

## Operating characteristics
**Time and Memory Complexity:**
- Time: Not given in the sources [S1, unofficial][S2].
- Memory: Not given in the sources [S1, unofficial][S2].

**Measured Performance:**
- Reduces over-reconstruction artifacts [S2].

**Scaling:**
- Not given in the sources [S1, unofficial][S2].

**Strengths and Limitations:**
- Strengths: Prevents overfitting and reduces high-frequency artifacts during training [S1, unofficial].
- Limitations: Not given in the sources [S1, unofficial][S2].

**When to Use:**
- Use when over-reconstruction is prominent [S2].

**When Not to Use:**
- Not given in the sources [S1, unofficial][S2].

## Background
FreGS was introduced to address over-reconstruction in 3D Gaussian Splatting by focusing on the frequency domain [S2]. It applies progressive frequency regularization to primitives to prevent overfitting [S1, unofficial]. The method is part of the broader effort to improve the quality and stability of 3DGS training [S1, unofficial][S2].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
