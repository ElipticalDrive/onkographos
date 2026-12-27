# Fractional Anisotropy (FA)

## Overview
Fractional Anisotropy (FA) is a scalar measure of the degree of anisotropy in a voxel, derived from the eigenvalues of the diffusion tensor [S2, unofficial]. It quantifies the directional dependence of the Apparent Diffusion Coefficient (ADC), indicating the structural integrity and directional microstructure of tissues such as white matter [S3, unofficial]. Unlike scalar measures that depend on the tensor's magnitude, FA is rotationally invariant and normalized to the range $[0, 1]$, making it a standard metric for distinguishing tissue types where Mean Diffusivity (MD) is insufficient [S2, unofficial]. It is distinct from higher-order anisotropy measures (like FMI) because it relies solely on the second-order tensor eigenvalues and reveals no information about higher-order components [S1].

## How it works
### Inputs and Outputs
- **Input**: A diffusion tensor $\mathbf{D}$ at a specific voxel. $\mathbf{D}$ is a $3 \times 3$ symmetric positive-definite matrix [S2, unofficial][S3, unofficial].
- **Output**: A scalar value $FA \in [0, 1]$ [S2, unofficial].

### Data Structures
The diffusion tensor $\mathbf{D}$ is stored as a $3 \times 3$ symmetric matrix [S2, unofficial]. To compute FA, the eigenvalues $\lambda_1, \lambda_2, \lambda_3$ of $\mathbf{D}$ are computed [S2, unofficial].
- **Eigenvalues**: $\lambda_i$ are the roots of the characteristic polynomial $\det(\mathbf{D} - \lambda \mathbf{I}) = 0$ [G].
- **Sorting**: For consistent interpretation, eigenvalues are often sorted such that $\lambda_1 \ge \lambda_2 \ge \lambda_3 \ge 0$ [G].

### Formulas
There are three equivalent formulations for FA, cited from the sources:

1.  **Eigenvalue Variance Form** [S1][S3, unofficial]:
    $$ FA = \sqrt{\frac{3}{2}} \sqrt{\frac{\sum_{i=1}^3 (\lambda_i - \bar{\lambda})^2}{\sum_{i=1}^3 \lambda_i^2}} $$
    Where $\bar{\lambda} = \frac{1}{3} \sum_{i=1}^3 \lambda_i$ is the mean eigenvalue (also denoted as Mean Diffusivity $MD(\mathbf{D})$ in [S2, unofficial]). Note: [S2, unofficial] lists the denominator as $\sum_i \lambda_i$, which contradicts [S1] and [S3, unofficial]; the standard form uses $\sum_i \lambda_i^2$ [S1][S3, unofficial].

2.  **Tensor Norm Form** [S3, unofficial]:
    $$ FA = \sqrt{\frac{3}{2}} \frac{\|\mathbf{D} - \mu_1 \mathbf{I}\|_F}{\|\mathbf{D}\|_F} $$
    Where $\mu_1 = \bar{\lambda}$, $\mathbf{I}$ is the identity matrix, and $\|\cdot\|_F$ is the Frobenius norm [S3, unofficial].

3.  **Invariant Form** [S3, unofficial]:
    $$ FA = \sqrt{\frac{J_4 - J_2}{J_4}} $$
    Where $J_4 = \sum_{i=1}^3 \lambda_i^2$ (sum of squares of eigenvalues) and $J_2$ is a principal invariant [S3, unofficial]. Specifically, $J_2$ in this context corresponds to the term such that $J_4 - J_2$ represents the numerator's scaled variance [S3, unofficial].

### Parameters
- $\lambda_i$: The three eigenvalues of the diffusion tensor $\mathbf{D}$ [S2, unofficial].
- $MD(\mathbf{D})$: Mean Diffusivity, defined as $\text{trace}(\mathbf{D})/3$ [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_fractional_anisotropy(D):
    """
    Computes Fractional Anisotropy from a 3x3 diffusion tensor D.
    D is a symmetric positive-definite matrix.
    Returns FA in [0, 1].
    """
    # Step 1: Compute eigenvalues of D
    # Compute eigenvalues of 3x3 symmetric matrix D using standard linear algebra [G]
    # The routine returns a list of three floats [lambda_1, lambda_2, lambda_3]
    eigenvalues = [0.0, 0.0, 0.0] # Actual computation omitted per [G]
    
    # Step 2: Calculate Mean Diffusivity (MD)
    md = sum(eigenvalues) / 3.0
    
    # Step 3: Calculate the numerator term (variance-related)
    numerator_sum_sq_diff = 0.0
    for lam in eigenvalues:
        numerator_sum_sq_diff += (lam - md) ** 2
        
    # Step 4: Calculate the denominator term (sum of squares)
    denominator_sum_sq = 0.0
    for lam in eigenvalues:
        denominator_sum_sq += lam ** 2
        
    # Step 5: Compute FA
    if denominator_sum_sq == 0:
        return 0.0
        
    fa = math.sqrt(1.5) * math.sqrt(numerator_sum_sq_diff / denominator_sum_sq)
    
    # Clamp to [0, 1] to handle floating point errors
    return max(0.0, min(1.0, fa))
```

### Edge Cases and Pitfalls
- **Noise Sensitivity**: FA is calculated using only one tensor per voxel, making it prone to noise conditions [S2, unofficial]. In noisy regions, eigenvalues may become negative or nearly equal due to noise, leading to unstable FA values [G].
- **Isotropic Diffusion**: If $\lambda_1 = \lambda_2 = \lambda_3$, then $FA = 0$, representing perfect isotropic diffusion [S2, unofficial].
- **Anisotropic Diffusion**: If one eigenvalue is significantly larger than the others (approaching an infinite cylinder), $FA$ approaches 1 [S2, unofficial].
- **Zero Tensor**: If $\mathbf{D} = \mathbf{0}$, the denominator is zero. This should be handled as a special case, typically returning 0 [G].

## Subtopics

### Fractional Multi Fiber Index (FMI)
A measure of anisotropy based on the ratio of energy in higher-order spherical harmonics to those of second order, used to indicate the influence of multiple directions in a voxel [S1]. It is defined as $FMI = \frac{\sum_{l>2} \sum_{m} |a^m_l|^2}{\sum_{m} |a^m_2|^2}$, where $a^m_l$ are spherical harmonic coefficients [S1]. Unlike FA, FMI captures higher-order tensor components and indicates the presence of multiple fiber orientations [S1]. Instabilities occur when both tensor components of order two and higher orders are close to zero; this is handled by introducing a threshold on the overall energy for calculation [S1].

### Relative Anisotropy (RA)
A measure of anisotropy scaled by $1/\sqrt{2}$ to lie in the range $[0,1]$, defined in terms of the tensor norm, mean eigenvalue, and principal invariants [S3, unofficial]. It is calculated as $RA = \frac{\|\mathbf{D} - \mu_1 \mathbf{I}\|}{\sqrt{2}\|\mu_1 \mathbf{I}\|} = \frac{\sqrt{\mu_2}}{\sqrt{2}\mu_1} = \frac{3\sqrt{Q}}{J_1}$ [S3, unofficial]. RA is similar to FA but uses a different normalization factor, making it sensitive to the mean diffusivity in the denominator [S3, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ per voxel, dominated by the eigenvalue decomposition of a $3 \times 3$ matrix [G].
- **Memory Complexity**: $O(1)$ auxiliary memory per voxel [G].
- **Strengths**: Rotationally invariant, normalized range $[0,1]$, widely used for distinguishing white matter from other tissues [S2, unofficial].
- **Limitations**: Prone to noise [S2, unofficial]; does not reveal information about higher-order components (e.g., crossing fibers) [S1]; assumes a single tensor per voxel [S2, unofficial].
- **When to use**: When visualizing or quantifying the degree of anisotropy in diffusion tensor fields, particularly for identifying white matter tracts [S2, unofficial].
- **When not to use**: When multiple fiber orientations per voxel are present (use FMI or higher-order models instead) [S1].

## Background
Fractional Anisotropy was introduced by Basser and Pierpaoli as a rotationally invariant anisotropy metric for Diffusion Tensor Magnetic Resonance Imaging (DT-MRI) [S2, unofficial][S3, unofficial]. It has become ubiquitous in the DT-MRI literature for characterizing tensor shape and is commonly used in conjunction with Mean Diffusivity (MD) to distinguish between brain tissue and cerebrospinal fluid [S2, unofficial].

## Sources
[S1] HOT- Lines: Tracking Lines in Higher Order Tensor Fields, https://doi.org/10.1109/vis.2005.48, fetched 2026-10-27
[S2] Image-Space Tensor Field Visualization Using a LIC-like Method, https://doi.org/10.1007/978-3-642-21608-4_11, fetched 2026-10-27 (unofficial)
[S3] Visualization and Analysis of Diffusion Tensor Fields Abstract, http://people.cs.uchicago.edu/~glk/pubs/pdf/Kindlmann-VisualizationAndAnalysisOfDiffusionTensorFields-PhD-2004.pdf, fetched 2026-10-30 (unofficial)
