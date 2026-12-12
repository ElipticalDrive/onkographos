# Shape Space Scaling

Also called: Antisymmetric Mapping, Antisymmetric Mapping for Tensor Glyphs, POS mapping, Sign-preserving mappings

## Overview
Shape Space Scaling maps tensor invariants (eigenvalues) to a scale suitable for visualization, addressing the challenge that indefinite tensors have positive, negative, or zero eigenvalues while many visualization methods require positive values [S1, book]. It enables the distinction between positive and negative eigenvalues for glyph sizing and diagram views [S1, book]. It is distinct from [Mohr Diagram](8899-mohr-diagram.md) and [Eigenvalue wheel](23571-eigenvalue-wheel.md) by focusing on the metric transformation of eigenvalues for rendering rather than geometric projection or invariant plotting [S1, book].

## How it works
**Inputs and Outputs:**
- Input: Tensor eigenvalues $\bar{\sigma}_i$ ($i=1,2,3$) [S1, book].
- Output: Scaled values for visualization (glyph size, color, transparency) [S1, book].

**Data Structures:**
- Eigenvalues: Array of three floating-point numbers $\bar{\sigma}_1, \bar{\sigma}_2, \bar{\sigma}_3$ [S1, book].
- Parameters: $c$ (slope parameter at the origin) [S1, book], $\alpha$ (scaling parameter) [S1, book], global scale (scalar for glyph size adaptation) [S1, book].

**Steps:**
1. Select mapping type: Sign-preserving (SP) or Mapping to R+ (POS) [S1, book].
2. If POS is selected, apply the antisymmetric mapping function to each eigenvalue $\bar{\sigma}_i$ [S1, book].
3. Apply global scale to the result for glyph sizing [S1, book].
4. Note: Eigenvectors are already normalized and do not require scaling [S1, book].

**Formula:**
The POS mapping uses an antisymmetric function [S1, book]:
$$ f(\bar{\sigma}_i, c, \alpha) = \exp(\alpha \arctan(c \cdot \bar{\sigma}_i)) $$
Where $\bar{\sigma}_i$ is the eigenvalue, $c$ determines the slope of the function in the origin [S1, book], and $\alpha$ is a scaling parameter [S1, book].

**Parameters:**
- $c$: Determines the slope of the antisymmetric mapping function in the origin [S1, book].
- $\alpha$: A scaling parameter for the antisymmetric mapping function [S1, book].
- Global scale parameter: Used to adapt the glyph's size [S1, book].
- SP mappings: Examples include linear and logarithmic mappings, and histogram equalizations, which preserve the sign of the input values [S1, book].

**Pitfalls:**
- Eigenvectors do not require scaling as they are already normalized [S1, book].
- The choice of mapping depends on the dataset and desired visualization; no single optimal mapping exists for all cases [S1, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def shape_space_scaling(eigenvalues, mapping_type='POS', c=1.0, alpha=1.0, global_scale=1.0):
    """
    Maps tensor eigenvalues to a visualization scale.
    
    Args:
        eigenvalues: List of 3 floats [sigma1, sigma2, sigma3].
        mapping_type: 'SP' for Sign-Preserving, 'POS' for Positive-Definite.
        c: Slope parameter at origin (used only for POS).
        alpha: Scaling parameter (used only for POS).
        global_scale: Scalar for glyph size.
        
    Returns:
        List of 3 scaled values.
    """
    scaled = []
    for sigma in eigenvalues:
        if mapping_type == 'POS':
            val = math.exp(alpha * math.atan(c * sigma))
        elif mapping_type == 'SP':
            # Sources list linear, logarithmic, and histogram equalization examples but do not provide explicit formulas.
            val = sigma
        else:
            raise ValueError("Unknown mapping type")
        val = val * global_scale
        scaled.append(val)
    return scaled
```

## Subtopics

### Sign Indeterminacy Preprocessing
A preprocessing step to address sign indeterminacy of eigenvectors which may cause integral signs to change along a path [S2]. It ensures all eigenvalues are positive by flipping the signs of all negative eigenvalues during a preprocessing pass [S2]. The preprocessed tensor $T_p$ is calculated as:
$$ T_p = E \cdot \begin{pmatrix} |\lambda_1| & 0 & 0 \\ 0 & |\lambda_2| & 0 \\ 0 & 0 & |\lambda_3| \end{pmatrix} \cdot E^{-1} $$
where $T$ is the original tensor, $E$ is the matrix of eigenvectors $e_i$, and $\lambda_i$ are eigenvalues [S2]. $E$ is a 3x3 matrix where columns are eigenvectors: $E = \begin{pmatrix} e_{1x} & e_{2x} & e_{3x} \\ e_{1y} & e_{2y} & e_{3y} \\ e_{1z} & e_{2z} & e_{3z} \end{pmatrix}$ [S2]. Pitfall: Hyperstreamlines obtained using only positive eigenvalues are slightly different from those obtained by Hesselink, potentially having a slight shift in positions [S2].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(1)$ per tensor for scaling; $O(1)$ for preprocessing if done once per tensor.
- Memory: $O(1)$ additional storage for parameters.

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- Strengths: Handles indefinite tensors for visualization methods requiring positive values; preserves sign information in SP mappings [S1, book].
- Limitations: Choice of mapping is dataset-dependent [S1, book]; POS mapping may alter hyperstreamline positions slightly [S2].

**When to Use:**
- Use when rendering tensor glyphs or diagrams requiring positive-definite metrics from indefinite tensors [S1, book].
- Use Sign Indeterminacy Preprocessing when tracing hyperstreamlines to ensure consistent integration direction [S2].

**When Not to Use:**
- Not needed for eigenvectors as they are already normalized [S1, book].

## Background
Origin: Proposed in "A Visual Approach to Analysis of Stress Tensor Fields" [S1, book] and "Interaction of Light and Tensor Fields" [S2]. History: Developed to address the challenge of visualizing indefinite stress tensors in scientific visualization, particularly for failure analysis and hyperstreamline tracing [S1, book][S2]. Usage: Used in stress tensor field analysis, glyph rendering, and hyperstreamline visualization [S1, book][S2].

## Sources
[S1] A Visual Approach to Analysis of Stress Tensor Fields, https://doi.org/10.4230/dfu.vol2.sciviz.2011.188, fetched 2026-10-26 (book)
[S2] Interaction of Light and Tensor Fields, https://doi.org/10.2312/vissym/vissym03/157-166, fetched 2026-10-26
