# Directional Filtering for Occlusion Reduction

Also called: Directional transparency filtering, Eigenvector-based alpha modulation

## Overview
Directional filtering for occlusion reduction is a technique used in the volume rendering of Diffusion Tensor Imaging (DTI) data to mitigate visual clutter caused by overlapping fiber bundles [S1, book]. It solves the problem where standard opacity transfer functions fail to distinguish between specific fiber pathways, leading to occlusion of regions of interest by irrelevant background structures [S1, book]. Unlike sibling methods such as [Cinematic Rendering](9473-cinematic-rendering.md), [Directional Occlusion Shading](10970-directional-occlusion-shading.md), [ISMOS](15205-ismos.md), [Extinction-based Ambient Occlusion](16209-extinction-based-ambient-occlusion.md), and [PRT-based Volume Rendering Approximation](19776-prt-based-volume-rendering-approximation.md), this approach uses local directional tensor information rather than isosurfaces of anisotropy values to selectively fade specific fiber bundles while preserving surrounding context [S1, book].

## How it works
The method modifies the alpha (opacity) value during the compositing step of direct volume ray casting based on the alignment between the local fiber direction and a user-defined direction vector [S1, book].

### Inputs and Outputs
*   **Inputs:**
    *   DTI dataset containing diffusion tensors [S1, book].
    *   User-defined direction vector $\mathbf{v}$ representing the region of interest [S1, book].
    *   Filtering function parameters (e.g., polynomial coefficients) [S1, book].
*   **Outputs:**
    *   Modified alpha value $\alpha$ for each voxel along the ray [S1, book].

### Data Structures
*   **Major Eigenvector ($\mathbf{e}$):** Normalized 3D vector $(x, y, z)$ corresponding to the largest eigenvalue [S1, book].
*   **Direction Vector ($\mathbf{v}$):** Normalized 3D vector defined by the user [S1, book].
*   **Visualization Mapping:** The normalized major eigenvector is mapped to a color by setting $\text{RGB} = (|x|, |y|, |z|)$ for display, but the raw vector is used for directional filtering calculations [S1, book].

### Steps
1.  **Eigenvector Computation:** Compute the eigenvalues and the required major eigenvector for each voxel on the GPU using the non-iterative approach by Hasan et al. [HBPA01] [S1, book]. Interpolating eigenvalues and eigenvectors directly is not equivalent to interpolating tensor values and recomputing eigenvectors afterwards, so eigenvectors are computed per-voxel [S1, book].
2.  **Direction Vector Definition:** Define the user-specified direction vector $\mathbf{v}$ in one hemisphere and mirror it at a plane separating both hemispheres of the brain to restrict comparison to one direction on the hemisphere [S1, book].
3.  **Normalization:** Compute the normalized direction vector $\mathbf{v}$ and the normalized eigenvector $\mathbf{e}$ in the hemisphere [S1, book].
4.  **Symmetry Handling:** Filtering out single directions breaks the typical symmetry of DTI data sets provided by standard color coding (red/green/blue for cardinal directions), producing unfamiliar images and interfering with hemisphere comparison [S1, book]. To maintain symmetry, compare all directions that have the same color (up to eight vectors, or four due to eigenvector orientation independence) [S1, book].
5.  **Dot Product Calculation:** Compute the dot product between the normalized eigenvector $\mathbf{e}$ and the normalized direction vector $\mathbf{v}$ [S1, book].
6.  **Filtering Function Application:** Apply a filtering function $f(x)$ to the dot product to determine the modulation factor [S1, book].
7.  **Alpha Modulation:** Modify the base alpha value $\alpha_{\text{base}}$ (derived from anisotropy or other transfer function criteria) using the filtering result [S1, book]. The system allows selecting an opacity for "hidden" areas to preserve context by fading out uninteresting parts slightly while still allowing the user to see more important parts that may lie behind them [S1, book].

### Formulas
*   **Alpha Modulation:** $\alpha = \alpha_{\text{base}} \times f(\langle \mathbf{e}, \mathbf{v} \rangle)$ [S1, book].
    *   $\alpha$: Modified alpha value.
    *   $\alpha_{\text{base}}$: Base alpha value from standard transfer functions.
    *   $\mathbf{e}$: Normalized major eigenvector.
    *   $\mathbf{v}$: Normalized user-defined direction vector.
    *   $\langle \mathbf{e}, \mathbf{v} \rangle$: Dot product between $\mathbf{e}$ and $\mathbf{v}$.
    *   $f(x)$: Filtering function mapping the dot product to $[0, 1]$ [S1, book].
*   **GLSL Smoothstep:**
    $$f(x) = \begin{cases} 0 & \text{when } x < 0 \\ 3x^2 - 2x^3 & \text{when } 0 \le x \le 1 \\ 1 & \text{when } x > 1 \end{cases}$$ [S1, book].
*   **Higher-Order Polynomial:**
    $$f(x) = \begin{cases} 0 & \text{when } x < 0 \\ (126 + (-420 + (540 + (-315 + 70x)x)x)x)x^5 & \text{when } 0 \le x \le 1 \\ 1 & \text{when } x > 1 \end{cases}$$ [S1, book].

### Parameters
*   **Filtering Function Type:** The choice between smoothstep and higher-order polynomial does not critically affect the visual outcome [S1, book].
*   **Minimum Opacity:** A parameter to set the opacity of "hidden" areas [S1, book]. Setting this to $0$ removes the structure completely, which may confuse the user [S1, book]. A small non-zero value preserves context [S1, book].

### Edge Cases and Pitfalls
*   **Symmetry Breaking:** Filtering out single directions breaks the typical symmetry of DTI data sets provided by standard color coding (red/green/blue for cardinal directions) [S1, book]. To maintain symmetry, the comparison must include all directions that have the same color (up to eight vectors, or four due to eigenvector orientation independence) [S1, book].
*   **Hemisphere Ambiguity:** Comparing vectors across hemispheres without mirroring can lead to incorrect selections [S1, book]. The direction vector should be defined in one hemisphere and mirrored at the separating plane [S1, book].
*   **Interpolation Artifacts:** Interpolating eigenvectors directly is not equivalent to interpolating tensors and recomputing eigenvectors [S1, book]. Eigenvectors must be computed on the GPU per voxel to avoid this mismatch [S1, book].
*   **Visual Clutter:** The selection of good occlusion coefficients is critical [S1, book]. Painting too many semitransparent surfaces leads to visual clutter produced by the mixture of color and additional geometry [S1, book].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def directional_filtering_alpha(eigenvector, direction_vector, base_alpha, use_smoothstep=True):
    """
    Computes the modulated alpha value for a voxel based on directional filtering.
    
    Args:
        eigenvector: Normalized 3D vector (x, y, z) of the major eigenvector.
        direction_vector: Normalized 3D vector (x, y, z) of the user-defined direction.
        base_alpha: The initial alpha value from standard transfer functions.
        use_smoothstep: Boolean flag to choose between smoothstep and higher-order polynomial.
        
    Returns:
        Modulated alpha value.
    """
    # Ensure vectors are normalized (guard against precision issues)
    e = normalize(eigenvector)
    v = normalize(direction_vector)
    
    # Compute dot product. Eigenvector orientation independence means e and -e are equivalent.
    dot_product = abs(dot(e, v))
    
    # Clamp dot product to [0, 1] for safety
    dot_product = clamp(dot_product, 0.0, 1.0)
    
    # Apply filtering function
    if use_smoothstep:
        # GLSL smoothstep: 3x^2 - 2x^3
        filter_factor = 3.0 * dot_product * dot_product - 2.0 * dot_product * dot_product * dot_product
    else:
        # Higher-order polynomial: (126 + (-420 + (540 + (-315 + 70x)x)x)x)x^5
        x = dot_product
        poly = 126.0 + x * (-420.0 + x * (540.0 + x * (-315.0 + x * 70.0)))
        filter_factor = poly * (x ** 5)
        
    # Modulate alpha: alpha = alpha_base * f(dot_product)
    modulated_alpha = base_alpha * filter_factor
    
    return modulated_alpha

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2) ** 0.5
    if length == 0:
        return (0.0, 0.0, 0.0)
    return (v[0] / length, v[1] / length, v[2] / length)

def dot(v1, v2):
    return v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]

def clamp(value, min_val, max_val):
    if value < min_val: return min_val
    if value > max_val: return max_val
    return value
```

## Operating characteristics
*   **Time Complexity:** The method adds a constant-time operation per voxel/sample during ray casting: eigenvector computation (if not pre-computed), dot product, and polynomial evaluation [S1, book].
*   **Memory Complexity:** Requires storage for the diffusion tensors and potentially pre-computed eigenvectors [S1, book].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:**
    *   Effectively reduces occlusion by hiding irrelevant fiber bundles [S1, book].
    *   Preserves context by allowing translucent "hidden" areas [S1, book].
*   **Limitations:**
    *   Requires DTI data (tensors), not applicable to scalar volume data [S1, book].
    *   The selection of good occlusion coefficients is critical, as painting too many semitransparent surfaces leads to visual clutter produced by both mixture of color and additional geometry [S1, book].
*   **When to Use:** When visualizing DTI data where specific fiber bundles need to be highlighted by hiding occluding background structures [S1, book].
*   **When Not to Use:** When scalar data is used, or when performance is critical and interactive directional selection is not required [S1, book].

## Background
The method was proposed in the context of interactive volume rendering of Diffusion Tensor Imaging (DTI) data [S1, book]. It addresses the limitations of previous methods that represented isosurfaces of anisotropy values, which do not provide information concerning fiber bundle boundaries [S1, book]. The approach builds on the standard color mapping of DTI data (RGB = (|x|, |y|, |z|)) and enhances it with directional filtering to allow interactive selection of regions of interest [S1, book]. The eigenvector computation relies on the non-iterative approach by Hasan et al. [HBPA01] [S1, book].

## Sources
[S1] Interactive Volume Rendering of Diffusion Tensor Data, https://doi.org/10.1007/978-3-540-88378-4_8, fetched 2026-10-26 (book)
