# Levoy Classification

Also called: Levoy Opacity Function, Saliency Transfer Function

## Overview
Levoy Classification is a transfer function mapping technique that assigns opacity to voxels based on their scalar value relative to a selected threshold, modulated by the local gradient to maintain a constant isosurface thickness [S1, unofficial][S2, unofficial]. Unlike simple iso-surface extraction which discards layer information, or fixed-width iso-ranges which may be too narrow or wide, this method uses a linear fall-off of opacity that scales with the local gradient to preserve information about layered structures [S1, unofficial][S2, unofficial]. It is distinct from [Classified Volume Rendering](3590-classified-volume-rendering.md) by its continuous, gradient-aware opacity mapping rather than discrete material assignment, and from [DCH Material Percentage Classification](18399-dch-material-percentage-classification.md) by its deterministic threshold-based approach rather than probabilistic material mixing [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Scalar field $V(\mathbf{p})$ sampled at voxel positions $\mathbf{p}$; a target threshold value $f_v$; a desired transition thickness $R$; and the maximum opacity $a$ [S1, unofficial][S2, unofficial].
*   **Output:** Opacity $\alpha \in [0, 1]$ for each voxel. Color $\mathbf{c}$ is determined by the parent [Transfer Functions and Color Encoding](17709-transfer-functions-and-color-encoding.md) scheme, typically constant for the classified region [G].

**Data Structures:**
*   The scalar field $V$ is accessed via linear interpolation or nearest-neighbor sampling [G].
*   The local gradient $\text{grad}$ is computed per voxel using finite differences [S2, unofficial].

**Steps:**
1.  **Compute Local Gradient:** Calculate $\text{grad} = \frac{Df}{Ds}$, the rate of value fall-off at the current voxel position [S2, unofficial]. Let $f(\mathbf{x})$ be the scalar value at position $\mathbf{x}$ [G].
2.  **Determine Transition Bounds:** Calculate the lower bound of the transition region $F_{\text{min}} = f_v - \text{grad} \cdot R$ [S1, unofficial][S2, unofficial].
3.  **Compute Opacity:** Assign maximum opacity $\alpha = a$ when $f(\mathbf{x}) = f_v$ [S1, unofficial][S2, unofficial]. Assign zero opacity when $f(\mathbf{x}) = F_{\text{min}}$ [S1, unofficial][S2, unofficial]. For intermediate values, compute opacity using linear interpolation:
    $$ \alpha = a - a \cdot \frac{f_v - f(\mathbf{x})}{\text{grad} \cdot R} $$
    [S1, unofficial][S2, unofficial]

**Parameters:**
*   $f_v$: The threshold value of interest [S1, unofficial][S2, unofficial].
*   $R$: The constant thickness of the transition area [S1, unofficial][S2, unofficial].
*   $a$: Maximum opacity (typically $1.0$) [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Gradient:** If $\text{grad} \approx 0$, the denominator in the opacity formula becomes zero. In flat regions, the transition width in value space becomes infinite. Implementation should clamp $\text{grad}$ to a minimum epsilon or treat flat regions as uniform opacity based on $f_v$ proximity [G].
*   **Boundary Conditions:** Gradient computation at volume boundaries requires padding or one-sided differences [G].
*   **Precision:** Floating point comparisons for $f(\mathbf{x}) = f_v$ should use a small tolerance due to interpolation artifacts [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def levoy_classification(f_x, f_v, grad, R, a=1.0):
    """
    Compute opacity for a voxel using Levoy Classification.
    
    Args:
        f_x: Scalar value of the voxel.
        f_v: Target threshold value.
        grad: Local gradient (Df/Ds), the rate of value fall-off.
        R: Desired transition thickness.
        a: Maximum opacity.
        
    Returns:
        Opacity alpha in [0, 1].
    """
    # Guard against zero gradient to avoid division by zero
    if grad < 1e-6:
        # If gradient is zero, the value is constant. 
        # If it matches the threshold, full opacity, else 0.
        if abs(f_x - f_v) < 1e-6:
            return a
        else:
            return 0.0
            
    # Calculate the lower bound of the transition region
    F_min = f_v - grad * R
    
    # Determine opacity based on position relative to bounds
    if f_x >= f_v:
        return a
    elif f_x <= F_min:
        return 0.0
    else:
        # Linear interpolation between F_min and f_v
        # Formula: alpha = a - a * (f_v - f_x) / (grad * R)
        alpha = a - a * (f_v - f_x) / (grad * R)
        return alpha
```

## Operating characteristics
*   **Time Complexity:** $O(1)$ per voxel for opacity calculation, assuming gradient is precomputed or computed on the fly with constant cost [S2, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory per voxel for gradient storage if precomputed [G].
*   **Strengths:** Preserves layer information in chemistry and medical data by maintaining constant physical thickness of transitions regardless of local gradient steepness [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires accurate gradient estimation [S2, unofficial].
*   **When to use:** When visualizing layered structures (e.g., chemical concentrations, tissue boundaries) where consistent visual thickness is required [S1, unofficial][S2, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Levoy Classification was developed by Marc Levoy for direct volume rendering [S1, unofficial][S2, unofficial]. It was introduced to address the limitations of simple iso-surface extraction and fixed-width iso-ranges in visualizing complex layered data, such as chemistry and medical datasets [S1, unofficial][S2, unofficial]. The method assumes that at most two tissues or materials meet at a voxel boundary, leading to a linear transition in opacity that reflects the linear combination of materials within the voxel [S1, unofficial][S2, unofficial].

## Sources
[S1] PPT - Direct Volume Rendering (DVR): Ray-casting PowerPoint Presentation - ID:465503, https://slideserve.com/jariath/direct-volume-rendering-dvr-ray-casting, fetched 2026-10-24 (unofficial)
[S2] Direct volume rendering ray casting, https://slidetodoc.com/direct-volume-rendering-dvr-raycasting-jian-huang-this/, fetched 2026-10-29 (unofficial)
