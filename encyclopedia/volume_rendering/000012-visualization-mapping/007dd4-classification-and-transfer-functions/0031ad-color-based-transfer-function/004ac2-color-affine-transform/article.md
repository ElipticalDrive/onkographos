# Color Affine Transform

Also called: Color Affine Transformation

## Overview
Color Affine Transform applies an affine transformation to RGB color vectors to adjust appearance or align rendered outputs with target data [S1, unofficial][S2, unofficial][S3, unofficial]. It distinguishes itself from simple linear enhancement by using a full affine mapping ($ax+b$) rather than a simple scale, allowing it to compensate for color bias and exposure variations [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `rgb`, a tensor of RGB color values with shape `(..., 3)` [S1, unofficial][S2, unofficial][S3, unofficial].
- Input: `affine_mats`, a tensor of affine matrices with shape `(..., 3, 4)` [S1, unofficial][S2, unofficial][S3, unofficial].
- Output: `out`, a tensor of transformed RGB colors with shape `(..., 3)` [S1, unofficial][S2, unofficial][S3, unofficial].

**Data Structures:**
The `affine_mats` tensor stores the transformation parameters [S2, unofficial]. For each element in the batch or voxel grid, it contains a $3 \times 4$ matrix [S3, unofficial]. The first three columns represent the linear transformation matrix $M$ ($3 \times 3$), and the fourth column represents the translation vector $T$ ($3 \times 1$) [S3, unofficial].

**Formula:**
The transformation is defined as:
$$ C_{out} = M C_{in} + T $$
Where:
- $C_{in}$ is the input RGB vector ($3 \times 1$) [S3, unofficial].
- $M$ is the $3 \times 3$ matrix formed by the first three columns of `affine_mats` [S3, unofficial].
- $T$ is the $3 \times 1$ vector formed by the fourth column of `affine_mats` [S3, unofficial].
- $C_{out}$ is the output RGB vector [S3, unofficial].

In tensor notation, this is expressed as:
$$ \text{out} = \text{affine\_mats}[:, :, :3] \cdot \text{rgb}^T + \text{affine\_mats}[:, :, 3] $$
(Summed over the last dimension of `rgb` and the corresponding dimension of the matrix) [S1, unofficial][S2, unofficial][S3, unofficial].

**Steps:**
1. Extract the linear component $M$ from `affine_mats` by taking the first three columns: $M = \text{affine\_mats}[:, :, :3]$ [S1, unofficial][S2, unofficial].
2. Extract the translation component $T$ from `affine_mats` by taking the fourth column: $T = \text{affine\_mats}[:, :, 3]$ [S2, unofficial].
3. Perform matrix multiplication between $M$ and the input RGB vector $C_{in}$ (transposed to a column vector) [S3, unofficial].
4. Add the translation vector $T$ to the result [S3, unofficial].
5. Return the resulting tensor [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def color_affine_transform(rgb, affine_mats):
    """
    Applies an affine transformation to RGB colors.
    
    Args:
        rgb: Array of shape (..., 3) containing RGB values.
        affine_mats: Array of shape (..., 3, 4) containing affine matrices.
        
    Returns:
        Array of shape (..., 3) containing transformed RGB values.
    """
    # Extract the 3x3 linear transformation matrix (first 3 columns)
    M = affine_mats[..., :3]
    
    # Extract the 3x1 translation vector (4th column)
    T = affine_mats[..., 3]
    
    # Transpose rgb to (..., 3, 1) for matrix multiplication
    rgb_col = rgb[..., None]
    
    # Matrix multiplication: M @ rgb_col -> (..., 3, 1)
    transformed = M @ rgb_col
    
    # Remove last dimension to get (..., 3)
    transformed = transformed[..., 0]
    
    # Add translation vector
    out = transformed + T
    
    return out
```

**Parameters:**
- `affine_mats`: Pre-computed affine matrices [S1, unofficial].
- `rgb`: Values are typically in the range $[0, 1]$ [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Shape Mismatch:** The batch dimensions of `rgb` and `affine_mats` must be compatible for broadcasting [S1, unofficial][S2, unofficial]. If `rgb` is $(N, 3)$ and `affine_mats` is $(N, 3, 4)$, they align directly [S1, unofficial][S2, unofficial]. If `affine_mats` is $(1, 3, 4)$, it applies the same transform to all $N$ pixels [S1, unofficial][S2, unofficial].
- **Degenerate Input:** If `rgb` contains NaN or Inf values, the output will propagate these through the arithmetic operations [G].

## Subtopics

### [Image-dependent affine color transformation](22480-image-dependent-affine-color-transformation.md)
Image-dependent affine color transformation is a post-processing or appearance modeling technique used to align a model's rendered output with ground truth data by compensating for color bias and exposure variations. It solves the problem where simple linear enhancement fails to achieve perfect alignment due to non-zero-mean noise (e.g., high ISO noise) or appearance differences between training and test conditions. It is distinguished from standard linear enhancement by fitting a per-pixel or per-Gaussian affine transform ($ax+b$) via least-squares regression, and from learned appearance encodings by using a simpler, often post-hoc, statistical alignment.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Not given in the sources. [G]
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Not given in the sources. [G]

## Background
The technique is referenced in the context of bilateral grid-based color transformations [S3, unofficial].

## Sources
[S1] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
[S2] InternRobotics/AnySplat, https://github.com/InternRobotics/AnySplat, fetched 2026-10-27 (unofficial)
[S3] SNU-ARC/GS-Scale, https://github.com/SNU-ARC/GS-Scale, fetched 2026-10-27 (unofficial)
