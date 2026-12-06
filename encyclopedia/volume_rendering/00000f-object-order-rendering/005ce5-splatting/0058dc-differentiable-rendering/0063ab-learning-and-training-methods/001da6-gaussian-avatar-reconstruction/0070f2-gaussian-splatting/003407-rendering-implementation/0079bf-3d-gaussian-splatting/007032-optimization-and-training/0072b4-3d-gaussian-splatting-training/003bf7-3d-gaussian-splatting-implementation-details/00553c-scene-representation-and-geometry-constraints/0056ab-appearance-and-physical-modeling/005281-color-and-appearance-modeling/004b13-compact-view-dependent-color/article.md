# Compact View-dependent Color

Also called: Grid-based Neural Field for Color

## Overview
Compact View-dependent Color replaces the per-Gaussian Spherical Harmonics (SH) coefficients with a shared grid-based neural field to predict view-dependent color, significantly reducing memory usage from 48 parameters per Gaussian to a compact shared representation [S1]. It differs from siblings like [DAVIGS](12021-davigs.md) and [3iGS](13977-3igs-factorised-tensorial-illumination-for-3d-gaussian-splat.md) by using a direct position-and-view neural field rather than factorized illumination or post-processing transformations, and from [SWAG](14315-swag-splatting-in-the-wild-images-with-appearance-conditione.md) by not conditioning on external appearance embeddings [G].

## How it works
**Inputs:** 3D position $p_n \in \mathbb{R}^3$ and view direction $d \in \mathbb{R}^3$ for each Gaussian $n$ [S1, S3].
**Outputs:** View-dependent color $c_n(d) \in \mathbb{R}^3$ [S1].

**Data Structures:**
1. **Hash Grid:** A sparse hash table mapping 3D coordinates to feature vectors, shared across all Gaussians [S1, S3].
2. **Tiny MLP:** A small multi-layer perceptron with parameters $\theta$ [S1].
3. **Base Color:** 0-degree SH coefficients (RGB) stored per Gaussian, converted to RGB values [S1].

**Steps:**
1. **Contraction:** Map unbounded 3D positions $p_n$ to a bounded range using the mip-NeRF 360 contraction function [S1]:
   $$ \text{contract}(p_n) = \begin{cases} p_n & \text{if } \|p_n\| \le 1 \\ \frac{p_n}{\|p_n\|} (2 - \|p_n\|) & \text{if } \|p_n\| > 1 \end{cases} $$
   where $\|p_n\|$ is the Euclidean norm [S1].

2. **Feature Extraction:** Input the contracted position $\text{contract}(p_n)$ into the hash grid to retrieve a feature vector $f_{pos}$ [S1, S3].

3. **Color Prediction:** Feed the feature vector $f_{pos}$ and the view direction $d$ into the tiny MLP $f(\cdot; \theta)$ to predict the view-dependent color [S1, S3]. The formula is:
   $$ c_n(d) = f(\text{contract}(p_n), d; \theta) $$
   [S1].

4. **Base Color Integration:** The method uses the 0-degree SH components (which are view-independent and equivalent to RGB) as a base color, converting them to RGB values [S1]. The neural field output is combined with this base color to produce the final rendered color [S1].

**Parameters:**
* **Hash Grid Resolution:** Not given in the sources.
* **MLP Architecture:** Described as "tiny" [S1]. Specific layer sizes and activation functions are not given in the sources.
* **Contraction Function:** Fixed as per mip-NeRF 360 [S1].

**Edge Cases and Pitfalls:**
* **Precision:** The contraction function handles unbounded scenes but requires careful normalization if positions are extremely large [S1].
* **Degenerate Input:** View direction $d$ must be normalized [G]. Position $p_n$ at the origin is handled by the contraction function (identity) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def contract(p):
    """Contract unbounded 3D position p to bounded range [-1, 1]^3 [S1]."""
    norm = math.sqrt(p[0]**2 + p[1]**2 + p[2]**2)
    if norm <= 1.0:
        return p
    scale = (2.0 - norm) / norm
    return [p[0] * scale, p[1] * scale, p[2] * scale]

def get_hash_grid_feature(position):
    """Retrieve feature vector from the shared hash grid [S1, S3].
    Implementation detail: Not given in the sources [G]."""
    # Standard hash grid lookup maps position to a feature vector.
    # Architecture details are not provided in the sources [G].
    return [0.0, 0.0, 0.0]

def tiny_mlp(feature, view_direction):
    """Predict view-dependent color using a tiny MLP [S1].
    Implementation detail: Not given in the sources [G]."""
    # Standard MLP forward pass concatenates feature and view_direction.
    # Architecture details are not provided in the sources [G].
    return [0.0, 0.0, 0.0]

def compute_view_dependent_color(p_n, d, base_color_rgb):
    """Compute final view-dependent color for a Gaussian [S1]."""
    contracted_p = contract(p_n)
    f_pos = get_hash_grid_feature(contracted_p)
    color = tiny_mlp(f_pos, d)
    # The 0-degree SH base color is combined with the neural field output [S1].
    # Exact fusion method is not specified in the sources [G].
    return color
```

## Subtopics

### Gaussian Directional Encoding
A strategy to reduce disk space explosion from high-order SH by using view-dependent color $c_\theta$ from a grid-based neural network, using only 0-degree SH during training [S2]. The model representation is $\{( N (x_{encoding}^{(i)}, \Sigma_i ), \alpha_i , c_i )\}_{i=1}^n$, where $c_i$ is obtained from MLPs $f$ [S2].

### Hash-Grid and MLP Color Representation
A method to eliminate storing attributes for each Gaussian by using a hash-grid and MLP to predict view-dependent color based on position and view direction [S3]. Positions are input into the hash-grid, and the resultant feature along with the view-direction are provided to the MLP to retrieve the color [S3].

## Operating characteristics
**Time and Memory Complexity:**
* **Memory:** Reduces per-Gaussian parameters from 48 (SH) to a small constant for the base color (3 RGB) plus the shared grid and MLP size [S1]. The grid size depends on resolution, but is shared across all Gaussians [S1, S3].
* **Time:** Rendering requires a hash grid lookup and a tiny MLP forward pass per Gaussian, which is generally faster than evaluating SH coefficients [S1]. Training time is comparable or slightly faster due to fewer parameters to optimize per Gaussian [S1].

**Measured Performance:**
* On Mip-NeRF 360, the method achieves PSNR 29.91 with training time 17m 51s and 254 fps, compared to 3DGS PSNR 29.87, 19m 22s, and 154 fps [S1].

**Strengths and Limitations:**
* **Strengths:** Significant memory reduction, faster training and rendering, good visual quality [S1].
* **Limitations:** Requires careful tuning of the hash grid and MLP architecture. May struggle with very high-frequency view-dependent effects if the MLP is too small [G].

**When to Use:**
* When memory is a constraint and high-order SH is not strictly necessary [G].
* When faster training and rendering are prioritized [G].

**When Not to Use:**
* When extremely high-fidelity view-dependent effects are required and the neural field cannot capture them [G].
* When the scene has very large unbounded areas that may cause issues with the contraction function [G].

## Background
Originated in "Compact 3D Gaussian Representation for Radiance Field" [S1] (CVPR 2024). It was developed to address the parameter inefficiency of storing 48 SH coefficients per Gaussian in 3DGS [S1]. The method is inspired by mip-NeRF 360's contraction function [S1]. It is used in compact 3D Gaussian representations to reduce memory usage while maintaining visual quality [S1, S3].

## Sources
[S1] Compact 3D Gaussian Representation for Radiance Field, https://doi.org/10.1109/cvpr52733.2024.02052, fetched 2026-10-26
[S2] HO-Gaussian: Hybrid Optimization of 3D Gaussian Splatting for Urban Scenes, https://doi.org/10.1007/978-3-031-73027-6_2, fetched 2026-10-26
[S3] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
