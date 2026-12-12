# Gradient of RBF Field

Also called: Fragment program for reconstructing Gaussian radial basis functions, RBF Gradient Evaluation, Single-pass RBF Reconstruction

## Overview
This method computes the scalar field value and its spatial gradient analytically in a single fragment shader pass by evaluating a sum of Gaussian Radial Basis Functions (RBFs) [S1]. It solves the problem of reconstructing procedurally encoded scalar fields from texture-mapped parameters for interactive visualization, specifically enabling isosurface rendering via accurate normal estimation [S1]. It differs from its parent [Gradient of 2D Gaussian PDF (Conic)](3472-gradient-of-2d-gaussian-pdf-conic.md) by operating in 3D model space using standard Gaussian RBFs rather than 2D conic projections, and by explicitly computing the gradient $\nabla f(x)$ in parallel with the field value $f(x)$ [S1].

## How it works
**Inputs:**
- Fragment position in model space, obtained from interpolated texture coordinates `inpos` [S1].
- Texture maps containing RBF parameters: center coordinates $\mu_i$, weights $w_i$, and widths $\sigma_i$ [S1].
- Optional error values at cell corners, encoded in secondary texture coordinates [S1].
- A fixed preprocessor constant $M$ representing the total number of RBFs to evaluate [S1].
- A constant bias term, scale factor, and offset factor for data range mapping [S1].
- A 1D texture for color mapping [S1].

**Outputs:**
- Scalar field value $f(x)$ [S1].
- Gradient vector $\nabla f(x)$ [S1].
- Output color derived from $f(x)$ [S1].

**Data Structures and Layout:**
RBF parameters are stored in texture maps [S1]. Five parameters per RBF (center coordinates and width/weight) cannot fit in a single texel, requiring two lookups per fragment [S1]. Center coordinates are stored in one texture map and weights/widths in another [S1]. Combining four RBF widths into one RGBA texel and looking up width only every fourth RBF was considered to reduce lookups to an average of 1.25, but was rejected due to complexity yielding negligible performance gain [S1]. If the spatial data structure includes error values at cell corners, they are encoded in secondary texture coordinates [S1].

**Formulas:**
The scalar field $f(x)$ is the sum of Gaussian RBFs plus a constant bias:
$$ f(x) = \sum_{i=1}^{M} w_i e^{-\frac{\|x - \mu_i\|^2}{2\sigma_i^2}} + b $$
where $b$ is the constant bias [S1].

The gradient $\nabla f(x)$ is evaluated analytically in parallel:
$$ \nabla f(x) = - \sum_{i=1}^{M} w_i \frac{x - \mu_i}{2\sigma_i} e^{-\frac{\|x - \mu_i\|^2}{2\sigma_i^2}} $$
where the source notation $kx-\mu_i k^2$ corresponds to $\|x - \mu_i\|^2$ [S1].

**Parameters:**
- $M$: Number of RBFs. Fixed preprocessor constant because graphics hardware does not support dynamic loops in fragment processing [S1].
- $\mu_i$: Center of the $i$-th RBF [S1].
- $w_i$: Weight of the $i$-th RBF [S1].
- $\sigma_i$: Width of the $i$-th RBF [S1].
- $x$: Fragment position in model space [S1].
- $b$: Constant bias added after evaluating all RBF functions [S1].

**Pitfalls and Edge Cases:**
- **Performance:** Standard exponentials are slow on hardware [S1]. The method uses base-two exponential ($2^{-x}$) compensated with a correction factor multiplied to $\sigma_i$ entries in the texture maps [S1].
- **Loop Unrolling:** The number of RBFs $M$ must be known at compile time as a fixed preprocessor constant [S1].
- **Texture Lookups:** Requires two lookups per fragment due to parameter packing [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_rbf_field(inpos, centers, weights, widths, secondary_coords, bias, scale, offset, color_map, M):
    f_val = 0.0
    grad_val = [0.0, 0.0, 0.0]
    for i in range(M):
        mu_i = centers[i]
        w_i = weights[i]
        sigma_i = widths[i]
        diff = [inpos[j] - mu_i[j] for j in range(3)]
        dist_sq = sum(d * d for d in diff)
        gauss = math.exp(-dist_sq / (2.0 * sigma_i * sigma_i))
        f_val += w_i * gauss
        grad_val[0] += -w_i * diff[0] / (2.0 * sigma_i) * gauss
        grad_val[1] += -w_i * diff[1] / (2.0 * sigma_i) * gauss
        grad_val[2] += -w_i * diff[2] / (2.0 * sigma_i) * gauss
    f_val += bias
    # Linearly interpolated error from secondary texture coordinates
    # (Exact interpolation routine not specified in sources [S1])
    error_val = 0.0
    f_val += error_val
    f_val = f_val * scale + offset
    out_color = color_map[f_val]
    return f_val, grad_val, out_color
```

## Operating characteristics
- **Time Complexity:** $O(M)$ per fragment, where $M$ is the number of RBFs [S1]. The loop is unrolled, so it is constant time for a given dataset, but scales linearly with $M$ [S1].
- **Memory Complexity:** Storage for RBF parameters in texture maps [S1]. Two lookups per fragment are required [S1].
- **Performance:** Optimized by using base-two exponential instead of standard exponential [S1]. The single-pass approach is preferred for readability and performance over multipass code [S1]. Tested on Nvidia GeForce FX 5900 Ultra [S1].
- **Strengths:** Analytical gradient computation enables accurate lighting and isosurface rendering; single-pass efficiency [S1].
- **Limitations:** Fixed number of RBFs $M$ due to lack of dynamic loops in fragment shaders at the time of publication; two texture lookups per fragment [S1].

## Background
The method originates from the work of Jang, Weiler, Hopf, Huang, Ebert, Gaither, and Ertl in 2004, presented at the Symposium on Visualization (Vissym) [S1]. It was developed to interactively visualize procedurally encoded scalar fields, such as those from X38 shock simulations and natural convection simulations, on hardware of that era (Pentium 4, GeForce FX 5900 Ultra) [S1].

## Sources
[S1] Interactively Visualizing Procedurally Encoded Scalar Fields, https://doi.org/10.2312/vissym/vissym04/035-044, fetched 2026-10-26
