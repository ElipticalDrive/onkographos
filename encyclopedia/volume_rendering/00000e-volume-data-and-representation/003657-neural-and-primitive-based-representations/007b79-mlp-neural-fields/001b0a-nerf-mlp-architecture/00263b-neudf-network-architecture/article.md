# NeUDF Network Architecture

Also called: NeUDF MLP, NeUDF encoder

## Overview
The NeUDF network architecture represents 3D geometry as an Unsigned Distance Field (UDF) and color as a separate radiance field using two distinct Multi-Layer Perceptrons (MLPs) [S1]. It differs from standard NeRF by modeling unsigned distance rather than volume density, allowing explicit surface extraction via the UDF zero-level set, and by decoupling geometry and appearance into separate networks [S1]. The architecture maintains an occlusion-aware property that holds true for more than two surface intersections along a ray without prior assumptions about other intersected surfaces [S1].

## How it works
**Inputs and Outputs:**
*   **UDF Network $\Psi$:** Input is a spatial location $p(t) \in \mathbb{R}^3$ [S1]. Output is a scalar UDF value and a 256-dimensional feature vector $f$ [S1].
*   **Color Network $c$:** Inputs are the spatial location $p(t)$, view direction $v \in \mathbb{R}^3$, surface normal $n$, and the feature vector $f$ [S1]. Output is the directional emitted color $c \in \mathbb{R}^3$ [S1].

**Data Structures and Layout:**
1.  **UDF Network $\Psi(x)$:** Consists of 8 hidden layers with a hidden size of 256 [S1]. The activation function is Softplus with $\beta = 100$ for all hidden and output layers [S1]. A skip connection concatenates the input $x$ to the output of the 4th hidden layer [S1].
2.  **Color Network $c(x, v)$:** Consists of 4 hidden layers with a hidden size of 256 [S1]. Inputs are concatenated: positional encoding of $p(t)$, positional encoding of $v$, the surface normal $n$, and the feature vector $f$ [S1]. The network adopts weight normalization and the same positional encoding scheme as NeuS [S1].

**Numbered Steps:**
1.  Sample a spatial location $p(t)$ along a ray.
2.  Forward $p(t)$ through the UDF network $\Psi$ to obtain the UDF value and the 256-dim feature vector $f$ [S1].
3.  Compute the surface normal $n$ by taking the gradient of the UDF output with respect to the input: $n = \nabla_{p(t)} \Psi(p(t))$ [S1].
4.  Apply normal regularization to $n$ [S1].
5.  Forward $p(t)$, $v$, the regularized gradient $n$, and $f$ through the color network to obtain the emitted color [S1].

**Formulas:**
*   Softplus activation: $\text{Softplus}(x, \beta) = \frac{1}{\beta} \ln(1 + e^{\beta x})$ with $\beta = 100$ [S1].
*   Normal computation: $n = \nabla_{p(t)} \Psi(p(t))$ [S1].
*   Color prediction: $c = c(\text{PE}(p(t)), \text{PE}(v), n_{\text{reg}}, f)$ [S1].

**Parameters:**
*   UDF hidden layers: 8, hidden size: 256 [S1].
*   Color hidden layers: 4, hidden size: 256 [S1].
*   Softplus $\beta$: 100 [S1].
*   Positional encoding frequencies: Not given in the sources (matches NeuS [S1]).

**Edge Cases and Pitfalls:**
*   **Normal Regularization:** The gradient $n$ must be regularized before being fed into the color network to ensure shading stability [S1].
*   **UDF Constraint:** The Softplus activation enforces non-negative outputs, which constrains the field to be unsigned but requires careful gradient handling for surface extraction [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def udf_forward(p):
    x = p
    for i in range(8):
        x = Linear(x)
        x = Softplus(x, beta=100)
        if i == 3:  # 4th hidden layer (0-indexed)
            x = Concat(x, p)
    udf_val, f = Split(x, [1, 256])
    return udf_val, f

def color_forward(p, v, n_reg, f):
    pe_p = positional_encoding(p)
    pe_v = positional_encoding(v)
    x = Concat(pe_p, pe_v, n_reg, f)
    for i in range(4):
        x = WeightNorm(Linear(x))
        x = Softplus(x, beta=100)
    return Linear(x)
```
*(Note: `Linear`, `Concat`, `Split`, `WeightNorm`, and `positional_encoding` are standard operations; `positional_encoding` follows the NeuS scheme [S1].)*

## Subtopics

### D-NeuS Network Architecture
A variant that uses a similar two-MLP structure (geometry and radiance) but initializes the geometry network weights to approximate the SDF of a unit sphere [S2, unofficial]. It employs hierarchical sampling (512 rays, 64 coarse, 64 fine, plus 32 points outside the unit sphere) and uses positional encoding with 6 frequencies for position and 4 for direction [S2, unofficial]. It also incorporates multi-view consistency by comparing reference views with neighboring source views using 32 feature channels [S2, unofficial].

## Operating characteristics
*   **Complexity:** The UDF network has 8 hidden layers (256 units) and the color network has 4 hidden layers (256 units) [S1].
*   **Training:** The architecture was trained for 300k iterations on a single NVIDIA Titan RTX [S2, unofficial].
*   **Strengths:** The method maintains occlusion-aware properties for more than two surface intersections along a ray [S1].
*   **Limitations:** Not given in the sources.

## Background
The NeUDF architecture was introduced in "NeUDF: Learning Neural Unsigned Distance Fields with Volume Rendering" [S1]. It builds upon the foundations laid by [IDR](2444-view-dependent-mlp.md) and [NeuS](2444-view-dependent-mlp.md), adapting the signed distance field approach to an unsigned distance field to better handle complex geometries and occlusions [S1].

## Sources
[S1] NeUDF: Leaning Neural Unsigned Distance Fields with Volume Rendering, https://doi.org/10.1109/cvpr52729.2023.00031, fetched 2026-10-26
[S2] WACV 2023 Open Access Repository, https://openaccess.thecvf.com/content/WACV2023/html/Chen_Recovering_Fine_Details_for_Neural_Implicit_Surface_Reconstruction_WACV_2023_paper.html, fetched 2026-10-29 (unofficial)
