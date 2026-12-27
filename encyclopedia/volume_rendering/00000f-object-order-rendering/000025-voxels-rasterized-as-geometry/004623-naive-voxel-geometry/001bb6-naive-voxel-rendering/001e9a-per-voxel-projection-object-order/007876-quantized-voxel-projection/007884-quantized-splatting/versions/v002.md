# Quantized Splatting

Also called: Splatting Application

## Overview
Quantized Splatting is an object-order volume rendering algorithm that accelerates the calculation of voxel contributions to the screen plane by using precomputed lookup tables based on subdivided pixel areas of effect [S1]. It sets itself apart from standard splatting by reducing the per-pixel computational cost to two addressing instructions and one integer addition, achieving interactive frame rates where traditional fuzzy splatting is too slow [S1]. It builds on [Quantized Voxel Projection](23971-quantized-voxel-projection.md) by applying similar quantization principles to fuzzy splats rather than hexagonal projections [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Voxel data (positions, values), view matrix (defining the viewpoint), subdivision factor $n$ [S1].
*   **Output:** Rendered image (pixel colors) [S1].

**Data Structures:**
The core data structure consists of two lists per subdivision of the template square [S1]:
1.  **Pixel Indices:** A list of integer indices indicating which screen pixels are affected by a splat centered at the subdivision center [S1].
2.  **Kernel Values:** A list of floating-point values representing the Gaussian kernel function evaluated at the relative positions of the affected pixels [S1].

**Steps:**

1.  **Preprocessing (Lookup Table Generation):**
    *   Define a template square formed by four neighboring pixels [S1].
    *   Subdivide this square into $n \times n$ smaller subdivisions [S1].
    *   The total number of subdivisions is 1024 when $n=32$ [S1].
    *   For each subdivision center $c$:
        *   Identify all pixels $p$ within the support of the fuzzy splat kernel centered at $c$ [S1].
        *   Calculate the relative vector $\vec{v} = p - c$ [S1].
        *   Compute the kernel value $k = f(\|\vec{v}\|)$ using the Gaussian kernel [S1].
        *   Store the pixel index and kernel value in the respective lists for this subdivision [S1].
    *   This step is performed whenever the viewpoint changes [S1].

2.  **Rendering:**
    *   For each voxel, determine its projected position on the screen [S1].
    *   Identify which subdivision center $c$ the voxel's projected position falls into [S1].
    *   Retrieve the precomputed lists (Pixel Indices and Kernel Values) associated with that subdivision [S1].
    *   For each pixel index $idx$ in the list:
        *   Retrieve the corresponding kernel weight $w$ from the Kernel Values list [S1].
        *   Integrate the voxel's value into the pixel buffer at $idx$ using the weight $w$ [S1].
    *   Unlike the base Quantized Voxel Projection, the weight value is integrated directly into the shading processing, and no correction step is needed [S1].

**Formulas:**
The fuzzy splat uses a Gaussian kernel [S1]:
$$f(x) = b \cdot e^{-r \cdot x^2}$$
Where:
*   $x$ is the distance from the splat center [S1].
*   $b$ and $r$ are constants [S1].

**Parameters:**
*   Kernel constant $b = 0.446$ [S1].
*   Kernel constant $r = 2.0$ [S1].
*   Subdivision factor $n = 32$ (resulting in 1024 subdivisions) [S1].

**Edge Cases and Pitfalls:**
*   **Viewpoint Changes:** The lookup tables must be regenerated when the viewpoint changes [S1].
*   **Quantization Error:** The voxel center rarely falls exactly on a subdivision center [S1]. The method assumes the splat behaves as if centered at the subdivision center [S1].

## Subtopics

### Error Overestimation for Quantized Splatting
A mathematical proof that the error introduced by position quantization is measurable, low, and bounded [S1]. The Gaussian kernel $f(x)$ is continuous and derivable [S1]. The error bound theorem states that if $|f'(x)| \leq a$, then $|f(x_0 + h) - f(x_0)| \leq a|h|$ [S1]. The derivative is $f'(x) = -2 \cdot r \cdot b \cdot x \cdot e^{-r \cdot x^2}$ [S1]. The extreme values of the derivative occur where $f''(x) = 0$, yielding $x = \pm \frac{1}{\sqrt{2r}}$ [S1]. The maximum distance $h$ between any point in a subdivision and its center is $\frac{1}{n\sqrt{2}}$ [S1]. Combining these, the error overestimation is $\varepsilon \leq \frac{b\sqrt{r}}{n\sqrt{e}}$ [S1]. With $b=0.446$, $r=2.0$, and $n=32$, the error is 0.012, which is practically invisible to the human eye [S1].

## Operating characteristics
*   **Performance:** The method performs only 2 addressing instructions (with cache hits) and 1 integer addition per pixel [S1]. This is significantly faster than methods like [15] which require 7 additions and multiplications per pixel without addressing instructions [S1].
*   **Strengths:** Enables interactive frame rates for volume rendering using fuzzy splats [S1].
*   **Limitations:** Requires preprocessing when the viewpoint changes [S1]. The accuracy depends on the subdivision factor $n$; higher $n$ reduces error but increases memory for the lookup tables [S1].

## Background
Quantized Splatting was introduced in the paper "Accelerating volume rendering with quantized voxels" [S1]. It addresses the slowness of traditional splatting algorithms, which provide high quality but lack the speed for interactive volume rendering [S1]. The method adapts the quantization strategy previously used for hexagonal projections to fuzzy splats with Gaussian kernels [S1].

## Sources
[S1] Accelerating volume rendering with quantized voxels, https://doi.org/10.1145/353888.353900, fetched 2026-10-29
