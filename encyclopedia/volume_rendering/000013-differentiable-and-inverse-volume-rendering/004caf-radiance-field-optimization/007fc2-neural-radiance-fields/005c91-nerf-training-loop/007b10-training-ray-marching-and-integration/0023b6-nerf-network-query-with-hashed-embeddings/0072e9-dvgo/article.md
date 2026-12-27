# DVGO


## Overview
DVGO is an explicit volume rendering method that optimizes a voxel grid directly, eliminating the need for Multi-Layer Perceptrons (MLPs) used in standard NeRF [S1]. It solves the problem of slow training convergence in implicit neural representations by enabling two orders of magnitude faster radiance field reconstruction [S1]. Unlike its siblings that rely on implicit functions or hybrid structures, DVGO uses a fully explicit grid, making it easier to expand and edit, though it struggles with high-frequency features [S1].

## How it works
**Inputs:** Camera parameters (position, orientation, intrinsics), viewing rays, and a 3D voxel grid of density values [S1, G].
**Outputs:** Pixel color values via volume rendering integration [G].

**Data Structures:**
*   **Voxel Grid:** A 3D tensor storing density values ($\sigma$) at discrete grid points, optimized directly during training [S1].

**Steps:**
1.  **Ray Sampling:** For each pixel, generate a viewing ray and sample points along the ray within the scene bounds [G].
2.  **Density Extraction:** For each sample point $x$, extract the surrounding voxel density values from the grid [S1].
3.  **Trilinear Interpolation:** Perform trilinear interpolation on the extracted values to obtain the continuous density value $\sigma(x)$ at position $x$ [S1].
4.  **Activation:** Apply the softplus function to the interpolated density to ensure non-negativity:
    $$ \hat{\sigma}(x) = \text{softplus}(\sigma(x)) = \ln(1 + e^{\sigma(x)}) $$
    [S1]
5.  **Opacity Calculation:** Calculate the opacity $\alpha_i$ for each sample $i$ along the ray using the standard volume rendering alpha formula:
    $$ \alpha_i = 1 - \exp(-\hat{\sigma}_i \cdot \delta_i) $$
    where $\delta_i$ is the distance between sample $i$ and $i+1$ [G].
6.  **Color Rendering:** Compute the final pixel color $C$ by accumulating the weighted color contributions:
    $$ C = \sum_{i=1}^{N} T_i \alpha_i c_i $$
    where $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance, and $c_i$ is the color at sample $i$ [G].

**Parameters:**
*   **Grid Resolution:** Not given in the sources [G].
*   **Activation Function:** Softplus [S1].

**Edge Cases and Pitfalls:**
*   **High-Frequency Features:** The explicit grid representation is difficult to fit high-frequency features compared to implicit MLPs [S1].
*   **Rendering Complexity:** The operation of volume rendering on explicit grids can be challenging due to the need for efficient interpolation and memory access [S1].

## Subtopics

### DVGO Reference Architecture
This variant improves reconstruction quality by ensembling models trained at multiple resolutions [S2]. It differs from the base method by combining a $160^3$ base grid with higher-resolution grids up to $256^3$, compressed via Re:NeRF pruning and quantization [S2]. Choose it when higher fidelity is required and memory budgets allow for multiple grids [S2]. It is implemented using PyTorch 1.12 on an NVIDIA A40 GPU [S2].

## Operating characteristics
*   **Training Speed:** Two orders of magnitude faster than original NeRF [S1].
*   **Strengths:** Fast convergence, easy expansion, and easy editing [S1].
*   **Limitations:** Difficult to fit high-frequency features; volume rendering operations are challenging [S1].
*   **When to use:** When fast training and explicit scene manipulation are prioritized over high-frequency detail reconstruction [S1].
*   **When not to use:** When high-frequency feature fidelity is critical or when implicit representations are preferred for compactness [S1].

## Background
DVGO was introduced as a typical model of explicit representation in the context of Neural Radiance Fields (NeRF) [S1]. It was developed to address the need for fast convergence in radiance field reconstruction, particularly for applications like SLAM where NeRF's application is crucial [S1]. The method detaches from MLPs to directly implement voxel grid optimization [S1].

## Sources
[S1] Advancement in Neural Radiance Fields Propulsion for SLAM: A Novel Upgrade, https://www.atlantis-press.com/proceedings/icaic-24/126003439, fetched 2026-10-28
[S2] Two is Better than One: Achieving High-Quality 3D Scene Modeling with a NeRF Ensemble, https://doi.org/10.1007/978-3-031-43153-1_27, fetched 2026-10-26
