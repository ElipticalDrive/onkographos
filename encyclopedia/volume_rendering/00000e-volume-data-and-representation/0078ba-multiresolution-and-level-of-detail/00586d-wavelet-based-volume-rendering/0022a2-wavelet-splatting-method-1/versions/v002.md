# Wavelet Splatting Method 1

Also called: Op1

## Overview
Wavelet Splatting Method 1 is a wavelet-based volume rendering technique analyzed for its computational complexity relative to alternative splatting approaches [S1]. It is distinguished from its sibling [Wavelet Splatting Method 2](2849-wavelet-splatting-method-2.md) by a slower operational decay rate per scale, making it less efficient for high-scale rendering but providing a baseline for adaptive resolution control [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Rendering screen size $N$, wavelet scale $j$, maximum resolution $M$, and step size $h$ [S1].
*   **Output:** The number of operations ($Op1$) required for the current scale [S1].

**Data Structures:**
The method operates on a hierarchical wavelet representation, but the specific memory layout or bit-packing of the coefficients is not detailed in the sources [S1].

**Algorithm Steps:**
1. The sources do not provide a step-by-step algorithm for Method 1, only its complexity analysis [G].

**Formulas:**
The time complexity for Method 1, denoted as $Op1$, decays with a factor of $2^{-j}$ per scale $j$ [S1].
$$ Op1 \propto 2^{-j} $$
The theoretical limit for complexity decay is $8^{-j}$ (or $2^{-3j}$), as complexity cannot decrease faster than the number of voxels decreases per scale [S1]. Method 2's complexity $Op2$ decays with up to $2^{-3j}$ per scale $j$ [S1].

**Parameters:**
*   $N$: Rendering screen size [S1].
*   $M$: Maximum resolution (e.g., 16, 32, 64, 128, 256, 512, 1024, 2048) [S1].
*   $j$: Wavelet scale [S1].
*   $h$: Step size (assumed to be 1 in comparisons) [S1].

**Edge Cases and Pitfalls:**
*   At the finest scale, the complexity reaches a constant that depends only on the rendering screen size $N^2$ [S1].

## Subtopics

### [High-Quality Wavelet Splatting](23803-high-quality-wavelet-splatting.md)
A variant that decomposes volume data into a wavelet pyramid representation in the spline domain and computes splats via an orthogonal projection operator using least-squares approximation on an adaptive multiresolution grid. It allows full control over approximation error and achieves the smallest possible error for a given sampling step size. Unlike Method 1, which decays complexity slowly ($2^{-j}$), this method decays complexity rapidly ($2^{-3j}$) at small scales, offering significant speedups for large volumes while maintaining higher quality, particularly for data with significant high-frequency content.

## Operating characteristics
*   **Time Complexity:** The complexity $Op1$ decays with a factor of $2^{-j}$ per scale $j$ [S1]. This is slower than Method 2, which decays with up to $2^{-3j}$ [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** In comparisons assuming $N=M$ and $h=1$, Method 1 shows higher operation counts than Method 2 as scale $j$ increases [S1].
*   **Strengths:** A clever algorithm can adapt $N$ or $j$ to user behavior, reduce resolution, or zoom into areas of interest to take advantage of high interpolation quality [S1].
*   **Limitations:** Slower complexity decay compared to Method 2, making it less efficient for large-scale rendering [S1].
*   **When to Use:** When adaptive resolution control or high interpolation quality is prioritized over raw speed [S1].
*   **When Not to Use:** When rendering large volumes where computational efficiency is critical, Method 2 is preferred due to its faster decay rate [S1].

## Background
The method is described in the paper "Wavelet Projections for Volume Rendering" by Horbelt et al. [S1]. The specific comparison between Method 1 and Method 2 is detailed in the same source [S1].

## Sources
[S1] Wavelet Projections for Volume Rendering, https://bigwww.epfl.ch/publications/horbelt9901.pdf, fetched 2026-10-28
