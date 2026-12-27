# On-the-fly pre-shading

Also called: Pre-shading with 3D Texturing, VanGelder and Kim pre-shading

## Overview
On-the-fly pre-shading is a fast technique that pre-shades a volume on the fly and then slices and composites an RGB volume to obtain an image with shading effects [S1, unofficial][S2, book]. It is distinguished from sibling methods like [Direct Volume Rendering with Phong Shading](3686-direct-volume-rendering-with-phong-shading.md) by performing shading calculations during the texture generation phase rather than per-sample during ray casting, allowing for efficient hardware-accelerated slicing and compositing of the resulting shaded RGB volume [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar volume dataset $V$, transfer function parameters, and lighting parameters [G].
*   **Output:** A shaded RGB image [G].

**Data Structures:**
The method relies on generating a pre-shaded RGB volume [S1, unofficial][S2, book]. The exact layout of this intermediate volume is not specified in the sources [G]. The final compositing uses the standard front-to-back accumulation defined in [Direct volume ray casting](19-direct-volume-ray-casting.md) [G].

**Steps:**
1.  **Pre-shading:** For each voxel or sample point in the volume, compute the shaded color [G]. This involves estimating the gradient to determine the surface normal and applying a lighting model (typically Phong) to modulate the base color derived from the transfer function [G]. The sources note that VanGelder and Kim introduced this technique to provide shading effects [S1, unofficial][S2, book].
2.  **Slicing:** The pre-shaded RGB volume is sliced [S1, unofficial][S2, book]. The 3D texturing approach allows the slice distance to be chosen arbitrarily small, avoiding popping caused by texture stack switching [S1, unofficial][S2, book].
3.  **Compositing:** The sliced RGB slices are composited to form the final image [S1, unofficial][S2, book].

**Formulas:**
The shading model typically uses the Phong illumination model as defined in the parent [Lighting and Shading](24131-lighting-and-shading.md) [G]:
$$ L(\mathbf{p}_i) = k_a + k_d (\mathbf{n}_i \cdot \mathbf{l}) + k_s (\mathbf{r}_i \cdot \mathbf{v})^n $$
The shaded color is computed as:
$$ \mathbf{c}_{shaded, i} = \mathbf{c}_i \cdot L(\mathbf{p}_i) $$
The gradient $\nabla V(\mathbf{p}_i)$ is estimated using finite differences [G].

**Parameters:**
Typical Phong parameters ($k_a, k_d, k_s, n$) are not explicitly defined in the sources for this specific method, though they are standard in the parent shading model [G].

**Edge Cases and Pitfalls:**
The 3D texturing approach avoids popping artifacts associated with texture stack switching, which was a limitation of earlier approaches [S1, unofficial][S2, book].

## Operating characteristics
The method is described as a "fast technique" [S1, unofficial][S2, book]. It leverages 3D texture hardware interpolation for slicing, which contributes to its performance [S1, unofficial][S2, book]. Not given in the sources.

## Background
The technique was introduced by VanGelder and Kim [S1, unofficial][S2, book]. It emerged as an improvement over early approaches that did not provide shading [S1, unofficial][S2, book]. It is part of the evolution of volume rendering techniques that utilize 3D texturing [S1, unofficial][S2, book].

## Subtopics

### 3D Texturing Approach
*   **What it is:** A slicing technique that uses 3D texture hardware interpolation [S1, unofficial][S2, book].
*   **Differentiation:** Allows arbitrary small slice distances and avoids popping caused by texture stack switching [S1, unofficial][S2, book].
*   **When to choose:** When high-quality slicing without popping artifacts is required and hardware supports 3D texturing [S1, unofficial][S2, book].
*   **Link:** [3D Texturing](3D-Texturing.md)

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
