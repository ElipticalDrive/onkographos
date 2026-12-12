# Rotationally Invariant Gaussian Splatting
Also called: Westover Gaussian Splat

## Overview
Rotationally Invariant Gaussian Splatting is a volume rendering technique that uses a Gaussian weighting function to achieve rotational symmetry, thereby avoiding the need for separate integration for each new orientation in perspective projection [S1, unofficial]. It sets itself apart from its siblings by providing a closed-form analytic solution for the 2D projection of a 3D Gaussian kernel, which simplifies the handling of varying orientations within a single frame [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D Gaussian kernel $h(u,v,w)$ defined in local coordinates, where the viewing ray aligns with the $w$-axis [S1, unofficial].
*   **Output:** A 2D texture map $f(u,v)$ representing the integrated density along the viewing ray [S1, unofficial].

**Data Structures:**
*   **Texture Map:** A 2D array of size $N \times N$ (where $N$ is determined by the truncation threshold) storing the integrated weight values [S1, unofficial].

**Method:**
1.  **Define the 3D Kernel:** Use the rotationally symmetric Gaussian function:
    $$h(u,v,w) = \exp\left(-\frac{u^2 + v^2 + w^2}{Q^2}\right)$$
    where $Q$ is the width parameter [S1, unofficial].
2.  **Integrate Along the Ray:** Compute the 2D projection by integrating the 3D kernel along the viewing ray ($w$-axis):
    $$f(u, v) = \int_{-\infty}^{\infty} h(u, v, w) \, dw$$
3.  **Apply Closed-Form Solution:** Substitute the Gaussian definition into the integral [S1, unofficial]. The result is:
    $$f(u, v) = Q\sqrt{\pi} \exp\left(-\frac{u^2 + v^2}{Q^2}\right)$$
4.  **Truncate:** Since the Gaussian function does not have compact support, truncate the function at a threshold where the value becomes negligible to create a reasonable-sized texture map [S1, unofficial].
5.  **Sample:** Use the truncated 2D function as a texture map during splatting [S1, unofficial].

**Parameters:**
*   $Q$: The width/scale of the Gaussian. Typical values are Not given in the sources [S1, unofficial].

**Pitfalls:**
*   **Truncation:** The Gaussian function does not have compact support, requiring truncation to create a reasonable-sized texture map [S1, unofficial].
*   **Summation Constant:** A rotationally symmetric splat cannot maintain a constant sum (unity) when tiled, unlike trilinear interpolation [S1, unofficial].

## Subtopics

### Piecewise Linear Gaussian Approximation
An approximation of the Gaussian splat using a piecewise linear function, rendered by compositing triangles with linearly varying color and opacity using standard scan conversion hardware [S1, unofficial]. It sets itself apart by allowing rendering without texture mapping, leveraging standard rasterization hardware [S1, unofficial]. Choose this when hardware lacks texture mapping support or for simplicity in basic renderers [S1, unofficial]. Pitfall: Visible Mach bands appear at the edges of the triangles used in the compositing process [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Avoids complex integration for every orientation; simple analytic form [S1, unofficial].
*   **Limitations:** Does not sum to a constant when tiled, potentially causing artifacts; requires truncation [S1, unofficial].
*   **When to use:** When rotational symmetry is desired and perspective projection orientations vary significantly [S1, unofficial].

## Background
Originated from Westover's work on texture mapping for volume rendering, proposing the Gaussian function for its rotational symmetry and simple integral [S1, unofficial]. Laur and Hanrahan later approximated this with piecewise linear functions for hardware rasterization [S1, unofficial].

## Sources
[S1] Applications of texture mapping to volume and flow visualization, https://digital.library.unt.edu/ark:/67531/metadc626633/?q=volume splatting, fetched 2026-10-28 (unofficial)
