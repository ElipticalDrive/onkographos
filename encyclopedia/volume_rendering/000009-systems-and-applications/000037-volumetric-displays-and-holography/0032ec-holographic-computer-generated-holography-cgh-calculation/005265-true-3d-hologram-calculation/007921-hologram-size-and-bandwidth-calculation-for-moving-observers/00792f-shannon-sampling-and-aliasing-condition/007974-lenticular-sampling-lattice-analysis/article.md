# Lenticular Sampling Lattice Analysis

Also called: Reciprocal Lattice Sampling, Voronoi Cell Aliasing Analysis

## Overview
Lenticular Sampling Lattice Analysis determines aliasing conditions in autostereoscopic lenticular displays by modeling the subpixel distribution as a discrete lattice $\Lambda \subset \mathbb{R}^N$ [S1]. It identifies the maximum resolvable frequency for individual views by comparing the Nyquist frequency rectangle of the orthogonal view grid against the Voronoi cell of the reciprocal lattice $\Lambda^*$ [S1]. It sets itself apart from standard 1D Shannon sampling by accounting for the 2D periodicity and non-orthogonal basis vectors inherent in the physical arrangement of subpixels refracted to a single angular view [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The physical arrangement of subpixels on the display, defined by the basis vectors of the sample lattice $\Lambda$ [S1]. The resolution of the individual views, defined as an orthogonal grid [S1].
*   **Output:** A determination of whether aliasing occurs for specific color channels (monochromatic) or combined intensity (color-independent), and the identification of undersampled frequency directions [S1].

**Data Structures:**
The method relies on linear algebra representations of lattices:
1.  **Sample Lattice Basis Matrix ($V$):** An $N \times N$ matrix where columns are the basis vectors $\vec{v}_1, \dots, \vec{v}_N$ of the lattice $\Lambda \subset \mathbb{R}^N$ [S1].
2.  **Reciprocal Lattice Basis Matrix ($W$):** An $N \times N$ matrix where columns are the basis vectors of the reciprocal lattice $\Lambda^*$ [S1].
3.  **Voronoi Cell:** The geometric region in frequency space centered at the origin, defined as the set of points closer to the origin than to any other point in $\Lambda^*$ [S1].

**Numbered Steps:**

1.  **Define the Sample Lattice $\Lambda$:** Identify the set of subpixels that are refracted to the same angular view [S1]. These subpixels form a lattice $\Lambda$ in $\mathbb{R}^N$ (typically $N=2$ for planar displays) [S1]. Select two vectors (nonlinearly dependent) between adjacent subpixels in this set to form the basis matrix $V$ [S1].
2.  **Compute the Reciprocal Lattice $\Lambda^*$:** Calculate the basis matrix $W$ for the reciprocal lattice $\Lambda^*$ using the orthogonality condition $W^T V = I$, where $I$ is the $N \times N$ identity matrix [S1]. This implies $W = (V^{-1})^T$ [G]. The reciprocal lattice points $\vec{r} \in \Lambda^*$ are integer linear combinations of the columns of $W$ [S1].
3.  **Determine the Fourier Periodicity:** The Fourier transform $U(\vec{f})$ of a signal $u_c$ sampled on lattice $\Lambda$ is periodic with period $\Lambda^*$: $U(\vec{f}) = \frac{1}{|\det V|} \sum_{\vec{r} \in \Lambda^*} U_c(\vec{f} + \vec{r})$, where $U_c(\vec{f})$ is the continuous Fourier transform of the signal [S1]. Aliasing (spectral overlap) occurs if the signal is not bandwidth-limited within the Voronoi cell of $\Lambda^*$ [S1].
4.  **Define the Nyquist Frequency Rectangle:** For the individual views rendered on an orthogonal grid, the Nyquist frequency rectangle corresponds to the maximum resolvable spatial frequencies of that resolution [S1]. For the 1/3 orthogonal grid configuration, this rectangle represents $1/3$ of the LCD's full frequency range in both directions [S1].
5.  **Evaluate Encapsulation:** Check if the Nyquist frequency rectangle is completely encapsulated within the Voronoi cell of the reciprocal lattice $\Lambda^*$ [S1]. If contained, the sampling is sufficient and no aliasing occurs for that signal type [S1]. For gray images, the Nyquist rectangle is fully contained within the Voronoi cell, preventing aliasing [S1]. For monochromatic images, the rectangle is not completely encapsulated, causing slight undersampling and aliasing in higher frequencies [S1].

**Formulas and Parameters:**

*   **Monochromatic Lattice (Single Color Channel):** For a single primary color (e.g., green subpixels), the basis vectors are derived from the periodicity of that specific subpixel color [S1].
    $$ V_{\text{mono}} = \begin{pmatrix} 3 & -1 \\ 0 & -3 \end{pmatrix} $$
    The reciprocal basis is:
    $$ W_{\text{mono}} = \frac{1}{9} \begin{pmatrix} 3 & 0 \\ -1 & -3 \end{pmatrix} $$
    *Note: The determinant $|\det V_{\text{mono}}| = 9$.*

*   **Color-Independent Lattice (All Subpixels):** For gray images or intensity-only analysis, considering all subpixels (RGB) as part of the same sampling lattice [S1].
    $$ V_{\text{color}} = \begin{pmatrix} 5/3 & 4/3 \\ -1 & 1 \end{pmatrix} $$
    The reciprocal basis is:
    $$ W_{\text{color}} = \frac{1}{9} \begin{pmatrix} 3 & 3 \\ -4 & 5 \end{pmatrix} $$

*   **Typical Configuration (1/3 Orthogonal Grid):** For a lenticular screen with 9 views, a logical choice is rendering each view at $1/3$ of the LCD pixel grid resolution in both directions [S1]. This preserves the total information content (9 views $\times$ 1/9 pixels = 1 full LCD resolution) [S1].

**Pitfalls and Edge Cases:**
*   **Monochromatic Aliasing:** For the 1/3 orthogonal grid resolution, the Nyquist rectangle is **not** completely encapsulated within the Voronoi cell of the monochromatic reciprocal lattice [S1]. This causes slight undersampling and aliasing for high-frequency monochromatic structures (e.g., thin lines in red, green, or blue) [S1].
*   **Gray Scale Safety:** For gray images (intensity only), the Nyquist rectangle **is** completely contained within the Voronoi cell of the color-independent reciprocal lattice, preventing aliasing [S1].
*   **Resolution Trade-off:** Lowering the view resolution below 1/3 ensures the Nyquist rectangle fits within the Voronoi cell, avoiding aliasing at the cost of detail [S1]. Higher resolutions increase aliasing risk [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_reciprocal_basis(V):
    """Computes reciprocal lattice basis W from sample basis V.
    Solves W^T V = I, so W = (V^-1)^T."""
    # 2x2 matrix inversion
    det = V[0][0]*V[1][1] - V[0][1]*V[1][0]
    inv_V = [[V[1][1]/det, -V[0][1]/det],
             [-V[1][0]/det, V[0][0]/det]]
    # Transpose to get W
    return [[inv_V[0][0], inv_V[1][0]],
            [inv_V[0][1], inv_V[1][1]]]

def voronoi_cell_halfplanes(W):
    """Returns half-planes defining the Voronoi cell.
    Sources do not specify the exact geometric containment algorithm; 
    this implements standard perpendicular bisector checks for 2D [G]."""
    halfplanes = []
    candidates = []
    # Generate integer combinations of W columns to find lattice points
    for i in range(-2, 3):
        for j in range(-2, 3):
            if i == 0 and j == 0:
                continue
            r = [i*W[0][0] + j*W[0][1], i*W[1][0] + j*W[1][1]]
            candidates.append(r)
    # Find shortest non-zero vectors
    lengths = [r[0]**2 + r[1]**2 for r in candidates]
    min_len = min(lengths)
    shortest = [r for r, l in zip(candidates, lengths) if abs(l - min_len) < 1e-9]
    # Keep unique directions (r and -r define the same plane)
    unique = []
    for r in shortest:
        is_dup = False
        for u in unique:
            if abs(r[0] - u[0]) < 1e-9 and abs(r[1] - u[1]) < 1e-9:
                is_dup = True
                break
            if abs(r[0] + u[0]) < 1e-9 and abs(r[1] + u[1]) < 1e-9:
                is_dup = True
                break
        if not is_dup:
            unique.append(r)
    # Add half-planes: normal . x <= 0.5 * (normal . normal)
    for r in unique:
        halfplanes.append((r, 0.5 * (r[0]**2 + r[1]**2)))
    return halfplanes

def point_in_voronoi(point, halfplanes):
    """Checks if point is inside Voronoi cell defined by half-planes."""
    for normal, offset in halfplanes:
        if normal[0]*point[0] + normal[1]*point[1] > offset + 1e-9:
            return False
    return True

def check_aliasing(view_res_fraction, is_monochromatic):
    """Analyzes aliasing for a lenticular display with 9 views."""
    if is_monochromatic:
        V = [[3, -1], [0, -3]]
    else:
        V = [[5/3, 4/3], [-1, 1]]
    W = compute_reciprocal_basis(V)
    halfplanes = voronoi_cell_halfplanes(W)
    R = view_res_fraction
    corners = [[-R/2, -R/2], [R/2, -R/2], [-R/2, R/2], [R/2, R/2]]
    contained = all(point_in_voronoi(c, halfplanes) for c in corners)
    if contained:
        return "No aliasing (rectangle contained in Voronoi cell)"
    else:
        return "Aliasing occurs (rectangle extends beyond Voronoi cell boundaries)"
```

## Subtopics

### Monochromatic Lattice Analysis
Analyzes aliasing for a single color channel (e.g., green subpixels only) [S1]. It reveals that the 1/3 orthogonal grid causes slight aliasing for high-frequency monochromatic structures [S1].

### Color-Independent Lattice Analysis
Analyzes aliasing for the combined intensity of all subpixels (RGB) [S1]. It shows that the 1/3 orthogonal grid is alias-free for gray images [S1].

## Operating characteristics
*   **Time Complexity:** The analysis is a one-time geometric calculation involving matrix inversion and point-in-polygon checks [G]. It is $O(1)$ for fixed lattice dimensions (2D) [G].
*   **Memory Complexity:** $O(1)$, storing only the basis matrices $V$ and $W$ [G].
*   **Measured Performance:** For a 9-view lenticular display using the 1/3 orthogonal grid (1/3 LCD resolution per view), the method predicts slight aliasing for monochromatic high-frequency structures (thin lines) but no aliasing for gray images [S1].
*   **Strengths:** Provides a rigorous mathematical framework for understanding aliasing in non-orthogonal sampling lattices [S1]. Identifies specific frequency directions where aliasing occurs [S1].
*   **Limitations:** Assumes ideal lenticular optics and perfect alignment [G]. Does not account for optical blurring or lens aberrations [G]. The "1/3" resolution is a logical choice for information preservation but is not the only possible resolution; other resolutions may have different aliasing profiles [S1].
*   **When to Use:** When designing the resolution of individual views for a lenticular display to balance detail and aliasing [S1]. When analyzing the visual quality of monochromatic vs. grayscale content [S1].
*   **When Not to Use:** When the display has significant optical imperfections that dominate the aliasing effects [G]. When the subpixel arrangement is not periodic or regular [G].

## Background
The method originates from the analysis of dynamic resolution in GPU-accelerated volume rendering for autostereoscopic multiview lenticular displays [S1]. It applies the theory of multidimensional sampling and reciprocal lattices to the specific geometry of lenticular screens [S1]. The work highlights that while the 1/3 orthogonal grid preserves information content, it is not optimal for monochromatic high-frequency content due to aliasing, whereas it is optimal for grayscale content [S1].

## Sources
[S1] Dynamic Resolution in GPU-Accelerated Volume Rendering to Autostereoscopic Multiview Lenticular Displays, https://doi.org/10.1155/2009/843753, fetched 2026-10-26
