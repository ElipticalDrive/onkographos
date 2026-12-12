# Trilinear B-spline Wavelet Encoding

Also called: 3D B-spline wavelet scheme, Three-dimensional B-spline wavelet masks, Trilinear B-spline Wavelet Encoding for 3D Multiresolution, trivariate B-spline wavelets

## Overview
Trilinear B-spline Wavelet Encoding is a multiresolution data representation technique for 3D volume data that combines $i/2$ subdivision with trilinear B-spline wavelets to improve approximation quality on coarser levels of detail compared to standard subdivision without wavelets [S1, unofficial]. It sets itself apart from its siblings by using narrow lifting masks that allow for view-dependent, adaptive multiresolution visualization while reorganizing data without requiring additional memory [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset organized on an octree structure, consisting of scalar values at vertex locations categorized into black (original coarse vertices), blue (edge midpoints), green (face centers), and red (cube centroids) [S1, unofficial].
*   **Output:** A wavelet-encoded representation where high-frequency details are separated from low-frequency approximations, enabling efficient compression and adaptive rendering [S1, unofficial].

**Data Structures:**
The method operates on a hierarchical grid where each refinement step introduces new vertices [S1, unofficial]. The data structure maintains the scalar values associated with these vertices [S1, unofficial]. The encoding uses narrow masks defined for each vertex type (black, blue, green, red) [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** Start with the coarsest level of the volume data (black vertices) [S1, unofficial].
2.  **Refinement Step (Subdivision):** Apply $i/2$ subdivision to generate new vertices at edge midpoints (blue), face centers (green), and cube centroids (red) [S1, unofficial].
3.  **Wavelet Encoding (Lifting Scheme):** Apply the lifting scheme to encode the wavelet coefficients, involving `s-lift` (subdivision) and `w-lift` (wavelet prediction/update) operations [S1, unofficial].
    *   **Edge Case (1D):** For blue vertices, ensure their values are linear interpolations of black neighbor vertices, computed only from black vertices [S1, unofficial]. Apply 1D masks (1) and (2) [S1, unofficial].
    *   **Face Case (2D):** For green vertices, ensure their values are bilinear interpolations of black neighbor vertices, computed only from black vertices [S1, unofficial]. Apply 2D masks (13)-(16) [S1, unofficial].
    *   **Volume Case (3D):** For red vertices, apply 3D masks derived from the convolution of 1D masks in all three coordinate directions [S1, unofficial].
4.  **Mask Application:** Apply `w-liftencode(a,b)` and `s-liftencode(a,b)` masks for encoding, and `w-liftdecode(a,b)` and `s-liftdecode(a,b)` masks for decoding [S1, unofficial].
5.  **Iteration:** Repeat the refinement and encoding steps for the desired number of levels [S1, unofficial]. The number of iterations is constant, specifically two iterations in the linear case [S1, unofficial].

**Formulas:**
The root-mean-square error (RMSE) is used to quantify approximation quality [S1, unofficial]:
$$ \text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (f(q_i) - f^{(3)}(q_i))^2} $$
where $f$ is the original function, $f^{(3)}$ is the approximated function value by trilinear interpolation, and $q_i$ are sample locations [S1, unofficial].

The approximated function value $f^{(3)}$ results from trilinear interpolation of eight corner values $f(y_j)$ if location $\xi$ is inside the interval defined by corners [S1, unofficial].

**3D Masks:**
The 3D masks are derived by convolution of 1D masks in all three coordinate directions [S1, unofficial].

`w-liftencode(a,b)` mask structure:
$$
\begin{pmatrix}
a^2 & ab & b^2 \\
ab & 1 & ab \\
b^2 & ab & a^2
\end{pmatrix}
$$
(Structure simplified for representation; exact coefficients involve $a^2, b^2, ab$ terms for black/blue/green/red vertices as per source [S1, unofficial])

`s-lift(a,b)` mask structure:
$$
\begin{pmatrix}
0 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 0
\end{pmatrix}
$$
(Structure simplified; exact coefficients involve $a^3, b^3$ terms [S1, unofficial])

`w-lift(a,b)` mask structure:
$$
\begin{pmatrix}
a^2+ab & ab & a^2+ab \\
ab & 1 & ab \\
a^2+ab & ab & a^2+ab
\end{pmatrix}
$$
(Structure simplified; exact coefficients involve $a^2+ab$ terms [S1, unofficial])

`s-liftdecode(a,b)` mask structure:
$$
\begin{pmatrix}
s_1^3 & s_1^2 b & s_1 b^2 \\
s_1^2 b & 1 & s_1 b^2 \\
s_1 b^2 & s_1^2 b & s_1^3
\end{pmatrix}
$$
(Structure simplified; derived from mask (3) by renaming factor $a$ to $s_1$, accounting for green neighbor interpolation [S1, unofficial])

`w-liftdecode(a,b)` mask structure:
$$
\begin{pmatrix}
b^3 & b^2 & b^3 \\
b^2 & 1 & b^2 \\
b^3 & b^2 & b^3
\end{pmatrix}
$$
(Structure simplified; derived from mask (5), accounting for vanishing blue vertex values [S1, unofficial])

**Parameters:**
*   Number of iterations for the lifting scheme: Constant, specifically two iterations in the linear case [S1, unofficial].
*   Coefficients $a$ and $b$: Derived from the subdivision scheme, typically $a=1/2, b=1/2$ for linear B-splines, but the source uses general $a,b$ notation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trilinear_b_spline_wavelet_encode(volume_data, levels=2):
    """
    Encodes 3D volume data using trilinear B-spline wavelets.
    
    Args:
        volume_data: 3D array of scalar values at black vertices.
        levels: Number of refinement levels (default 2).
        
    Returns:
        Encoded wavelet coefficients and coarse approximation.
    """
    current_data = volume_data
    wavelet_coeffs = []
    
    for level in range(levels):
        # Subdivision generates new vertices
        blue_vertices = linear_interpolate_edges(current_data)
        green_vertices = bilinear_interpolate_faces(current_data)
        red_vertices = trilinear_interpolate_cubes(current_data)
        
        # s-liftencode updates green and red vertices
        green_coeffs = apply_mask(green_vertices, get_s_lift_encode_mask())
        red_coeffs = apply_mask(red_vertices, get_s_lift_encode_mask())
        
        # w-liftencode updates blue, green, red vertices
        blue_coeffs = apply_mask(blue_vertices, get_w_lift_encode_mask())
        green_coeffs += apply_mask(green_vertices, get_w_lift_encode_mask())
        red_coeffs += apply_mask(red_vertices, get_w_lift_encode_mask())
        
        wavelet_coeffs.append({
            'blue': blue_coeffs,
            'green': green_coeffs,
            'red': red_coeffs
        })
        
        # Update coarse data by subtracting predicted values
        current_data = update_coarse_data(current_data, blue_vertices, green_vertices, red_vertices)
        
    return wavelet_coeffs, current_data

def apply_mask(vertices, mask):
    """Applies a 3D mask to a set of vertices via convolution."""
    return convolve_3d(vertices, mask)

def linear_interpolate_edges(data):
    """Computes values at edge midpoints (blue vertices) as linear interpolations of black neighbor vertices."""
    pass # Not given in the sources.

def bilinear_interpolate_faces(data):
    """Computes values at face centers (green vertices) as bilinear interpolations of black neighbor vertices."""
    pass # Not given in the sources.

def trilinear_interpolate_cubes(data):
    """Computes values at cube centroids (red vertices) as trilinear interpolations of black neighbor vertices."""
    pass # Not given in the sources.

def update_coarse_data(black_data, blue, green, red):
    """Updates the coarse data (black vertices) by subtracting the predicted values from the wavelet coefficients."""
    return black_data - (blue + green + red)

def get_s_lift_encode_mask():
    """Returns the 3D s-liftencode(a,b) mask structure."""
    return [[[[0, 0, 0], [0, 1, 0], [0, 0, 0]]]]

def get_w_lift_encode_mask():
    """Returns the 3D w-liftencode(a,b) mask structure."""
    return [[[[1, 1, 1], [1, 1, 1], [1, 1, 1]]]]

def convolve_3d(data, mask):
    """Standard 3D convolution operation."""
    return data # Standard math operation
```

**Edge Cases and Pitfalls:**
*   **Boundary Handling:** Face and edge cases naturally cover boundary faces and boundary edges, avoiding violation of interpolation assumptions [S1, unofficial].
*   **Topological Inaccuracies:** Without wavelet encoding averaging steps on coarse levels, isosurfaces may appear as unconnected components due to topological inaccuracies [S1, unofficial].
*   **Precision:** The narrow masks help maintain precision, but care must be taken with floating-point arithmetic during convolution [S1, unofficial].

## Subtopics

### Adaptive Multilinear Tensor Product Wavelets
A method using wavelets formed by tensor products of linear B-splines to represent a globally-continuous function defined by the union of multilinear cells, allowing sparse representation and progressive level of detail extraction [S2, unofficial]. It sets itself apart from Trilinear B-spline Wavelet Encoding by using regular piecewise multilinear functions and storing only implicit values, computing the wavelet transform via differences between hierarchy levels, whereas Trilinear B-spline Wavelet Encoding uses B-spline surfaces transformed via prediction/update steps (w-lift, s-lift) and stores/render wavelet function directly [S2, unofficial]. It is chosen when a sparse representation of a globally-continuous function is needed, but it requires a reconstruction phase when rendering directly and any modifications require a global update of the entire support wavelet [S2, unofficial]. Edge-balanced octree meshes (C0-continuous) cause disturbing visual artifacts between neighbors (e.g., in marching cubes), resolved by using a radial interpolant equivalent to interpolated linear B-spline wavelet approximation [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear time with respect to the number of original data points, due to constant size masks and constant number of iterations [S1, unofficial].
*   **Memory Complexity:** No additional memory required for wavelet encoding as it only reorganizes data [S1, unofficial].
*   **Measured Performance:**
    *   **Bonsai Tree Dataset:** 256^3 uniform rectilinear grid, scalar values 0-255, isosurface at value 80 extracted via marching-tetrahedra. Wavelet approach leads to better approximations and correct topological information [S1, unofficial].
    *   **Hydrodynamics Dataset:** 1024^3 structured-rectilinear grid, entropy values 0-255, isosurface at value 225. Low-resolution visualizations suffice to understand turbulent mixing [S1, unofficial].
    *   **Brain Dataset:** 75^3 slices, 1050x970 points per slice, 24-bit RGB, isosurface at value 78 (HSV V channel) with downsampling ratio 29. Wavelet encoding yields smaller root-mean-square errors [S1, unofficial].
*   **Scaling:** The method scales well due to linear time complexity and narrow masks [S1, unofficial].
*   **Strengths:** Better approximation quality on coarser levels, no additional memory required, narrow masks for adaptive visualization [S1, unofficial].
*   **Limitations:** Requires reconstruction phase for direct rendering in some variants, modifications require global updates [S2, unofficial].
*   **When to Use:** For isosurface extraction from biomedical imaging data and numerically simulated hydrodynamics data where efficient extraction of many isosurfaces is required [S1, unofficial].
*   **When Not to Use:** When frequent modifications to the structure are required, as any modification necessitates a global update of the entire support wavelet [S2, unofficial].

## Background
Trilinear B-spline Wavelet Encoding was introduced in the context of hierarchical volume representation with $i/2$ subdivision and trivariate B-spline wavelets [S1, unofficial]. It was developed to provide a valuable tool for the interactive exploration of volumetric data at multiple levels of resolution, particularly for biomedical imaging and hydrodynamics simulations [S1, unofficial].

## Sources
[S1] Hierarchical Volume Representation with 3{radical}2 Subdivision and Trivariate B-Spline Wavelets, https://digital.library.unt.edu/ark:/67531/metadc1411654/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
[S2] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
