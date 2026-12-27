# Multiresolution B-Spline Volume Rendering

Also called: Image order direct volume rendering with spline wavelets, Spline wavelet decomposition volume rendering

## Overview
Multiresolution B-Spline Volume Rendering is an image-order direct volume rendering algorithm that utilizes spline wavelet decomposition of the underlying volume data [S1, unofficial]. It improves rendering quality and image accuracy while reducing memory requirements and allowing for error bound calculation [S1, unofficial]. It is distinguished from sibling methods by its specific use of cardinal B-spline basis functions for the wavelet decomposition and a two-level linked list data structure for efficient traversal and level-of-detail control [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset represented via spline wavelet decomposition containing coefficients for color (R, G, B) and opacity ($\alpha$) channels [S1, unofficial].
*   **Output:** A rendered 2D image [S1, unofficial].

**Data Structures:**
The implementation uses a two-level list system to manage the wavelet coefficients [S1, unofficial].
1.  **First Level List:** Acts as the primary container [S1, unofficial].
2.  **Second Level List:** Each element in the first level list points to a second level list [S1, unofficial]. The header of each second level list contains information and methods for its underlying list elements [S1, unofficial].
3.  **List Elements:** The elements within the second level lists store specific information required for rendering, such as parameter values and leaving parameters ($t_L$) [S1, unofficial]. Exact field sizes and bit-packing are not given in the text [S1, unofficial].

**Numbered Steps:**
1.  **Ray Casting:** For each pixel, cast a ray through the volume [S1, unofficial].
2.  **Traversal:** Iterate through the wavelet coefficients using the two-level list structure [S1, unofficial].
3.  **Element Management:**
    *   **Removal:** A second list element is removed if the actual parameter $t$ is greater than the stored leaving parameter $t_L$ associated with that element [S1, unofficial].
    *   **Insertion:** An element is inserted if the actual point lies within the support region of a new wavelet [S1, unofficial].
4.  **Evaluation:** Evaluate the volume density and color using the selected cardinal B-spline basis functions [S1, unofficial].
5.  **Thresholding:** Apply the global threshold $M$ to neglect coefficients below the threshold magnitude, or use a localized Gaussian filter for level-of-detail control [S1, unofficial].
6.  **Compositing:** Composite the evaluated values along the ray to produce the final pixel color [S1, unofficial].

**Formulas:**
*   **Ray Parameterization:** $\mathbf{p}(t) = \mathbf{o} + t \cdot \mathbf{d}$, where $\mathbf{o}$ is the ray origin, $\mathbf{d}$ is the ray direction, and $t$ is the scalar distance along the ray [G].
*   **Front-to-Back Compositing:** $C_{out} = C_{in} + c \cdot \alpha \cdot (1 - A_{in})$ and $A_{out} = A_{in} + \alpha \cdot (1 - A_{in})$, where $C$ is color, $\alpha$ is opacity, $A$ is accumulated opacity, and $c$ is the evaluated color contribution [G].
*   **Thresholding:** Coefficient $w$ is neglected if $|w| < M$ [S1, unofficial].

**Parameters:**
*   **Basis Function Degree ($d$):** Different cardinal B-spline functions are used for R, G, B, and $\alpha$ values. Tested degrees include 0 (Haar), 1, 3, and 5 [S1, unofficial].
*   **Global Threshold ($M$):** Applied to R, G, B, and $\alpha$ coefficients to control approximation and neglect insignificant coefficients. A threshold of $M=2$ is cited in the results [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Degree 0 (Haar):** Using Haar functions (degree 0) does not allow for gradient calculation, meaning shading models cannot be applied [S1, unofficial].
*   **Precision:** The source does not specify floating-point precision requirements [G].
*   **Boundary Conditions:** The source does not specify how boundary conditions are handled for the B-spline basis functions [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume(ray_origin, ray_direction, step_size, first_level_list, global_threshold_M):
    # Initialize ray parameter t as a scalar distance along the ray
    t = 0.0
    # Initialize compositing variables
    accumulated_opacity = 0.0
    final_color = [0.0, 0.0, 0.0, 0.0]
    
    # March through the volume until fully opaque or bounds exceeded
    while accumulated_opacity < 1.0 and t < 100.0:
        # Traverse the two-level list structure
        for first_level_element in first_level_list:
            second_level_list = first_level_element.get_second_level_list()
            for element in second_level_list:
                # Remove element if current t exceeds leaving parameter
                if t > element.leaving_parameter_t_L:
                    second_level_list.remove(element)
                    continue
                
                # Insert element if current point is within support region
                current_point = ray_origin + ray_direction * t
                if is_point_in_support(current_point, element.support_region):
                    if not second_level_list.contains(element):
                        second_level_list.insert(element)
                
                # Evaluate B-spline contribution at t
                color, opacity = evaluate_cardinal_b_spline(element, t)
                
                # Apply global threshold
                if abs(opacity) < global_threshold_M:
                    continue
                
                # Front-to-back compositing
                alpha = opacity * (1.0 - accumulated_opacity)
                final_color[0] += color[0] * alpha
                final_color[1] += color[1] * alpha
                final_color[2] += color[2] * alpha
                final_color[3] += alpha
                accumulated_opacity += alpha
        t += step_size
    return final_color

def is_point_in_support(point, support_region):
    # Check if point lies within the wavelet's spatial support bounds
    return support_region.min_x <= point.x <= support_region.max_x and \
           support_region.min_y <= point.y <= support_region.max_y and \
           support_region.min_z <= point.z <= support_region.max_z

def evaluate_cardinal_b_spline(element, t):
    # Evaluate cardinal B-spline basis functions of degree d at parameter t [G]
    # Returns color vector and opacity scalar based on stored coefficients
    basis_value = cardinal_b_spline_basis(t, element.coefficient_index, element.degree)
    color = [c * basis_value for c in element.color_coefficients]
    opacity = element.alpha_coefficient * basis_value
    return color, opacity

def cardinal_b_spline_basis(t, index, degree):
    # Standard cardinal B-spline basis evaluation [G]
    # Implementation depends on degree d (0=Haar, 1=linear, 3=cubic, 5=quintic)
    # Returns the basis function value at t for the given coefficient index
    pass
```

## Subtopics

### Wavelet-based Adaptive Resolution Volume Rendering
Adapts resolution dynamically based on view-dependent criteria rather than fixed global thresholds [S1, unofficial]. Choose when view-dependent detail preservation is critical. [Link](1171-wavelet-based-adaptive-resolution-volume-rendering.md)

### Wavelet-based Multiresolution Rendering
Applies a general multiresolution wavelet framework without specifying B-spline bases [S1, unofficial]. Choose when a broader wavelet hierarchy is preferred over spline-specific decomposition. [Link](1588-wavelet-based-multiresolution-rendering.md)

### Hierarchical Wavelet Transform on Omnitrees
Uses Omnitrees for hierarchical storage instead of linked lists [S1, unofficial]. Choose when tree-based spatial indexing is required for complex scene traversal. [Link](2216-hierarchical-wavelet-transform-on-omnitrees.md)

### L2-optimal wavelet splatting
Uses L2-optimal splatting techniques for coefficient projection [S1, unofficial]. Choose when minimizing projection error in wavelet space is prioritized over direct ray traversal. [Link](2816-l2-optimal-wavelet-splatting.md)

### Point-wise Inverse Discrete Wavelet Transform (PW-IDWT) via Generalized Projection
Uses PW-IDWT for reconstruction instead of on-the-fly spline evaluation [S1, unofficial]. Choose when explicit inverse transform reconstruction is needed for offline or hybrid pipelines. [Link](3394-point-wise-inverse-discrete-wavelet-transform-pw-idwt-via-ge.md)

### Wavelet-Based Adaptive Grid Volume Rendering
Uses adaptive grids for coefficient storage rather than linked lists [S1, unofficial]. Choose when grid-based spatial locality is preferred for cache-friendly access. [Link](15663-wavelet-based-adaptive-grid-volume-rendering.md)

### Wavelet-space Volume Rendering with Newton-Cotes Quadrature
Uses Newton-Cotes quadrature in wavelet space for integration [S1, unofficial]. Choose when higher-order numerical integration accuracy is required for wavelet coefficients. [Link](23728-wavelet-space-volume-rendering-with-newton-cotes-quadrature.md)

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** The method reduces required memory by neglecting insignificant wavelet coefficients [S1, unofficial].
*   **Time:** The two-level list structure provides fast data access [S1, unofficial]. The specific time complexity is not given in the sources.

**Measured Performance:**
*   **Hydrogen Dataset (Global Threshold $M=2$):** With linear B-spline functions, the percentages of neglected coefficients were 63.3%, 91.3%, 94.8%, 96.8%, 97.8%, and 98.5% for Figures 16a-f respectively [S1, unofficial].
*   **Hydrogen Dataset (Local Level-of-Detail):** With linear B-spline functions and local level-of-detail control using a localized Gaussian filter, the percentages of neglected coefficients were 0%, 43.9%, 52.3%, 62.9%, 76.7%, and 87.6% for Figures 17a-f respectively [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Improves rendering quality and image accuracy; reduces memory requirements; allows error bound calculation; supports multiresolution and hierarchical data structures; offers freedom to modify compression, speed, and accuracy [S1, unofficial].
*   **Limitations:** Degree 0 (Haar) basis functions do not support shading models [S1, unofficial].

**When to Use:**
*   Use when memory reduction and error bound calculation are priorities [S1, unofficial].
*   Use when smooth appearance is desired (higher degree B-splines) [S1, unofficial].
*   Do not use if shading models are required and Haar functions are the only option (use degree > 0) [S1, unofficial].

## Background
**Origin:**
The method was developed as a new image-order direct volume rendering algorithm based on spline wavelet decomposition [S1, unofficial].

**History and Development:**
The work provides a general framework for further research on multiresolution volume rendering [S1, unofficial]. Future research directions were mentioned but not detailed in the provided text [S1, unofficial].

**Usage:**
The method was tested on the "Visible Human" dataset and the "Hydrogen" dataset [S1, unofficial].

## Sources
[S1] Ray–tracing of multiresolution B–Spline volumes, https://doi.org/10.3929/ethz-a-006651431, fetched 2026-10-26 (unofficial)
