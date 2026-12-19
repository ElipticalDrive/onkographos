# MDTF Design Workflow
Also called: Multi-dimensional Transfer Function Design Workflow

## Overview
The MDTF Design Workflow is a semi-automatic method for constructing multi-dimensional transfer functions (MDTFs) by iteratively defining attributes, inspecting their distributions via sorted histograms, and selecting regions to define material classification criteria [S1, unofficial][S2]. It solves the problem of manually mapping high-dimensional data attributes to visual properties by providing an exploratory interface where users dynamically refine selections across different attribute subspaces [S1, unofficial][S2]. Unlike static histogram-based methods, it allows continuous refinement through iteration and supports both direct range selection in 2D projections and high-dimensional neighborhood sculpting [S1, unofficial][S2].

## How it works
The workflow operates in an iterative loop, allowing the user to switch between different attribute definitions and refine the transfer function (TF) incrementally [S1, unofficial]. The core mechanism relies on **sorted histograms**, which maintain their shape when the second attribute changes, enabling consistent visual feedback [S1, unofficial].

### Inputs and Outputs
*   **Inputs:** A multi-dimensional dataset (e.g., scalar field with gradient magnitude, curvature, or other derived attributes); user domain knowledge for initial attribute selection; initial subspace labels (in semi-automatic variants) [S1, unofficial][S2].
*   **Outputs:** A transfer function defined as a product of threshold functions, mapping data points to color and opacity values [S1, unofficial].

### Data Structures
*   **Sorted Histogram:** A 2D histogram where the bins are sorted based on the primary attribute (e.g., intensity) [S1, unofficial]. The secondary attribute is mapped to the vertical axis [S1, unofficial]. The sorting ensures that the visual representation of the primary attribute's distribution remains stable regardless of the secondary attribute chosen [S1, unofficial].
*   **Selection Region:** Defined by a center point $(x_c, y_c)$ and a size $(w, h)$ in the 2D histogram space, or by a set of points in high-dimensional space [S1, unofficial][S2].

### Steps
1.  **Define Attribute:** Select a second attribute for the 2D histogram (e.g., range weight, local variance, gradient magnitude) and choose a suitable histogram type (e.g., sorted) [S1, unofficial].
2.  **Display:** Render the histogram. In exploratory variants, attributes are displayed in sorted histograms [S1, unofficial]. In semi-automatic variants, subspace labels are imported as initial configurations [S2].
3.  **Select Region:** 
    *   *Exploratory:* Perform area selection with one click to set the range center and mouse movements to set the range size in the two dimensions [S1, unofficial].
    *   *Semi-automatic:* Use Lasso selection in multiple dynamic projection views to sculpt TF regions across different subspaces [S2]. Alternatively, perform neighborhood selection around a seed point [S2].
4.  **Refine:** The selected voxels are marked in the histogram, and the boundary of the criterion is shown in the current dimensions [S1, unofficial]. Color and opacity are typically set in a separate control [S1, unofficial].
5.  **Iterate:** Conclude which attribute to study next and restart from Step 1 [S1, unofficial]. In semi-automatic variants, gradually increase the neighborhood radius around a seed point to dynamically generate and interactively adjust the TF [S2].

### Formulas
The TF is generalized into a range selection function $\Theta(x)$ defined as a product of threshold functions $\theta_i(s_i(x))$ with value range $[0.0, 1.0]$ [S1, unofficial]:

$$
\Theta(x) = \prod_{i} \theta_i(s_i(x))
$$

Where:
*   $x$ is the data point.
*   $s_i(x)$ is the value of the $i$-th attribute for point $x$ [S1, unofficial].
*   $\theta_i$ is a threshold function corresponding to the selected region in the histogram for attribute $i$ [S1, unofficial].

### Parameters
*   **Neighborhood Radius:** In semi-automatic design, the radius around a seed point is gradually increased to reveal structures [S2].
*   **Typical Attributes:** Intensity, gradient magnitude, first and second derivatives, range weight, local variance [S1, unofficial][S2].

### Edge Cases and Pitfalls
*   **Dynamic Projections:** Lasso selection in static 2D views may not reach regions in high-dimensional space. Transitioning between multiple views across different subspaces is required to avoid missing structures [S2].
*   **Unidentifiable Structures:** Initial selections (e.g., in PCA views) may not correspond to identifiable structures in the volume visualization, requiring removal of points that reside in different subspaces [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mdtf_design_workflow(dataset, initial_attributes):
    """Iterative MDTF design workflow."""
    thresholds = []
    current_attributes = list(initial_attributes)
    continue_iteration = True

    while continue_iteration:
        primary_attr = current_attributes[0]
        secondary_attr = current_attributes[1] if len(current_attributes) > 1 else current_attributes[0]

        histogram = compute_sorted_histogram(dataset, primary_attr, secondary_attr)
        display_histogram(histogram)

        if current_attributes[0] == "exploratory":
            center, size = get_2d_range_selection(histogram)
        else:
            center, size = get_lasso_or_neighborhood_selection(dataset, secondary_attr)

        thresholds.append(create_threshold_function(center, size))

        next_attr = select_next_attribute(current_attributes)
        if next_attr is None:
            continue_iteration = False
        else:
            current_attributes = next_attr

    def product(values):
        result = 1.0
        for v in values:
            result *= v
        return result

    return lambda x: product(t(x) for t in thresholds)

def compute_sorted_histogram(data, attr1, attr2):
    # Computes 2D histogram sorted by attr1
    return [[0.0] * 100 for _ in range(100)]

def display_histogram(hist):
    # Visualization step
    pass

def get_2d_range_selection(hist):
    # Returns (center_x, center_y), (width, height)
    return (0.0, 0.0), (1.0, 1.0)

def get_lasso_or_neighborhood_selection(data, attr):
    # Returns selection parameters
    return (0.0, 0.0), (1.0, 1.0)

def create_threshold_function(center, size):
    def theta(x):
        return 1.0 if center[0] <= x <= center[0] + size[0] else 0.0
    return theta

def select_next_attribute(current_attrs):
    # Returns next attribute or None to exit
    return None
```

## Subtopics

### Exploratory MDTF Design Process
An iterative process where the user dynamically defines attributes, displays them in sorted histograms, selects regions to define classification criteria, and iterates to continuously refine the MDTF [S1, unofficial]. It allows any type of classifying information to be incorporated uniformly [S1, unofficial].

### Semi-automatic TF design
A variant that imports subspace labels as an initial TF configuration and refines regions via neighborhood selection in high-dimensional attribute space [S2]. It uses Lasso selection in dynamic projection views to sculpt TF regions and gradually increases neighborhood radius around seed points to interactively adjust the TF [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2].
*   **Strengths:** Allows continuous refinement based on user conclusions; any type of classifying information can be incorporated uniformly; sorted histograms maintain shape when changing secondary attributes, aiding consistency [S1, unofficial]. Dynamic projections and Lasso selection allow sculpting in multiple views, reaching high-dimensional regions not visible in a single static 2D view [S2].
*   **Limitations:** Requires user interaction and domain knowledge; initial selections may not correspond to identifiable structures, requiring iterative refinement [S2].
*   **When to use:** When manual TF design is too complex or when exploring high-dimensional data relationships is necessary [S1, unofficial][S2].
*   **When not to use:** When fully automatic, unsupervised generation is required without user iteration [S1, unofficial][S2].

## Background
The concept of multi-dimensional transfer functions was initially proposed by Levoy in 1988, suggesting gradient magnitude as a valuable additional attribute [S1, unofficial]. Kindlmann and Durkin later proposed adding first and second derivatives along the gradient direction, yielding a 3D histogram that separates material boundaries well [S1, unofficial]. The MDTF Design Workflow using sorted histograms was introduced in [S1, unofficial]. The semi-automatic variant using dynamic projections and neighborhood selection was introduced in [S2].

## Sources
[S1] Multi-Dimensional Transfer Function Design Using Sorted Histograms, https://doi.org/10.2312/vg/vg06/001-008, fetched 2026-10-26 (unofficial)
[S2] Multivariate volume visualization through dynamic projections, https://doi.org/10.1109/ldav.2014.7013202, fetched 2026-10-26
