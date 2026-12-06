# Parallel Coordinates with Dimensionality Reduction

Also called: Pradhan et al. interface, Zhao and Kaufman system

## Overview
A user interface technique for multivariate volume visualization that maps volumetric attributes to axes in Parallel Coordinates (PCs), where user-specified values act as control points [S1, unofficial]. It addresses the difficulty of interpreting PCs with a large number of attributes by incorporating dimensionality reduction methods, such as Locally Linear Embedding (LLE), to project arbitrary dimensions into a 2D space for global data investigation and manipulation [S1, unofficial]. It builds on [Continuous Indexed Points for Multivariate Volume Visualization](8878-continuous-indexed-points-for-multivariate-volume-visualizat.md) by providing a global exploration mechanism for the local correlations encoded therein [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Multivariate volume data attributes; user-defined control points for specific attribute values [S1, unofficial].
*   **Output:** A 2D projection of the high-dimensional attribute space allowing for global data investigation [S1, unofficial].

**Data Structures:**
*   **Parallel Coordinates Plot:** A set of parallel axes, one for each volumetric attribute [S1, unofficial].
*   **Control Points:** User-defined values on specific axes [S1, unofficial].
*   **Dimensionality Reduction Projection:** A 2D coordinate space derived from the high-dimensional data using algorithms like LLE or Multidimensional Scaling (MDS) [S1, unofficial].

**Steps:**
1.  **Map Attributes:** Map each volumetric attribute of the dataset to a distinct axis in the Parallel Coordinates plot [S1, unofficial].
2.  **Set Control Points:** The user specifies values for the attributes by placing control points on the corresponding axes [S1, unofficial].
3.  **Global Investigation (Zhao and Kaufman):** Incorporate global data investigation by applying a dimensionality reduction method, specifically Locally Linear Embedding (LLE), to project the arbitrary dimensions of the data into a 2D space [S1, unofficial]. This allows the user to manipulate widgets in the 2D space to explore global correlations [S1, unofficial].
4.  **Alternative Global Investigation (Guo, Xiao, and Yuan):** Use Multidimensional Scaling (MDS) to generate scatter plots for global data investigation [S1, unofficial].

**Formulas:**
*   **LLE (Locally Linear Embedding):** The sources cite Roweis and Saul (2000) for LLE but do not provide the mathematical formulation [S1, unofficial].
*   **MDS (Multidimensional Scaling):** The sources cite Kruskal (1964) for MDS but do not provide the mathematical formulation [S1, unofficial].

**Parameters:**
*   **Dimensionality Reduction Method:** LLE [S1, unofficial] or MDS [S1, unofficial].
*   **Number of Dimensions:** Arbitrary, but PCs are noted as difficult to interpret when a large number of attributes are involved [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Interpretability:** PCs are difficult to interpret when a large number of attributes are involved [S1, unofficial].
*   **Precision:** Not given in the sources [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_parallel_coordinates(attributes):
    """Map each volumetric attribute to an axis in the Parallel Coordinates plot."""
    axes = []
    for attr in attributes:
        axes.append({"name": attr, "control_points": []})
    return axes

def set_control_points(axes, user_values):
    """User specifies values for attributes by placing control points on axes."""
    for attr_name, value in user_values.items():
        for axis in axes:
            if axis["name"] == attr_name:
                axis["control_points"].append(value)
                break

def apply_dimensionality_reduction(data, method="LLE"):
    """Project high-dimensional data into 2D space for global investigation."""
    # Sources do not provide the mathematical formulation or implementation details for LLE or MDS [S1, unofficial]
    if method == "LLE":
        # Locally Linear Embedding projects data to 2D [S1, unofficial]
        projection = []
    elif method == "MDS":
        # Multidimensional Scaling generates scatter plots for global investigation [S1, unofficial]
        projection = []
    else:
        raise ValueError("Unsupported dimensionality reduction method")
    return projection

def visualize(axes, projection):
    """Render the Parallel Coordinates plot and the 2D projection."""
    # Render axes and control points
    # Render 2D projection scatter plot
    pass
```

## Subtopics

### Parallel Coordinates for Performance Visualization
A visualization technique used to present many metrics simultaneously, allowing quick comparison between nodes and outlier spotting, chosen over scatter plots or bar charts to minimize occlusion [S2]. Users can interact by rearranging and scaling the axes and brushing the poly-lines for selection [S2]. Each poly-line in the plot represents the metrics for one frame [S2]. The history of frames kept in the plot is 20 to reduce clutter and overdraw [S2]. Collecting metrics and rendering the plot on one node takes approximately 10 ms for the sort-first approach on five display nodes [S2].

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources [S1, unofficial].
**Measured Performance:** Not given in the sources [S1, unofficial].
**Scaling:** Not given in the sources [S1, unofficial].
**Strengths and Limitations:** Not given in the sources [S1, unofficial].
**When to Use:** Not given in the sources [S1, unofficial].
**When Not to Use:** Not given in the sources [S1, unofficial].

## Background
The concept was introduced by Pradhan, Bartz, and Mueller (2005) as a user interface of Parallel Coordinates where each volumetric attribute is an axis and the specified value is a control point [S1, unofficial]. Zhao and Kaufman (2010) developed a complementary system that incorporates global data investigation using Locally Linear Embedding (LLE) [S1, unofficial]. Guo, Xiao, and Yuan (2011) utilized scatter plots generated by Multidimensional Scaling (MDS) for a similar purpose [S1, unofficial]. The technique is used in the context of multivariate volume visualization to support the definition of multidimensional transfer functions [S1, unofficial].

## Sources
[S1] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S2] Exploratory Performance Analysis and Tuning of Parallel Interactive Volume Visualization on Large Displays, https://doi.org/10.2312/eurovisshort.20151118, fetched 2026-10-26
