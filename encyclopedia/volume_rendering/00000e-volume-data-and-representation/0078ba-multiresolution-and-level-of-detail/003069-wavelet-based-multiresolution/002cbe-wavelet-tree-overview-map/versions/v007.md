# Wavelet Tree Overview Map

Also called: Overview Map Visualization

## Overview
The Wavelet Tree Overview Map is a visualization technique that projects the hierarchical structure of a wavelet tree onto a 2D triangular frame to provide an instant overview of error distribution across all levels of detail (LOD) [S1]. It solves the problem of navigating complex multiresolution volume data by allowing users to identify regions requiring refinement or coarsening based on visual error cues [S1]. Unlike sibling methods such as the [Treemap Visualization for Active Nodes](1802-projecting-detail-coefficients.md) or global compression oracles, the Overview Map displays the entire tree structure simultaneously, serving as a starting point for local LOD adjustments [S1].

## How it works
**Inputs:**
*   A wavelet tree representing the volume data, where each node contains an error value [S1].
*   The current Level of Detail (LOD) selection, defined as a cut through the tree [S1].

**Outputs:**
*   A 2D triangular visualization where the apex represents the root and the base represents the leaves [S1].
*   Color-coded regions indicating error magnitude [S1].
*   A highlighted path representing the current LOD [S1].

**Data Structures:**
*   Not given in the sources.

**Steps:**
1.  **Frame Construction:** Draw an equilateral triangle frame where the apex represents the root of the wavelet tree and the base represents all leaf nodes [S1].
2.  **Level Mapping:** Draw equal-distance horizontal line segments within the triangle frame to depict different intermediate tree levels [S1].
3.  **Node Positioning:** Map each wavelet tree node to a point on the horizontal line segment corresponding to its tree level [S1]. Arrange all nodes at the same level equidistantly from left to right on their respective line segment [S1]. This mapping is performed in data space, independent of the run-time volume orientation [S1].
4.  **Error Transformation:** To better utilize colors for hierarchies with large error ranges, transform the error values $E$ into square root or logarithmic values before linearly mapping them to colors [S1].
    $$ E' = \sqrt{E} \quad \text{or} \quad E' = \log(E) $$
5.  **Color Mapping:** Linearly map the transformed error values to a color gradient, assigning red colors to high errors and violet colors to low errors [S1].
6.  **Triangle Fan Filling:** Fill the triangle frame by drawing small triangle fans representing all parent-child branches of the wavelet tree [S1].
7.  **Hole Filling:** Identify "holes" (quads) formed between neighboring parent nodes and their adjacent children, specifically a quad formed by two neighboring parent nodes ($V_1, V_4$) and their adjacent children ($V_2, V_3$) [S1]. Fill these quads with colors linearly interpolated from the four vertices to prevent a fractal appearance that hinders error observation [S1].
8.  **LOD Highlighting:** Highlight the current LOD as a cut through the triangle frame [S1]. Draw each node along the cut as a small square indicating its point location [S1]. Connect these points following the depth-first-search (DFS) order [S1].

**Parameters:**
*   Color gradient range: Red for high errors, violet for low errors [S1].
*   Error transformation: Square root or logarithmic scaling for large error ranges [S1].

**Edge Cases and Pitfalls:**
*   **Holes:** Filling only triangle fans leaves quads between neighboring parent nodes empty, creating a fractal appearance that obscures error distribution [S1]. These must be explicitly filled with interpolated colors [S1].
*   **Color Indistinguishability:** If error values are similar, colors may be indistinguishable [S1]. Using transformed error values (sqrt/log) helps mitigate this issue [S1].

## Subtopics

### Treemap Visualization for Active Nodes
A space-filling method using recursively subdivided display areas (alternating vertical/horizontal subdivisions) to present hierarchical information via visual attributes like color and size of bounding rectangles [S1]. Unlike the Overview Map which shows all nodes, the Treemap displays only the nodes in the current LOD (active nodes) to avoid clutter and sub-pixel resolution issues [S1]. The spatial arrangement is deduced from the tree level and ordinal among siblings [S1]. Error is color-coded, and level is size-coded [S1]. If colors are indistinguishable due to small error tolerances, an alternate error metric can be used: the difference between the parent and child nodes' error values, excluding the maximum error value of the child nodes [S1].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Provides an instant overview of error distribution in the whole wavelet tree; guides users in navigating the hierarchy and selecting a proper LOD; independent of run-time volume orientation [S1].
*   **Limitations:** The fractal appearance of unfilled holes hinders error observation; small error tolerances can lead to indistinguishable colors [S1].
*   **When to use:** When an initial global overview of error distribution is needed to guide local LOD adjustments [S1].
*   **When not to use:** When detailed inspection of active nodes is required, or when sub-pixel resolution issues make the Overview Map ineffective (use Treemap instead) [S1].

## Background
The Wavelet Tree Overview Map was introduced as part of a Hierarchical Navigation Interface for volume rendering [S1]. It addresses the need for effective LOD selection in multiresolution volume rendering by providing a visual summary of approximation errors [S1]. The method builds on the [Wavelet Tree](5390-wavelet-tree.md) structure to enable coordinated brushing and linking for local LOD adjustments [S1].

## Sources
[S1] Hierarchical Navigation Interface: Leveraging Multiple Coordinated Views, https://academicweb.nd.edu/~cwang11/papers/iv05-hni.pdf, fetched 2026-10-30
[S2] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
