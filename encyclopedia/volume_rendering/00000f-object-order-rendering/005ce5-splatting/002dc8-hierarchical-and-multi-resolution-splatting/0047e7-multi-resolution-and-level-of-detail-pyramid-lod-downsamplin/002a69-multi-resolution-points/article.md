# Multi-Resolution Points

Also called: Error-controlled Point Splatting, Reduced Point Cloud Rendering

## Overview
Multi-Resolution Points is a technique to render one large point in place of many small points to reduce rasterization cost and storage [S1, unofficial]. It solves the performance bottleneck of dense point cloud rendering by organizing points into a hierarchy and controlling point size based on volume content and error thresholds [S1, unofficial]. It sets itself apart from standard splatting by dynamically selecting primitive sizes rather than using fixed screen-space radii [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of points $P = \{p_i\}$, each with position, color, opacity, and other attributes.
*   **Output:** A reduced set of splatted points for rendering.

**Data Structures:**
*   **Tree Structure:** Points are organized into a tree (e.g., octree or quadtree) where each node represents a spatial region [S1, unofficial].
*   **Node Properties:** Each node stores a local error metric $E$ used to decide point size [S1, unofficial].

**Steps:**
1.  **Build Hierarchy:** Organize the input points into a tree structure [S1, unofficial].
2.  **Compute Error:** For each internal node, compute a local error metric $E$ quantifying the approximation cost of representing the node's children with the node's aggregate properties [S1, unofficial]. Laur and Hanrahan use RMS error for this purpose [S1, unofficial].
3.  **Traverse and Select:** Traverse the tree [S1, unofficial]. The error threshold controls tree traversal: nodes meeting the threshold are selected as leaves and rendered as single primitives, while others are subdivided [S1, unofficial].
4.  **Aggregate:** When a node is selected, it is rendered as a single representative primitive that replaces the many small points in its region [S1, unofficial].
5.  **Render:** Rasterize the selected points [S1, unofficial].

**Formulas:**
*   $E$: Local error metric quantifying approximation cost [S1, unofficial].
*   $\epsilon$: User-defined error threshold controlling tree traversal [S1, unofficial].

**Parameters:**
*   **Error Threshold ($\epsilon$):** User sets an error threshold to control tree traversal [S1, unofficial]. Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
*   Precision boundaries, degenerate input, and specific tree construction pitfalls are not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_tree(points):
    # Organize points into a tree structure (e.g., octree). Not given in the sources. [G]
    return None

def compute_error(node):
    # Compute local error metric E for a node. Laur and Hanrahan use RMS error [S1, unofficial]. Not given in the sources. [G]
    return 0.0

def traverse_and_select(node, threshold):
    if node.is_leaf():
        return [node]
    error = compute_error(node)
    if error <= threshold:
        return [node]
    selected = []
    for child in node.children:
        selected.extend(traverse_and_select(child, threshold))
    return selected

def aggregate(node):
    # Render one large point in place of many small points [S1, unofficial]
    return node

def render(selected_nodes):
    # Rasterize the selected points as single primitives. Not given in the sources. [G]
    pass

# Main execution
input_points = []  # List of point objects
epsilon = 0.01     # User-defined error threshold
tree = build_tree(input_points)
selected_nodes = traverse_and_select(tree.root, epsilon)
rendered_points = [aggregate(node) for node in selected_nodes]
render(rendered_points)
```

## Subtopics

### [Cloud Impostor Rendering](5125-cloud-impostor-rendering.md)
Cloud Impostor Rendering is a technique to accelerate cloud rendering by replacing geometric particle models with 2D texture impostors, exploiting the lack of high-frequency edges in clouds to tolerate lower resolution textures and frequent updates. It solves the performance bottleneck of particle-based cloud rendering by dynamically generating 2D impostors to accelerate rendering.

### [Cloud Impostor Rendering](5125-cloud-impostor-rendering.md)
A system for representing and progressively displaying complex meshes that combines a multiresolution hierarchy based on bounding spheres with a point-based rendering system.

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Performance:** Welsh '02 reduced 240k points to 90k points using a frequency-space metric [S1, unofficial].
*   **Strengths:** Less rasterization cost due to overlap areas and less storage required [S1, unofficial].
*   **Limitations:** Not given in the sources. [S1, unofficial]

## Background
The concept of using a local error metric to decide on point size was introduced by Laur and Hanrahan using RMS error [S1, unofficial]. Welsh '02 applied a frequency-space metric to control error and determine the size of the splatted point [S1, unofficial]. Points provide a lossless data compression by retaining only a list of relevant points [S1, unofficial].

## Sources
[S1] Volumetric Points - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/volPts.pdf, fetched 2026-10-29 (unofficial)
[S2] Simplified voxel based visualization, https://ojs.uni-miskolc.hu/index.php/psaie/article/view/3824, fetched 2026-10-31
