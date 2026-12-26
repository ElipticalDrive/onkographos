# Octree Splatting
## Overview
Octree Splatting is a hierarchical object-order volume rendering technique that renders non-leaf octree nodes as single primitives to accelerate the visualization of dense volumetric data [S1, unofficial][S2, book]. It distinguishes itself from standard splatting by actively utilizing internal tree nodes as renderable kernels, rather than restricting them to occlusion culling [S1, unofficial][S2, book].

## How it works
**Inputs:** A volume dataset organized into an octree structure [G].
**Outputs:** A 2D image composed of splatted primitives [G].

**Data Structures:**
Each octree node stores the children's average value and an error metric based on the standard deviation of the children's values [S1, unofficial][S2, book].

**Algorithm Steps:**
1. **Tree Construction:** Build the octree from the input volume [G].
2. **Node Selection:** Traverse the octree from the root [G]. For each node, compare its pre-computed error metric against a user-defined pre-set threshold [S1, unofficial][S2, book]. If the error is below the threshold, the node is selected as a leaf for rendering [S1, unofficial][S2, book]. Otherwise, recurse to its children [G].
3. **Primitive Approximation:** When a non-leaf node is selected, it is approximated by a single kernel (splat) [S1, unofficial][S2, book]. The footprint radius of the splat is set to twice the radius of the kernels of its immediate children, giving rise to a magnified footprint [S1, unofficial][S2, book].
4. **Compositing:** Render the selected splats using standard alpha blending or accumulation techniques [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_and_splat(node, error_threshold, child_kernel_radius):
    # Step 2: Node Selection
    if node.error_metric <= error_threshold:
        # Step 3: Primitive Approximation
        splat_radius = 2.0 * child_kernel_radius
        # Render splat with node position, calculated radius, and average value
        render_splat(node.position, splat_radius, node.average_value)
    else:
        for child in node.children:
            traverse_and_splat(child, error_threshold, child_kernel_radius)
```

**Parameters:**
* Pre-set error threshold for node selection. Typical numerical values are not given in the sources.

**Edge Cases and Pitfalls:** Not given in the sources.

## Subtopics

### [Adaptive Hierarchical Splatting with View-Dependent LOD](15498-adaptive-hierarchical-splatting-with-view-dependent-lod.md)
A rendering method for non-uniform volumetric data that uses a hierarchical structure (octree or adaptive tree) to select levels of detail (LOD) based on a screen-space error metric, allowing for interactive navigation and progressive refinement. It sets itself apart from standard octree splatting by using a fixed linear footprint for conservative LOD culling and non-uniform elliptical splats for leaf nodes to preserve local data distribution details.

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Requires storing the octree structure plus the average and error metric for each node [G].
* **Strengths:** Not given in the sources.
* **Limitations:** Not given in the sources.
* **When to use:** Not given in the sources.
* **When not to use:** Not given in the sources.

## Background
The method was proposed by Laur and Hanrahan [S1, unofficial][S2, book]. It is based on the idea that non-leaf nodes in an octree can be approximated by kernels with a radius twice that of their children, providing a magnified footprint that represents the aggregate data of the subtree [S1, unofficial][S2, book]. This approach contrasts with other hierarchical methods that use internal nodes only for occlusion culling [S1, unofficial][S2, book].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
