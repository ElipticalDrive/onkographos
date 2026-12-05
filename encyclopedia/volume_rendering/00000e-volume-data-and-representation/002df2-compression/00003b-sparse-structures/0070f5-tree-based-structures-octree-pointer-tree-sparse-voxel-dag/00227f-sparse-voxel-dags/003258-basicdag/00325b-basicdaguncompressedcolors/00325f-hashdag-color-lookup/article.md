# HashDAG Color Lookup


## Overview
A GPU kernel that retrieves the color for a pixel by traversing the DAG path and looking up the color in a separate color DAG [S1, unofficial]. It builds on [BasicDAGUncompressedColors](6741-basicdaguncompressedcolors.md) by utilizing the parent's traversal and color lookup mechanisms.

## How it works
**Inputs and Outputs:**
- `pathsSurface`: Input texture containing traversal paths for each pixel [S1, unofficial].
- `colorsSurface`: Output texture where the final color is written [S1, unofficial].
- `traceParams`: Configuration object containing `pathsSurface`, `colorsSurface`, `toolInfo`, `debugColors`, and `debugColorsIndexLevel` [S1, unofficial].

**Parameters:**
- `leaf_level`: The depth at which leaves are considered final [S1, unofficial].
- `color_tree_levels`: The depth up to which the color tree is explicitly traversed before indexing into the flat array [S1, unofficial].
- Default background color: `(187, 242, 250)` [S1, unofficial].
- Error color: `0xFF00FF` (Magenta) [S1, unofficial].

**Steps:**
1. Calculate pixel coordinates $(x, y)$ and return if outside image bounds [S1, unofficial].
2. Load the path from `pathsSurface` at $(x, y)$ [S1, unofficial].
3. If the path is null, set the output color to the default background color $(187, 242, 250)$ and return [S1, unofficial].
4. Initialize traversal variables: `level = 0`, `nodeIndex = root`, `colorNodeIndex = 0`, `colorLeaf = default` [S1, unofficial].
5. Loop while `level < leaf_level` [S1, unofficial].
6. Increment `level`, get the current node and its `childMask`, and determine the `childIndex` from the path for the current level [S1, unofficial].
7. If the child is not in `childMask`, set the output color to Magenta (`0xFF00FF`) and return [S1, unofficial].
8. If `level - 1 < color_tree_levels`, update `colorNodeIndex` to point to the child node in the color tree [S1, unofficial].
9. If `level - 1 == color_tree_levels - 1` (final color tree level), retrieve the `colorLeaf` from the color tree structure [S1, unofficial].
10. Handle debug colors if `debugColors` is true: depending on `debugColorsIndexLevel`, return specific debug values such as Index, Position, ColorTree, ColorBits, MinColor, MaxColor, or Weight [S1, unofficial].
11. If `level == leaf_level`, count the number of preceding leaves (`nof_leaves`) to determine the index in the flat color array [S1, unofficial].
12. Update `nodeIndex` to the child node for the next iteration [S1, unofficial].
13. After the loop, if `colorLeaf` is invalid or the calculated index is out of range, set the output color to an invalid color indicator and return [S1, unofficial].
14. Get the compressed color from `colorLeaf` using `nof_leaves` as the index into the flat array [S1, unofficial].
15. Extract the final color based on debug mode or use the default color [S1, unofficial].
16. Write the final color to `colorsSurface` at $(x, y)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hash_dag_color_lookup(x, y, width, height, paths_surface, colors_surface, trace_params):
    if x < 0 or x >= width or y < 0 or y >= height:
        return
    path = paths_surface[x][y]
    if path is None:
        colors_surface[x][y] = (187, 242, 250)
        return
    level = 0
    node_index = 0
    color_node_index = 0
    color_leaf = None
    while level < trace_params['leaf_level']:
        level += 1
        child_mask = paths_surface.get_node_child_mask(node_index, level - 1)
        child_index = path.get_child_index(level)
        if not (child_mask & (1 << child_index)):
            colors_surface[x][y] = (0xFF, 0x00, 0xFF)
            return
        if level - 1 < trace_params['color_tree_levels']:
            color_node_index = color_node_index * 8 + child_index
            if level - 1 == trace_params['color_tree_levels'] - 1:
                color_leaf = trace_params['color_tree'][color_node_index]
        if trace_params['debug_colors']:
            debug_color = trace_params.get_debug_color(level, child_index, node_index, color_leaf)
            colors_surface[x][y] = debug_color
            return
        if level == trace_params['leaf_level']:
            nof_leaves = path.count_preceding_leaves()
        node_index = node_index * 8 + child_index
    if color_leaf is None or not color_leaf.is_valid():
        colors_surface[x][y] = (0, 0, 0)
        return
    if nof_leaves < 0 or nof_leaves >= len(color_leaf.colors):
        colors_surface[x][y] = (0, 0, 0)
        return
    compressed_color = color_leaf.colors[nof_leaves]
    final_color = decompress_color(compressed_color)
    colors_surface[x][y] = final_color

# Helper definitions (standard operations not detailed in sources)
def decompress_color(c): return c # Standard decompression logic
```

## Subtopics

### Color Lookup Table Assembly
A process to assemble a color lookup table on CPU and GPU by assigning colors to source leaf nodes in the DAG and traversing all remaining nodes in parallel [S2]. For each node in the DAG, it fetches data from its children and performs one interpolation [S2]. The evaluation measures the execution time of 1,000 repetitions and reports the average time of one repetition [S2].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Phyronnaz/HashDAG, https://github.com/Phyronnaz/HashDAG, fetched 2026-10-26 (unofficial)
[S2] The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms, https://doi.org/10.1109/tvcg.2020.3030451, fetched 2026-10-26
