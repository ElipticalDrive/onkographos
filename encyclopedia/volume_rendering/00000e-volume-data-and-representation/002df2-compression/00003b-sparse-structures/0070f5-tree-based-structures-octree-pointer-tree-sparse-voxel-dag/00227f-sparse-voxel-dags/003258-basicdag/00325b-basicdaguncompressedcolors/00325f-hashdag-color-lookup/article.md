# HashDAG Color Lookup

## Overview
HashDAG Color Lookup is a GPU kernel that retrieves the color for a pixel by traversing the geometry DAG path and looking up the color in a separate color DAG [S1, unofficial]. It builds on [BasicDAGUncompressedColors](6741-basicdaguncompressedcolors.md) by using the ordinal count of leaves to index into a flat color array, allowing for efficient color retrieval during ray traversal without storing colors directly in the geometry nodes [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** `pathsSurface` (geometry traversal paths), `colorsSurface` (output buffer), `traceParams` (configuration including debug modes and tree levels) [S1, unofficial].
- **Outputs:** Updated `colorsSurface` with the computed color for each pixel [S1, unofficial].

**Data Structures:**
- `ColorLeaf`: A structure containing a `StaticArray<uint32>` named `colors` [S1, unofficial].
- `UncompressedColor`: A wrapper struct for the retrieved color value [S1, unofficial].

**Parameters:**
- `traceParams`: Contains `pathsSurface`, `colorsSurface`, `toolInfo`, `debugColors`, and `debugColorsIndexLevel` [S1, unofficial].
- `leaf_level`: The depth threshold where geometry leaves are encountered [S1, unofficial].
- `color_tree_levels`: The number of levels in the separate color tree [S1, unofficial].

**Steps:**
1. Calculate pixel coordinates and return if outside bounds [S1, unofficial].
2. Load the path from `pathsSurface`; if null, set the default color `(187, 242, 250)` and return [S1, unofficial].
3. Initialize traversal: `level=0`, `nodeIndex=root`, `colorNodeIndex=0`, `colorLeaf=default` [S1, unofficial].
4. Loop while `level < leaf_level`:
    a. Increment `level` [S1, unofficial].
    b. Get the current node and its `childMask` [S1, unofficial].
    c. Determine the child index from the path [S1, unofficial].
    d. If the child is not in `childMask`, set the magenta color `(0xFF00FF)` and return [S1, unofficial].
    e. If `level-1 < color_tree_levels`, update `colorNodeIndex` and retrieve `colorLeaf` if at the final color tree level [S1, unofficial].
    f. Handle debug colors: Index, Position, ColorTree, ColorBits, MinColor, MaxColor, Weight [S1, unofficial].
    g. If at leaf level, count preceding leaves to determine `nof_leaves` [S1, unofficial].
    h. Update `nodeIndex` to the child [S1, unofficial].
5. If `colorLeaf` is invalid or the index is out of range, set an invalid color and return [S1, unofficial].
6. Get the compressed color from `colorLeaf` using `nof_leaves` [S1, unofficial].
7. Extract the final color based on debug mode or use the default color [S1, unofficial].
8. Write the color to `colorsSurface` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hash_dag_color_lookup(paths_surface, colors_surface, trace_params):
    paths = paths_surface
    colors = colors_surface
    debug_colors = trace_params.debug_colors
    debug_colors_index_level = trace_params.debug_colors_index_level
    leaf_level = trace_params.leaf_level
    color_tree_levels = trace_params.color_tree_levels
    root = trace_params.root
    default_color = (187, 242, 250)
    magenta_color = (0xFF, 0x00, 0xFF)
    invalid_color = (0, 0, 0)

    def compute_debug_color(node, child_index, level, debug_index_level):
        return (level * 255 // leaf_level, child_index * 255 // 8, 128)  # [G]

    def count_preceding_leaves(path):
        return path.leaf_count_prefix  # [G]

    def is_valid_color_leaf(leaf):
        return leaf is not None and hasattr(leaf, 'colors')

    def decompress_color(compressed):
        return (compressed & 0xFF, (compressed >> 8) & 0xFF, (compressed >> 16) & 0xFF)  # [G]

    for x, y in paths.pixel_coordinates:
        # 1. Calculate pixel coordinates and return if outside bounds
        if x < 0 or x >= paths.width or y < 0 or y >= paths.height:
            continue

        # 2. Load path from pathsSurface; if null, set default color and return
        path = paths.get_path(x, y)
        if path is None:
            colors.set(x, y, default_color)
            continue

        # 3. Initialize traversal
        level = 0
        node_index = root
        color_node_index = 0
        color_leaf = default_color
        nof_leaves = 0

        # 4. Loop while level < leaf_level
        while level < leaf_level:
            level += 1
            node = nodes[node_index]
            child_mask = node.child_mask
            child_index = path.get_child_index(level)

            # If child not in childMask, set magenta color and return
            if not (child_mask & (1 << child_index)):
                colors.set(x, y, magenta_color)
                break

            # If level-1 < color_tree_levels, update colorNodeIndex
            if level - 1 < color_tree_levels:
                color_node_index = (color_node_index << 3) | child_index  # [G]
                # Get colorLeaf if at final color tree level
                if level - 1 == color_tree_levels - 1:
                    color_leaf = color_dag[color_node_index]

            # Handle debug colors
            if debug_colors:
                debug_color = compute_debug_color(node, child_index, level, debug_colors_index_level)
                colors.set(x, y, debug_color)
                break

            # If at leaf level, count preceding leaves to determine nof_leaves
            if level == leaf_level:
                nof_leaves = count_preceding_leaves(path)

            # Update nodeIndex to child
            node_index = node.children[child_index]

        # 5. If colorLeaf invalid or index out of range, set invalid color and return
        if color_leaf is None or not is_valid_color_leaf(color_leaf) or nof_leaves < 0 or nof_leaves >= len(color_leaf.colors):
            colors.set(x, y, invalid_color)
            continue

        # 6. Get compressed color from colorLeaf using nof_leaves
        compressed_color = color_leaf.colors[nof_leaves]

        # 7. Extract final color based on debug mode or default color
        final_color = decompress_color(compressed_color) if not debug_colors else debug_color

        # 8. Write color to colorsSurface
        colors.set(x, y, final_color)
```

**Edge Cases and Pitfalls:**
- **Null Path:** If the path is null, a default color is returned [S1, unofficial].
- **Missing Child:** If a child is not in the `childMask`, a magenta color is returned [S1, unofficial].
- **Invalid Color Leaf:** If the `colorLeaf` is invalid or the index is out of range, an invalid color is returned [S1, unofficial].
- **Debug Modes:** Debug modes can override the final color, requiring careful handling to ensure the correct debug information is displayed [S1, unofficial].

## Subtopics

### Color Lookup Table Assembly
A process to assemble a color lookup table on CPU and GPU by assigning colors to source leaf nodes in the DAG and traversing all remaining nodes in parallel [S2]. For each node, data is fetched from its children and one interpolation is performed [S2]. The execution time is measured by averaging 1,000 repetitions [S2].

## Operating characteristics
Not given in the sources.

## Background
The implementation is available in the HashDAG repository [S1, unofficial]. The color lookup table assembly method is described in "The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms" [S2].

## Sources
[S1] Phyronnaz/HashDAG, https://github.com/Phyronnaz/HashDAG, fetched 2026-10-26 (unofficial)
[S2] The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms, https://doi.org/10.1109/tvcg.2020.3030451, fetched 2026-10-26
