# Octree Color Quantization

Also called: Octree quantization

## Overview
Octree color quantization is a method for reducing the number of unique colors in an image or voxel dataset by encoding color data into a hierarchical octree structure [S1]. It solves the problem of palette generation by dynamically partitioning the RGB color space based on input colors, allowing the tree size to be constrained to a specific number of palette entries [S1]. The algorithm adapts to the input distribution by pruning less significant branches when the desired number of palette colors is exceeded [S1].

## How it works
**Inputs:** A list of RGB color values [S1].
**Outputs:** A palette of representative colors and a mapping from original colors to palette indices [S1].

**Data Structures:**
The core data structure is an octree. Each node contains:
- `children`: An array of 8 references to child nodes (one for each octant) [G].
- `color_sum`: A 3-component vector (R, G, B) accumulating the sum of colors in the subtree [G].
- `count`: An integer representing the number of colors in the subtree [G].
- `is_leaf`: A boolean flag indicating if the node is a leaf [G].
- `parent`: A reference to the parent node, used during tree reduction [G].

**Parameters:**
- `max_depth`: The maximum depth of the octree. The sources specify a depth of 9 levels [S1].
- `target_palette_size`: The desired number of colors in the final palette [G].

**Algorithm Steps:**
1. **Tree Construction:** For each input color $C = (r, g, b)$, start at the root node [G]. Iterate from the most significant bit (MSB) to the least significant bit (LSB) of the color components [S1]. The sources specify a tree depth of 9, implying 3 bits per color channel for 8-bit input [S1]. At each level, determine the child index using the current bit significance of $r$, $g$, and $b$ [S1]. The formula for the index is $i = 4r + 2g + b$ [S1]. If the child node does not exist, create it [G]. Update the node's color sum and count [G]. Move to the child node [G]. At the bottom level, the node is a leaf [G]. Leaf nodes accrue color data not represented higher in the tree and initially contain single bits of data [S1].
2. **Tree Reduction:** If the number of leaf nodes exceeds the desired palette size, the tree size can be continually reduced by seeking out a bottom-level node and averaging its bit data up into a leaf node, pruning part of the tree [S1]. Repeat until the leaf count matches the target [G].
3. **Color Extraction:** Once sampling is complete, explore all routes in the tree down to the leaf nodes, taking note of the bits along the way, to yield approximately the required number of colors [S1]. Final colors can be chosen at the centroid of all colors in each octree bin, or at the center of the octree bin; the latter has very little effect on the visual result compared to the centroid [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OctreeNode:
    def __init__(self, depth=0, parent=None):
        self.depth = depth
        self.parent = parent
        self.children = [None] * 8
        self.color_sum = [0, 0, 0]
        self.count = 0
        self.is_leaf = False

def get_child_index(r_bit, g_bit, b_bit):
    return 4 * r_bit + 2 * g_bit + b_bit

def insert(root, r, g, b, max_depth):
    node = root
    node.color_sum[0] += r
    node.color_sum[1] += g
    node.color_sum[2] += b
    node.count += 1
    for bit_pos in range(max_depth):
        shift = 7 - bit_pos
        r_bit = (r >> shift) & 1
        g_bit = (g >> shift) & 1
        b_bit = (b >> shift) & 1
        idx = get_child_index(r_bit, g_bit, b_bit)
        if node.children[idx] is None:
            node.children[idx] = OctreeNode(depth=node.depth + 1, parent=node)
        node = node.children[idx]
        node.color_sum[0] += r
        node.color_sum[1] += g
        node.color_sum[2] += b
        node.count += 1
    node.is_leaf = True

def prune_leaves(root, target_count):
    leaves = []
    def collect_leaves(node):
        if node.is_leaf:
            leaves.append(node)
            return
        for child in node.children:
            if child:
                collect_leaves(child)
    collect_leaves(root)
    leaves.sort(key=lambda x: x.count)
    while len(leaves) > target_count:
        leaf = leaves.pop(0)
        if leaf.parent:
            parent = leaf.parent
            parent.color_sum = [parent.color_sum[i] + leaf.color_sum[i] for i in range(3)]
            parent.count += leaf.count
            parent.is_leaf = True
            parent.children = [None] * 8
            for i, c in enumerate(parent.children):
                if c is leaf:
                    parent.children[i] = None
                    break
        leaf.is_leaf = False
        leaf.children = [None] * 8
        leaves = []
        collect_leaves(root)
        leaves.sort(key=lambda x: x.count)

def extract_palette(root):
    palette = []
    def traverse(node):
        if node.is_leaf:
            if node.count > 0:
                avg_r = node.color_sum[0] / node.count
                avg_g = node.color_sum[1] / node.count
                avg_b = node.color_sum[2] / node.count
                palette.append((avg_r, avg_g, avg_b))
            return
        for child in node.children:
            if child:
                traverse(child)
    traverse(root)
    return palette
```

**Edge Cases and Pitfalls:**
- **Precision:** Using integer arithmetic for color sums can lead to overflow for large inputs; floating-point accumulation is recommended [G].
- **Boundary Conditions:** If the input has fewer unique colors than `target_palette_size`, the tree will have fewer leaves than requested; the algorithm returns all available leaves [G].
- **Bit Selection:** The sources specify using the most significant bits; ignoring less significant bits reduces tree size but may introduce quantization error [S1].

## Operating characteristics
- **Time Complexity:** Building the tree is $O(N \cdot D)$, where $N$ is the number of input colors and $D$ is the depth (9) [G]. Pruning is $O(L \log L)$ or $O(L)$ depending on implementation, where $L$ is the number of leaves [G]. Extraction is $O(L)$ [G].
- **Memory Complexity:** The tree size is bounded by the number of nodes, which is limited by the tree depth and pruning [G]. It is highly memory efficient compared to storing all unique colors [S1].
- **Strengths:** The algorithm is highly memory efficient because the tree's size can be limited [S1].
- **Limitations:** Fixed depth limits resolution; pruning strategy affects quality; not suitable for real-time streaming without careful buffer management [G].

## Background
The octree color quantization algorithm was invented by Gervautz and Purgathofer in 1988 [S1]. It was developed as a method to reduce the number of colors in an image by encoding color data as an octree up to nine levels deep [S1]. Octrees are used because $2^3=8$ and there are three color components in the RGB system [S1].

## Sources
[S1] Octree, https://en.wikipedia.org/wiki/Octree, fetched 2026-10-26
