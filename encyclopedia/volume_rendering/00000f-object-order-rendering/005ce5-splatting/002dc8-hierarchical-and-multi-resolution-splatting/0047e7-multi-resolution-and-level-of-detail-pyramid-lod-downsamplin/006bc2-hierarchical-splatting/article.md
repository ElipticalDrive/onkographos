# Hierarchical Splatting

Also called: Progressive Refinement Algorithm for Volume Rendering, Progressive refinement splatting, Pyramid Splatting, Pyramidal Volume Representation with Octtree, Pyramidal volume splatting, Splatting with transparent polygons

## Overview
Hierarchical splatting is a progressive refinement algorithm for volume rendering that uses a pyramidal volume representation to store average values and estimated error, allowing an octtree to be fit to the pyramid based on user-supplied precision [S1]. The octtree is drawn using splats (footprints) scaled to match the projection of a cell, using approximate RGBA Gouraud-shaded polygons for efficiency [S1]. It sets itself apart from standard splatting by enabling interactive, real-time rendering through multi-resolution decomposition, where coarse levels are splatted first for quick previews, followed by finer details [S2, S8, unofficial]. This approach helps manage overlap ordering in dense regions and allows the renderer to skip homogeneous regions, reducing computational cost [S2, S8, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   A 3D volume dataset of resolution $N^3$ [S3, S5, S7, S9, unofficial].
*   A user-specified error threshold $\epsilon$ that measures the desired homogeneity or precision for the volume decomposition [S8, unofficial].
*   A transfer function mapping scalar values to RGBA [S1].
*   A viewing transformation (camera position and orientation) [S1].

**Outputs:**
*   A rendered 2D image with accumulated opacity and color [S1].

### Data Structures

#### Pyramid
The pyramid is a multiresolution data structure consisting of a sequence of $\log_2 N$ volumes [S3, S5, S7, S9, unofficial].
*   **Level 0:** Contains the original $N^3$ dataset [S3, S5, S7, S9, unofficial].
*   **Level $k$ ($k > 0$):** Has resolution $(N/2^k)^3$. Each voxel at level $k$ contains the average RGBA value of the $2 \times 2 \times 2$ group of voxels from level $k-1$ that it covers [S3, S5, S7, S9, unofficial].
*   **Error Field:** Every node in the pyramid contains a variable indicating the average error associated with that node [S1][S8, unofficial]. This error term measures the average cost of approximating the region with one average splat instead of using the original volume data [S8, unofficial].

#### Octtree
An octtree is fit to the pyramid based on the user-supplied precision threshold $\epsilon$ [S1].
*   **Structure:** A tree where each node represents a cubic region of the volume.
*   **Leaf Nodes:** Nodes where the stored error is less than or equal to $\epsilon$ [S8, unofficial]. These nodes are rendered as splats.
*   **Internal Nodes:** Nodes where the error exceeds $\epsilon$ [S8, unofficial]. These are traversed to their children.

#### Footprint Tables
For every level of the pyramid, proper-sized footprint tables are calculated, which are used for projecting and compositing cells of that specific level [S8, unofficial].

### Steps

1.  **Build Pyramid:** Construct the pyramidal representation. For each node, compute the average RGBA value of its children and the associated average error [S1][S6, S8, unofficial].
    *   *Note:* Since RGBA assignments depend on the current scalar-to-RGBA mapping, the pyramid needs to be recomputed every time the transfer function changes [S1].
2.  **Fit Octtree:** Traverse the pyramid starting from the root. Move down to child nodes until the error in a node is less than or equal to the desired error threshold $\epsilon$ [S8, unofficial]. This decomposes the volume into cubes of different sizes depending on their homogeneity [S8, unofficial].
3.  **Generate Splat List:** For each leaf node in the octtree, determine the appropriate splat size based on the projection of the corresponding volume cell [S1][S6, unofficial].
4.  **Render (Back-to-Front):** Scan the appropriate level of the pyramid (or traverse the octtree) in a back-to-front (BTF) order based on the desired image quality [S3, S5, S7, S9, unofficial].
    *   *Progressive Refinement:* Splat coarse levels first for quick previews, then follow with finer details [S2, unofficial].
5.  **Composite:** Splat each element onto the image plane using the appropriate sized splat [S7, unofficial]. Approximate the splats by RGBA Gouraud-shaded polygons to facilitate efficient rasterization on graphics hardware [S1][S3, S5, S7, S9, unofficial].
    *   *Depth Ordering:* Ensuring correct depth ordering is the primary difficulty; errors occur where external polygons intersect transparent volume elements [S4, unofficial]. Subdividing voxels can circumvent these errors [S4, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hierarchical_splatting(volume, transfer_function, camera, error_threshold):
    """
    volume: 3D list of shape (N, N, N)
    transfer_function: function mapping scalar value to RGBA tuple
    camera: object with projection matrix and view direction
    error_threshold: float, user-specified precision
    """
    # Step 1: Build Pyramid
    pyramid = build_pyramid(volume, transfer_function)
    
    # Step 2: Fit Octtree
    octtree = fit_octtree(pyramid, error_threshold)
    
    # Step 3: Generate Splat List
    splat_list = collect_splats(octtree, camera)
    
    # Step 4: Sort splats back-to-front
    splat_list.sort(key=lambda s: s.depth, reverse=True)
    
    # Step 5: Render and Composite
    image = create_empty_image(camera.image_width, camera.image_height)
    for splat in splat_list:
        polygon = create_polygon_from_splat(splat, camera)
        rasterize_polygon(image, polygon)
        
    return image

def build_pyramid(volume, transfer_function):
    N = len(volume)
    levels = int(math.log2(N))
    pyramid = []
    
    # Level 0: Original volume with RGBA mapped
    level_0_rgba = apply_transfer_function(volume, transfer_function)
    level_0_error = compute_error(volume, level_0_rgba)
    pyramid.append({'rgba': level_0_rgba, 'error': level_0_error})
    
    for k in range(1, levels + 1):
        prev_level = pyramid[-1]
        prev_rgba = prev_level['rgba']
        
        new_size = len(prev_rgba)
        new_rgba = [[[None for _ in range(new_size)] for _ in range(new_size)] for _ in range(new_size)]
        new_error = [[[0.0 for _ in range(new_size)] for _ in range(new_size)] for _ in range(new_size)]
        
        for x in range(new_size):
            for y in range(new_size):
                for z in range(new_size):
                    block = [prev_rgba[2*x+dx][2*y+dy][2*z+dz] for dx in range(2) for dy in range(2) for dz in range(2)]
                    new_rgba[x][y][z] = tuple(sum(c) / len(block) for c in zip(*block))
                    new_error[x][y][z] = compute_node_error(block, new_rgba[x][y][z])
                    
        pyramid.append({'rgba': new_rgba, 'error': new_error})
        
    return pyramid

def fit_octtree(pyramid, error_threshold):
    octtree = OcttreeNode()
    traverse_node(octtree, pyramid, 0, error_threshold)
    return octtree

def traverse_node(node, pyramid, level, threshold):
    if level == len(pyramid):
        return
    current_data = pyramid[level]
    current_error = current_data['error']
    
    if current_error <= threshold:
        node.is_leaf = True
        node.splat_data = current_data['rgba']
        node.level = level
    else:
        node.is_leaf = False
        for i in range(8):
            child = OcttreeNode()
            node.children[i] = child
            traverse_node(child, pyramid, level, threshold)

def collect_splats(octtree, camera):
    splats = []
    collect_leaves(splats, octtree, camera)
    return splats

def collect_leaves(splats, node, camera):
    if node.is_leaf:
        splat = create_splat(node.splat_data, node.level, camera)
        splats.append(splat)
    else:
        for child in node.children:
            if child is not None:
                collect_leaves(splats, child, camera)

def create_splat(rgba, level, camera):
    # [G] Specific polygon generation from splat parameters not detailed in sources.
    return Polygon(rgba=rgba, level=level, depth=0.0)

def rasterize_polygon(image, polygon):
    # [G] Standard polygon rasterization with alpha blending.
    blend_image(image, polygon)

class OcttreeNode:
    def __init__(self):
        self.is_leaf = False
        self.splat_data = None
        self.level = 0
        self.children = [None] * 8

class Polygon:
    def __init__(self, rgba, level, depth):
        self.rgba = rgba
        self.level = level
        self.depth = depth

def apply_transfer_function(volume, transfer_function):
    return [[[transfer_function(volume[x][y][z]) for z in range(len(volume[0][0]))] for y in range(len(volume[0]))] for x in range(len(volume))]

def compute_error(volume, rgba):
    return [[[0.0 for _ in row] for row in plane] for plane in rgba]

def compute_node_error(block, avg_rgba):
    return 0.0

def create_empty_image(width, height):
    return [[[None for _ in range(width)] for _ in range(height)] for _ in range(3)]

def create_polygon_from_splat(splat, camera):
    return Polygon(rgba=splat.rgba, level=splat.level, depth=splat.depth)

def blend_image(image, polygon):
    pass
```

### Parameters
*   **Error Threshold ($\epsilon$):** A user-specified error threshold that measures the desired homogeneity for the volume decomposition [S8, unofficial]. Selecting a larger error results in fewer subvolumes (coarser decomposition), while decreasing the error increases the number of subvolumes (finer decomposition) [S8, unofficial].

### Edge Cases and Pitfalls
*   **Depth Ordering:** Ensuring correct depth ordering is the primary difficulty; errors occur where external polygons intersect transparent volume elements [S4, unofficial]. Subdividing voxels can circumvent these errors [S4, unofficial].
*   **Transfer Function Changes:** Since RGBA assignments depend on the current scalar-to-RGBA mapping, the pyramid needs to be recomputed every time the transfer function changes [S1].
*   **Shading:** Only view-independent shading formulas are handled efficiently by this approach [S1].
*   **Perspective Projection:** The order in which children are traversed may change for perspective projection, unlike parallel projection where it is constant [S1].

## Operating characteristics

*   **Time Complexity:** The construction of the pyramid is $O(N^3)$ for the initial volume [S3, S5, unofficial]. Coarse levels are splatted first, providing a quick preview, and finer details are added progressively [S2, unofficial]. For binary data, bits can be packed into bytes to produce lower resolution images faster (1/8th time for half linear resolution) [S7, unofficial].
*   **Memory Complexity:** The pyramid requires $O(N^3)$ memory, as it stores $\log_2 N$ volumes, each half the resolution of the previous one [S3, S5, S7, S9, unofficial].
*   **Measured Performance:** The algorithm is designed for real-time interactive rendering [S1][S6, unofficial]. It allows for interactive applications by providing low-quality images initially and refining them [S3, unofficial].
*   **Strengths:**
    *   Enables real-time interactive rendering [S1].
    *   Progressive refinement allows for quick previews and iterative improvement [S2, unofficial].
    *   Efficiently handles sparse or unstructured volumes by skipping empty regions [S2, unofficial].
    *   Facilitates combination with non-volumetric objects (e.g., surfaces) [S4, unofficial].
*   **Limitations:**
    *   Requires recomputation of the pyramid when the transfer function changes [S1].
    *   Limited to view-independent shading [S1].
    *   Depth ordering errors can occur with external polygons [S4, unofficial].
*   **When to Use:** Suitable for interactive applications where real-time feedback is required, and the volume data is relatively stationary [S3, S6, unofficial].
*   **When Not to Use:** When view-dependent shading is critical, or when the transfer function changes frequently during interaction [S1].

## Background

*   **Origin:** Proposed by David Laur and Pat Hanrahan from Princeton University in 1991 [S1][S6, unofficial].
*   **Paper:** "Hierarchical Splatting: A Progressive Refinement Algorithm for Volume Rendering" [S1].
*   **History:** The method extends splatting with a pyramidal representation of the volume, enabling progressive refinement [S2, unofficial]. It was one of the early methods to achieve real-time interactive volume rendering on graphics workstations [S1].
*   **Usage:** Used in biomedical imaging and scientific visualization applications [S3, unofficial]. It has been cited in various surveys and tutorials on volume rendering techniques [S3, S7, S9, unofficial].

## Sources

[S1] Hierarchical splatting, https://doi.org/10.1145/127719.122748, fetched 2026-10-30
[S2] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S3] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S4] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S5] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S6] (PDF) EWA volume splatting - ResearchGate, https://www.researchgate.net/publication/48546966_EWA_volume_splatting, fetched 2026-10-28 (unofficial)
[S7] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S8] Hierarchical Splatting, https://www.cg.tuwien.ac.at/studentwork/VisFoSe98/bernd/hsplat.htm, fetched 2026-10-27 (unofficial)
[S9] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
