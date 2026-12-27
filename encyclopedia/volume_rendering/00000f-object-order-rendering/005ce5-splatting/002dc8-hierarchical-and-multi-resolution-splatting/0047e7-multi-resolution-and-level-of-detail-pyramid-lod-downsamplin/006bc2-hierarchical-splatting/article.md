# Hierarchical Splatting

Also called: Progressive Refinement Algorithm for Volume Rendering, Progressive refinement splatting, Pyramid Splatting, Pyramidal Volume Representation with Octtree, Pyramidal volume splatting, Splatting with transparent polygons

## Overview
Hierarchical splatting is a progressive refinement algorithm for volume rendering that uses a pyramidal volume representation to store average values and estimated error, allowing an octtree to be fit to the pyramid based on user-supplied precision [S1]. It solves the problem of interactive rendering speed by approximating transparent volume elements as transparent surface elements (splats), facilitating combination with non-volumetric objects and efficient rasterization [S4, unofficial]. It sets itself apart from standard splatting by enabling multi-resolution traversal: coarse levels are splatted first for quick previews, followed by finer details, which helps manage overlap ordering in dense regions [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset of resolution $N^3$ [S3, S5, unofficial], a user-specified error threshold $\epsilon$ [S8, unofficial], and a viewing transformation [G].
*   **Output:** A 2D image composed of RGBA pixels, rendered via back-to-front compositing of splats [S3, S5, unofficial].

**Data Structures:**
1.  **Pyramid:** A sequence of $\log_2 N$ volumes [S3, S5, unofficial].
    *   Level 0: The original $N^3$ dataset [S3, S5, unofficial].
    *   Level $k$ ($k > 0$): A volume of resolution $(N/2^k)^3$ [S3, S5, unofficial].
    *   **Voxel Layout:** Each voxel at level $k$ stores:
        *   `avg_rgba`: A 4-component vector (R, G, B, A) representing the average RGBA value of the 8 child voxels from level $k-1$ [S1][S8, unofficial]. This requires recomputation if the scalar-to-RGBA transfer function changes [S1].
        *   `avg_error`: A scalar value indicating the average error associated with the node. This measures the cost of approximating the region with one average splat instead of the original data [S1][S8, unofficial].
2.  **Octtree:** An octtree structure fitted to the pyramid based on $\epsilon$ [S1]. Nodes are included if their `avg_error` $\le \epsilon$ [S1][S8, unofficial].
3.  **Footprint Tables:** For each level of the pyramid, a table of proper-sized footprints is calculated for projecting and compositing cells of that specific level [S8, unofficial].

**Numbered Steps:**

1.  **Build Pyramid:**
    *   Start with the original volume at Level 0 [S3, S5, unofficial].
    *   For each subsequent level $k$ from 1 to $\log_2 N - 1$:
        *   For each voxel in Level $k$, aggregate the 8 child voxels from Level $k-1$ (a $2 \times 2 \times 2$ group) [S3, S5, unofficial][S7, unofficial].
        *   Compute `avg_rgba` as the average of the children's RGBA values [S1][S8, unofficial].
        *   Compute `avg_error` as the average error of the approximation [S1][S8, unofficial].
        *   *Note:* For binary data, bits can be packed into bytes (2x2x2 portion) to produce lower resolution images faster (1/8th time for half linear resolution) [S7, unofficial].
2.  **Fit Octtree:**
    *   Traverse the pyramid [S8, unofficial].
    *   Select a node as a leaf in the octtree if its `avg_error` $\le \epsilon$ [S1][S8, unofficial].
    *   If `avg_error` $> \epsilon$, recurse to children [S8, unofficial].
    *   The result is a decomposition of the volume into cubes of varying sizes based on homogeneity [S8, unofficial].
3.  **Determine Rendering Level:**
    *   Based on the desired image quality or current interaction state, select the appropriate level of the pyramid to scan [S3, S5, unofficial].
4.  **Traverse and Splat:**
    *   Traverse the selected nodes (from the octtree or a specific pyramid level) in **Back-to-Front (BTF)** order [S3, S5, unofficial][S7, unofficial][S9, unofficial].
    *   For each node:
        *   Project the node's 3D bounding box (cell) onto the image plane [S1][S6, unofficial].
        *   Create a splat footprint scaled to match the size of the projection of the cell [S1][S6, unofficial].
        *   Approximate the splat as an **RGBA Gouraud-shaded polygon** [S1][S6, unofficial][S8, unofficial].
        *   Rasterize the polygon using graphics hardware [S3, S9, unofficial].
        *   Composite the polygon's RGBA values into the frame buffer using standard alpha blending [S8, unofficial].
5.  **Progressive Refinement:**
    *   First, splat coarse levels (Level 0 or low-resolution pyramid levels) for a quick preview [S2, unofficial].
    *   Subsequently, splat finer details (higher resolution levels or deeper octtree nodes) to refine the image [S2, unofficial].

**Formulas:**
*   **Pyramid Construction:**
    Let $V_k(i,j,k)$ be the voxel at level $k$ and coordinates $(i,j,k)$ [G].
    $$ V_k(i,j,k).\text{avg\_rgba} = \frac{1}{8} \sum_{dx=0}^{1} \sum_{dy=0}^{1} \sum_{dz=0}^{1} V_{k-1}(2i+dx, 2j+dy, 2k+dz).\text{rgba} $$
    $$ V_k(i,j,k).\text{avg\_error} = \text{AverageError}(V_{k-1}(2i, 2j, 2k), \dots, V_{k-1}(2i+1, 2j+1, 2k+1)) $$
    Where $\text{AverageError}$ is the mean squared error or similar metric between the children's values and their average [S1][S8, unofficial].
*   **Splat Footprint:**
    The footprint size is determined by the projected size of the volume cell corresponding to the node [S1][S6, unofficial]. For a perspective projection, this size varies across the image plane [S1][S6, unofficial].

**Parameters:**
*   $\epsilon$ (Error Threshold): A user-specified value measuring the desired homogeneity. A larger $\epsilon$ results in fewer subvolumes (coarser decomposition); decreasing $\epsilon$ increases the number of subvolumes (finer decomposition) [S8, unofficial].

**Edge Cases and Pitfalls:**
*   **Depth Ordering:** Ensuring correct depth ordering is the primary difficulty [S4, unofficial]. Errors occur where external polygons intersect transparent volume elements [S4, unofficial]. Subdividing voxels can circumvent these errors [S4, unofficial].
*   **Transfer Function Changes:** Since RGBA assignments depend on the scalar-to-RGBA mapping, the pyramid's `avg_rgba` values must be recomputed every time the transfer function changes [S1].
*   **Shading:** Only view-independent shading formulas are handled efficiently by this approach, as shading is baked into the RGBA values or approximated by Gouraud shading on the polygon [S1].
*   **Scattering:** The method approximates participating volume elements by simple transparent polygonal shapes, so it cannot model scattering; density clouds appear diffuse and fuzzy [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_pyramid(volume_data, levels):
    """
    Builds a pyramidal volume representation.
    volume_data: 3D array of shape (N, N, N) with scalar values.
    levels: integer, number of levels in pyramid (log2(N) + 1).
    Returns: list of pyramid levels, where each level is a 3D array of nodes.
    """
    pyramid = []
    current_level_data = volume_data
    
    # Level 0: Original data (converted to RGBA if necessary)
    level_0_nodes = []
    N = len(current_level_data)
    for x in range(N):
        level_0_nodes.append([])
        for y in range(N):
            level_0_nodes[x].append([])
            for z in range(N):
                scalar = current_level_data[x][y][z]
                rgba = [scalar, scalar, scalar, 1.0] # [G] Placeholder for transfer function
                error = 0.0
                level_0_nodes[x][y].append({'rgba': rgba, 'error': error})
    pyramid.append(level_0_nodes)
    
    # Build subsequent levels
    for k in range(1, levels):
        prev_level_nodes = pyramid[k-1]
        new_size = len(prev_level_nodes)
        current_level_nodes = []
        
        for x in range(new_size):
            current_level_nodes.append([])
            for y in range(new_size):
                current_level_nodes[x].append([])
                for z in range(new_size):
                    child_rgba_sum = [0.0, 0.0, 0.0, 0.0]
                    child_rgba_list = []
                    
                    for dx in range(2):
                        for dy in range(2):
                            for dz in range(2):
                                child_node = prev_level_nodes[x*2+dx][y*2+dy][z*2+dz]
                                child_rgba_sum = [child_rgba_sum[i] + child_node['rgba'][i] for i in range(4)]
                                child_rgba_list.append(child_node['rgba'])
                    
                    avg_rgba = [c / 8.0 for c in child_rgba_sum]
                    
                    # Calculate error: average squared deviation from mean
                    error = 0.0
                    for child_rgba in child_rgba_list:
                        for i in range(4):
                            error += (child_rgba[i] - avg_rgba[i]) ** 2
                    error = error / 8.0
                    
                    current_level_nodes[x][y].append({'rgba': avg_rgba, 'error': error})
        
        pyramid.append(current_level_nodes)
        
    return pyramid

def fit_octtree(pyramid, error_threshold):
    """
    Fits an octtree to the pyramid based on the error threshold.
    Returns a list of leaf nodes to render.
    """
    leaves = []
    
    def traverse(level_idx, nodes_3d):
        if level_idx >= len(pyramid):
            return
        new_size = len(nodes_3d)
        for x in range(new_size):
            for y in range(new_size):
                for z in range(new_size):
                    node = nodes_3d[x][y][z]
                    if node['error'] <= error_threshold:
                        leaves.append((level_idx, x, y, z, node))
                    else:
                        # Recurse to children
                        traverse(level_idx + 1, pyramid[level_idx + 1])
                        
    traverse(0, pyramid[0])
    return leaves

def render_hierarchical(pyramid, error_threshold, camera):
    """
    Renders the volume using hierarchical splatting.
    """
    # 1. Fit Octtree / Select Nodes
    leaves = fit_octtree(pyramid, error_threshold)
    
    # 2. Sort Nodes Back-to-Front
    # Sort by depth from camera
    def get_depth(node, camera):
        # [G] Project node center to camera space and return Z depth
        center = node['center'] if 'center' in node else (0,0,0)
        return camera.project_depth(center)
    
    leaves.sort(key=lambda x: get_depth(x[4], camera), reverse=True)
    
    # 3. Splat
    for level_idx, x, y, z, node in leaves:
        # Project node to screen
        footprint = project_footprint(node, camera, level_idx)
        
        # Create polygon
        polygon = create_gouraud_polygon(footprint, node['rgba'])
        
        # Rasterize and Composite
        rasterize_and_composite(polygon)

def project_footprint(node, camera, level_idx):
    # [G] Projects the 3D cell bounding box to 2D screen coordinates
    # Returns a 2D rectangle or polygon representing the splat footprint
    return {'x': 0, 'y': 0, 'w': 10, 'h': 10}

def create_gouraud_polygon(footprint, rgba):
    # [G] Creates a polygon mesh with vertex colors for Gouraud shading
    return {'vertices': [], 'colors': rgba}

def rasterize_and_composite(polygon):
    # [G] Standard graphics rasterization step not detailed in sources
    pass
```

## Subtopics

### Multi-Resolution Points
Uses hierarchical decomposition for point clouds, selecting points based on screen-space density or error. [Link](4784-multi-resolution-points.md) [G]

### 3D Gaussian Splatting LOD methods
Extends hierarchical concepts to Gaussian primitives, merging covariances and spherical harmonics. [Link](5439-3d-gaussian-splatting-lod-methods.md) [G]

### Splat List (SVL) Generation with Multi-Level Downsampling
Generates splat lists from downsampled volumes, similar to pyramid construction but focused on list generation. [Link](5767-splat-list-svl-generation-with-multi-level-downsampling.md) [S5, unofficial]

## Operating characteristics
*   **Time Complexity:** Building the pyramid takes $O(N^3)$ time for the initial volume [G]. Rendering time depends on the number of splats, which is determined by $\epsilon$ [G]. Coarse levels render quickly, allowing for interactive previews [S2, unofficial].
*   **Measured Performance:** For binary data, producing an image with half the linear resolution takes approximately one-eighth the time [S7, unofficial].
*   **Strengths:** Real-time interactive rendering; efficient hardware rasterization via polygons; handles sparse volumes by skipping empty regions; manages overlap ordering in dense regions [S1][S2, unofficial][S4, unofficial].
*   **Limitations:** Cannot model scattering; view-dependent shading is difficult; depth ordering errors at polygon intersections [S1][S4, unofficial].
*   **When to use:** Interactive applications requiring real-time feedback; volumes with varying homogeneity; scenes with non-volumetric objects [S1][S4, unofficial][S8, unofficial].
*   **When not to use:** High-fidelity scientific visualization requiring accurate scattering; scenes with complex view-dependent shading [S1][S4, unofficial].

## Background
Hierarchical splatting was proposed by David Laur and Pat Hanrahan at Princeton University in 1991 [S1][S2, unofficial]. It extends the splatting paradigm with a pyramidal representation of the volume, enabling progressive refinement [S2, unofficial].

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
