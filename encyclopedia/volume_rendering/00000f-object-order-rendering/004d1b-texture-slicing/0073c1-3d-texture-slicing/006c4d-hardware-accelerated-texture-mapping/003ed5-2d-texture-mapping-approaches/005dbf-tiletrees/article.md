# TileTrees


## Overview
TileTrees are a data structure for texture mapping surfaces that stores square texture tiles in the leaves of an octree surrounding the surface [S1]. At rendering time, the surface is projected onto the tiles, and color is retrieved by a 2D texture fetch into a tile map [S1]. This method avoids global planar parameterizations, supports implicit surfaces, and allows adaptive resolution [S1]. Unlike volume approaches that store the surface as a thick layer requiring 8 samples for tri-linear interpolation, TileTrees map 2D tiles, requiring only 4 samples and avoiding the 2x data overhead [S1]. Unlike polycube maps which require manual intervention and fixed resolution, TileTrees do not require manual intervention and support adaptive resolution [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A surface (triangle mesh or implicit) and a user-specified coverage threshold [S1].
*   **Output:** A tile map (a regular 2D texture) and an octree data structure storing tile coordinates [S1].

**Data Structures:**
1.  **Octree:** Stores leaf nodes. Each leaf node contains:
    *   Bounding box of the leaf.
    *   Coordinates of the top-left corner of the allocated tile(s) in the tile map [S1].
    *   Classification: Full-leaf, boundary-leaf, leaf-stack, or n-leaf [S1].
2.  **Tile Map:** A single regular 2D texture containing all allocated tiles packed contiguously [S1].

**Parameters:**
*   **Tile Size ($S$):** $S = 2k + 1$, where $k$ is a positive integer [S1]. This ensures sample alignment across boundaries and between adaptive resolution levels [S1].
*   **Coverage Threshold:** A user-specified threshold used to enforce coverage by subdividing leaves that have insufficient coverage [S1].

**Steps:**
1.  **Build Octree:** Build an octree around the surface to be textured [S1].
2.  **Subdivide for Injectivity:** Subdivide the octree until no more than one fold exists in each leaf in the direction of projection [S1]. This ensures the projection is injective [S1].
3.  **Enforce Coverage:** Subdivide leaves further if the surface coverage within the leaf face is below the user-specified threshold [S1].
4.  **Create Leaf Stacks:** Subdivide to create leaf-stacks where necessary to handle complex topology or ensure proper tiling [S1].
5.  **Map Tiles:** Map 2D tiles of texture data onto the faces of the octree leaves [S1]. Each leaf can contain up to six tiles (one per face) [S1].
    *   Tiles are mapped such that the centers of the border samples align with the boundaries of the face [S1].
    *   For n-leaves (leaves with $n$ tiles), tiles are stored contiguously in a rectangle of size $n(2k+1) \times (2k+1)$, where $1 \leq n \leq 6$ [S1].
6.  **Pack Tile Map:** Compact all texture tiles into a regular 2D texture called the tile map [S1].
    *   Store coordinates of top-left corners in octree leaves [S1].
    *   Packing algorithm: Place larger tiles first, left-to-right, top-to-bottom [S1]. Track the first free column of every texture row for speed [S1].
7.  **Rendering Projection:** During rendering, project each surface point onto one leaf face using a parallel projection determined by the surface normal's major direction [S1].
8.  **Texture Fetch:** Use the resulting texture coordinates to access the corresponding texture tile in the tile map [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_tile_tree(surface, coverage_threshold, k):
    S = 2 * k + 1  # Tile size ensures sample alignment [S1]
    leaves = [{'bbox': surface.bounding_box, 'normal': surface.normal, 'children': [], 'tile_map_coords': None, 'tile_size': None, 'face': None, 'data': []}]
    queue = list(leaves)
    
    while queue:
        leaf = queue.pop(0)
        if leaf_has_folds(leaf) or leaf_coverage(leaf) < coverage_threshold:
            children = subdivide_leaf(leaf)
            leaf['children'] = children
            queue.extend(children)
        else:
            leaf['face'] = get_projection_face(leaf['normal'])
            leaf['tile_size'] = S
            leaf['data'] = extract_surface_data(leaf, leaf['face'])
    
    tile_map, width, height = pack_tiles(leaves, S)
    return leaves, tile_map, width, height

def pack_tiles(leaves, S):
    tiles = []
    for leaf in leaves:
        if leaf['children']: continue
        n = len(leaf['children']) if leaf['children'] else 1
        for _ in range(n):
            tiles.append({'leaf': leaf, 'size': S})
    
    tiles.sort(key=lambda t: t['size'], reverse=True)  # Larger tiles first [S1]
    
    total_area = len(tiles) * S * S
    width = int(total_area**0.5) * 2
    height = width
    row_free_cols = [0] * height
    tile_map = [[None] * width for _ in range(height)]
    
    for tile in tiles:
        row = 0
        while row < height and row_free_cols[row] + tile['size'] > width:
            row += 1
        col = row_free_cols[row]
        tile['leaf']['tile_map_coords'] = (col, row)
        
        for dy in range(tile['size']):
            for dx in range(tile['size']):
                tile_map[row + dy][col + dx] = tile['leaf']['data'][dy][dx]
        row_free_cols[row] += tile['size']
        
    return tile_map, width, height

def render_tile_tree(leaves, tile_map, point, normal):
    leaf = find_leaf(leaves, point)
    projected = project_onto_plane(point, leaf['face'])
    u, v = local_coords_on_face(projected, leaf['face'])
    
    offset = leaf['tile_map_coords']
    S = leaf['tile_size']
    tex_u = offset[0] + u * S
    tex_v = offset[1] + v * S
    return bilinear_sample(tile_map, tex_u, tex_v)

# Helper operations [G]
def leaf_has_folds(leaf): return False  # [G] Geometric fold check
def leaf_coverage(leaf): return 1.0     # [G] Coverage ratio computation
def subdivide_leaf(leaf): return [{'bbox': split, 'normal': leaf['normal'], 'children': [], 'tile_map_coords': None, 'tile_size': None, 'face': None, 'data': []} for split in split_bboxs(leaf['bbox'])]
def split_bboxs(bbox): return []         # [G] Standard octree subdivision
def get_projection_face(normal): return max(range(3), key=lambda i: abs(normal[i]))  # [G] Major axis
def extract_surface_data(leaf, face): return [[0.0]*leaf['tile_size'] for _ in range(leaf['tile_size'])]  # [G] Sampling
def find_leaf(leaves, point):
    for leaf in leaves:
        if leaf['children']:
            for child in leaf['children']:
                if point_in_bbox(point, child['bbox']): return find_leaf([child], point)
        elif point_in_bbox(point, leaf['bbox']): return leaf
    return leaves[0]
def point_in_bbox(point, bbox): return all(bbox['min'][i] <= point[i] <= bbox['max'][i] for i in range(3))  # [G]
def project_onto_plane(point, face): return (0.5, 0.5)  # [G] Parallel projection
def local_coords_on_face(projected, face): return (0.5, 0.5)  # [G] Normalization
def bilinear_sample(tex, u, v):
    u0, v0 = int(u), int(v)
    u1, v1 = min(u0+1, len(tex[0])-1), min(v0+1, len(tex)-1)
    du, dv = u - u0, v - v0
    top = tex[v0][u0]*(1-du) + tex[v0][u1]*du
    bot = tex[v1][u0]*(1-du) + tex[v1][u1]*du
    return top*(1-dv) + bot*dv
```

**Edge Cases and Pitfalls:**
*   **Non-surjectivity:** The parallel projection is not surjective, meaning some parts of the leaf faces may never be covered by the projected surface, resulting in wasted memory space in the tile map [S1].
*   **Distortion:** Small amounts of distortion are present on steep surfaces due to the parallel projection [S1].
*   **Sample Duplication:** Neighboring tiles encode the same samples along their boundary to ensure seamless rendering [S1].
*   **Foldovers:** If a leaf contains more than one fold in the direction of projection, the projection is no longer injective, leading to incorrect texture mapping [S1].

## Subtopics

### Tile Allocation and Packing
Tile allocation and packing refers to the process of assigning texture tiles to octree leaves and packing them into a single texture (tile-map) to enable seamless rendering and hardware bilinear filtering [S1]. Tiles are mapped such that border sample centers align with face boundaries [S1]. Tiles within n-leaves are stored contiguously in a rectangle of size $n(2k+1) \times (2k+1)$ where $1 \leq n \leq 6$ [S1]. The packing algorithm places larger tiles first, left-to-right, top-to-bottom, tracking the first free column of every texture row for speed [S1]. This approach placed 18,664 tiles in 96 milliseconds on the armadillo model [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** More compact than volume approaches, avoiding the 2x data overhead [S1]. However, non-surjectivity leads to wasted memory space in the tile map [S1].
*   **Measured Performance:** Packing performance: 18,664 tiles placed in 96 milliseconds on the armadillo model [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Avoids global planar parameterizations, supports implicit surfaces, allows adaptive resolution, requires no manual intervention, and provides fast access to data [S1]. It uses only 4 samples for interpolation compared to 8 in volume approaches [S1].
*   **Limitations:** Non-surjectivity leads to wasted memory; small distortion on steep surfaces; requires careful subdivision to avoid foldovers [S1].
*   **When to use:** Interactive painting applications, texturing implicit surfaces, scenarios requiring adaptive resolution without manual parameterization [S1].
*   **When not to use:** When minimal memory waste is critical and surfaces are very steep (due to distortion and non-surjectivity) [S1].

## Background
TileTrees were introduced by Sylvain Lefebvre and Carsten Dachsbacher [S1]. The method was developed to address the space and time overhead of previous volume-based texturing approaches [S1]. Previous methods by Benson and Davis [2002] and DeBry et al. [2002] used octrees but suffered from unused entries and long chains of indirection [S1]. Polycube maps required manual intervention and fixed resolution [S1]. TileTrees build on these ideas by mapping 2D tiles to octree faces, enabling seamless interpolation and adaptive resolution [S1]. It is used in interactive painting applications to create, edit, and render objects without converting between texture representations [S1].

## Sources
[S1] TileTrees, https://doi.org/10.1145/1230100.1230104, fetched 2026-10-26
