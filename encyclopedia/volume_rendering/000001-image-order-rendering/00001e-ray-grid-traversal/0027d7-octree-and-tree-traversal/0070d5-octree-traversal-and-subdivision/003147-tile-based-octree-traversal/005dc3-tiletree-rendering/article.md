# TileTree Rendering

Also called: TileTree

## Overview
TileTree Rendering is a method for storing and accessing high-resolution texture data on octree-structured volumes, enabling seamless interpolation and adaptive resolution [S1]. It differs from standard octree texturing by storing separate tile maps for each face of the octree leaves and using a weighted blending scheme based on surface normal direction to eliminate visible seams at tile boundaries [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D position $p$ and a surface normal $IN.Nrm$ [S1].
*   **Output:** A 4D color value (RGBA) representing the texture at $p$ [S1].

**Data Structures:**
Each octree leaf node stores:
1.  A 6-bit bit vector marking tile presence on each of the 6 faces (positive/negative X, Y, Z) [S1].
2.  Two 16-bit integers storing the coordinates of the top-left corner of the tiles within the global tile map [S1].
3.  An 8-bit integer storing the resolution of the tiles $tileres$ [S1].

**Algorithm Steps:**
1.  **Octree Lookup:** Perform an octree lookup at position $p$ to retrieve the leaf node data [S1].
2.  **Decode Face Presence:** Decode the 6-bit presence vector into two 3D vectors: $face_p$ (positive X, Y, Z) and $face_n$ (negative X, Y, Z), where components are 1 if the tile is present and 0 otherwise [S1].
3.  **Local Coordinates:** Compute local coordinates within the node by scaling $p$ by the node's level size ($lvlsize$) and taking the fractional part:
    $$ local = \text{frac}(p \times lvlsize) $$
    [S1]
4.  **UVW Alignment:** Decode the tile resolution $tileres$ from the leaf [S1]. Compute UVW coordinates aligned on leaf boundaries to ensure seamless interpolation:
    $$ uvw = local \times \frac{tileres - 1.0}{tileres} + \frac{0.5}{tileres} $$
    [S1]
5.  **Face Selection:** Normalize the input normal $IN.Nrm$ to get $nrm$ [S1]. Compute view vectors for positive and negative faces:
    $$ v_p = face_p \times nrm $$
    $$ v_n = face_n \times (-nrm) $$
    [S1]
    Select the active face ID based on the view direction [S1]. If $v_p > 0$, use $id_p = (X_P, Y_P, Z_P)$; otherwise, if $v_n > 0$, use $id_n = (X_N, Y_N, Z_N)$; otherwise, the ID is -1 [S1]. Store the result in $faceid$ [S1].
6.  **Tile Access:** Initialize colors $clr0, clr1, clr2$ to 0 [S1]. Access tile data for present tiles using the `tileLkup` function:
    *   If $faceid.x > -1$, $clr0 = \text{tileLkup}(leaf, faceid.x, uvw.yz)$ [S1].
    *   If $faceid.y > -1$, $clr1 = \text{tileLkup}(leaf, faceid.y, uvw.xz)$ [S1].
    *   If $faceid.z > -1$, $clr2 = \text{tileLkup}(leaf, faceid.z, uvw.xy)$ [S1].
7.  **Sample Usage Vector:** Compute the alpha usage vector $\alpha_{xyz}$ from the alpha channels (w component) of the sampled colors, adding a small epsilon ($10^{-6}$) for robustness:
    $$ \alpha_{xyz} = 10^{-6} + \text{float3}(clr0.w, clr1.w, clr2.w) $$
    [S1]
8.  **Damping Factor:** Compute the damping factor for seamless interpolation [S1]. Calculate $anrm = |nrm|$ [S1]. Compute:
    $$ damp = \frac{anrm}{\max(anrm.x, \max(anrm.y, anrm.z))} $$
    Multiply $\alpha_{xyz}$ by $damp$ [S1].
9.  **Weight Computation:** Compute weights $w$ for blending [S1]. Calculate $inv = 1 - \alpha_{xyz}$ [S1]. Compute:
    $$ w = \alpha_{xyz} \times inv.yzx \times inv.zxy $$
    [S1]
10. **Final Color:** Compute the final color by the weighted sum of $clr0, clr1, clr2$ using weights $w.x, w.y, w.z$, divided by the dot product of $w$ and 1:
    $$ \text{return } \frac{clr0 \times w.x + clr1 \times w.y + clr2 \times w.z}{\text{dot}(w, 1)} $$
    [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tileTreeLookup(p, IN_Nrm, octree_lookup, decode_pos_face_presence, decode_neg_face_presence, decode_tile_resolution, tileLkup, lvlsize):
    # 1. Octree Lookup
    leaf = octree_lookup(p)
    
    # 2. Decode Face Presence
    face_p = decode_pos_face_presence(leaf)
    face_n = decode_neg_face_presence(leaf)
    
    # 3. Local Coordinates
    local = [p[i] - int(p[i] * lvlsize) for i in range(3)]
    
    # 4. UVW Alignment
    tileres = decode_tile_resolution(leaf)
    uvw = [(local[i] * (tileres - 1.0) / tileres + 0.5 / tileres) for i in range(3)]
    
    # 5. Face Selection
    nrm = normalize(IN_Nrm)
    v_p = [face_p[i] * nrm[i] for i in range(3)]
    v_n = [face_n[i] * (-nrm[i]) for i in range(3)]
    
    # Face indices for positive and negative axes
    X_P, Y_P, Z_P = 0, 1, 2
    X_N, Y_N, Z_N = 3, 4, 5
    
    # Component-wise selection: if v_p[i] > 0 use id_p[i], else -1
    faceid = [-1.0, -1.0, -1.0]
    for i in range(3):
        faceid[i] = X_P if i == 0 else (Y_P if i == 1 else Z_P) if v_p[i] > 0 else -1.0
        if v_n[i] > 0:
            faceid[i] = X_N if i == 0 else (Y_N if i == 1 else Z_N)
    
    # 6. Tile Access
    clr0 = [0.0, 0.0, 0.0, 0.0]
    clr1 = [0.0, 0.0, 0.0, 0.0]
    clr2 = [0.0, 0.0, 0.0, 0.0]
    
    if faceid[0] > -1: clr0 = tileLkup(leaf, faceid[0], [uvw[1], uvw[2]])
    if faceid[1] > -1: clr1 = tileLkup(leaf, faceid[1], [uvw[0], uvw[2]])
    if faceid[2] > -1: clr2 = tileLkup(leaf, faceid[2], [uvw[0], uvw[1]])
    
    # 7. Sample Usage Vector
    alpha_xyz = [1e-6 + clr0[3], 1e-6 + clr1[3], 1e-6 + clr2[3]]
    
    # 8. Damping Factor
    anrm = [abs(nrm[i]) for i in range(3)]
    max_anrm = max(anrm[0], max(anrm[1], anrm[2]))
    damp = [anrm[i] / max_anrm for i in range(3)]
    alpha_xyz = [alpha_xyz[i] * damp[i] for i in range(3)]
    
    # 9. Weight Computation
    inv = [1.0 - alpha_xyz[i] for i in range(3)]
    # inv.yzx -> [inv[1], inv[2], inv[0]]
    # inv.zxy -> [inv[2], inv[0], inv[1]]
    w = [alpha_xyz[i] * inv[(i+1)%3] * inv[(i+2)%3] for i in range(3)]
    
    # 10. Final Color
    dot_w_1 = sum(w)
    final_color = [
        (clr0[0]*w[0] + clr1[0]*w[1] + clr2[0]*w[2]) / dot_w_1,
        (clr0[1]*w[0] + clr1[1]*w[1] + clr2[1]*w[2]) / dot_w_1,
        (clr0[2]*w[0] + clr1[2]*w[1] + clr2[2]*w[2]) / dot_w_1,
        (clr0[3]*w[0] + clr1[3]*w[1] + clr2[3]*w[2]) / dot_w_1
    ]
    return final_color

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return [v[i] / mag for i in range(3)]
```

## Subtopics

### TileTree Shader Lookup
This variant refers to the core shader logic described in the main method, specifically focusing on the octree traversal, face selection, UV calculation, and tile access steps [S1]. It emphasizes the extraction of sample usage flags (alpha) from tile colors with epsilon addition for robustness [S1].

### MIP-mapping for TileTrees
Due to the tile resolution being $2k+1$, standard MIP-mapping cannot be directly applied to the tile map [S1]. This variant uses a strategy where a separate tile map is computed for each resolution level [S1]. One tile coordinate per level is stored in the octree leaves [S1]. During rendering, the appropriate MIP level is computed and the color is fetched from the corresponding tile map; two levels may be accessed for linear interpolation between MIP levels [S1]. Additionally, the tree itself may be MIP-mapped in cases of extreme undersampling [S1].

## Operating characteristics
**Time and Memory Complexity:**
The method requires an octree lookup and a fixed number of tile lookups (up to 3) per sample [S1]. The memory footprint is efficient; for example, an Armadillo model textured at $1024^3$ resolution fits in 11.4 MB, and a Dragon model fits in 11.3 MB [S1].

**Strengths and Limitations:**
The primary strength is seamless interpolation and adaptive resolution, eliminating visible seams at tile boundaries [S1]. The limitation is the complexity of handling non-power-of-two tile resolutions ($2k+1$) for MIP-mapping, requiring separate tile maps per level [S1].

**When to Use:**
Use when high-resolution texture storage is required on sparse volumes with the need for seamless interpolation and adaptive resolution [S1].

## Background
TileTree Rendering was introduced in the paper "TileTrees" [S1]. It builds on hardware implementations of octree traversal [S1]. The method allows for interactive painting and conversion between TileTrees and other texture representations [S1].

## Sources
[S1] TileTrees, https://doi.org/10.1145/1230100.1230104, fetched 2026-10-26
