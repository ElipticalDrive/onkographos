# Restricted Region Growing

Also called: Region growing with noise distribution restriction

## Overview
Restricted Region Growing is a segmentation technique that defines rough locations for each material part in a volumetric model by growing regions from seed voxels, restricted by noise distribution to prevent leaking through weak boundaries [S1]. It serves as a fast pre-processing step to classify the main bodies of materials, thereby reducing the graph size for subsequent Graph-cut operations [S1]. Unlike general region growing, which is prone to leaking through weak spots in object boundaries, this method ensures robust segmentation by enforcing gradient and noise-distribution constraints during the growth process [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric model $P$ containing voxels with CT values, a set of materials $i = 0, \dots, n-1$, and their average CT values $m_i$ [S1].
*   **Output:** A set of segments $\{R_i\}$ representing the main bodies of each material, and a set of doubt voxels $X$ (unclassified voxels, mostly at boundaries) [S1].

**Data Structures:**
*   $P$: Set of all voxels in the volumetric model [S1].
*   $N$: Set of all unordered pairs $(p, q)$ of neighboring voxels in $P$ [S1].
*   Neighborhood: Defined by an 18-neighborhood system [S1].
*   $D_i$: Set of initial seed voxels for material $i$ [S1].
*   $R_i$: Set of voxels classified as material $i$ [S1].
*   $C_i$: Set of closure voxels for region $R_i$, defined as $\{p \in R_i \mid \exists (p, q) \in N, q \in X\}$ [S1].
*   $X$: Set of doubt voxels, i.e., voxels not classified by the restricted region growing [S1].

**Parameters:**
*   $n$: Number of materials in the volumetric model [S1].
*   $m_i$: Average CT value of material $i$, obtained by averaging the CT values of a region filled with material $i$ [S1].
*   $\alpha$: A variable representing the distribution of noise among neighboring voxels in the CT data [S1].
*   $I_p$: CT value of voxel $p$ [S1].

**Formulas:**
1.  **Isosurface Threshold:** The threshold value to extract the isosurface between materials $x$ and $y$ is approximated as:
    $$ \text{iso}(x, y) = \frac{m_x + m_y}{2} $$
    This approximation holds because the CT value of an arbitrary voxel is blurred by a noise model that has a Gaussian-like kernel [S1].

2.  **Lower Bound ($L_i$) and Upper Bound ($U_i$):** For each material $i$, the valid range for seed selection is determined by:
    $$ L_i = \max_{j=0,1,\dots,n-1} \{ \text{iso}(i, j) : \text{iso}(i, j) < m_i \} $$
    $$ U_i = \min_{j=0,1,\dots,n-1} \{ \text{iso}(i, j) : \text{iso}(i, j) > m_i \} $$
    These bounds ensure that seeds are selected within a range that separates material $i$ from all other materials $j$ [S1].

3.  **Seed Selection ($D_i$):** The initial seed voxels for material $i$ are defined as:
    $$ D_i = \{ p \in P \mid L_i < I_p < U_i \land \forall (p, q) \in N, |I_p - I_q| < \alpha \} $$
    This condition ensures that selected seeds have a neighborhood occupied by voxels of similar CT values with a low gradient, preventing selection in boundary areas [S1].

**Algorithm Steps:**
1.  **Calculate Thresholds:** Compute $\text{iso}(i, j)$ for all pairs of different materials $i, j \in \{0, \dots, n-1\}$. There are $n(n-1)/2$ such thresholds [S1].
2.  **Determine Bounds:** For each material $i$, calculate $L_i$ and $U_i$ using the formulas above [S1].
3.  **Select Seeds:** Identify initial seed voxels $D_i$ for each material $i$ by checking if $p \in P$ satisfies $L_i < I_p < U_i$ and if all neighbors $q$ of $p$ satisfy $|I_p - I_q| < \alpha$ [S1].
4.  **Grow Regions:** Grow regions from the seeds $D_i$. Newly added voxels must be in the neighborhood of the initial seeds (or previously added voxels in the growing region) and must not be in high-gradient regions (satisfying the noise/gradient constraint similar to seed selection) [S1].
5.  **Identify Doubt Voxels:** Voxels that could not be classified using restricted region growing are identified as doubt voxels $X$. These are mostly located at boundary areas between different materials [S1].
6.  **Define Closure Voxels:** For each classified region $R_i$, define closure voxels $C_i = \{ p \in R_i \mid \exists (p, q) \in N, q \in X \}$ [S1]. These closure voxels act as hard constraints for the subsequent Graph-cut step [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def restricted_region_growing(grid, shape, materials, m, alpha):
    """
    grid: 3D array of CT values, shape (D, H, W)
    shape: tuple (D, H, W)
    materials: list of material indices [0, ..., n-1]
    m: dict mapping material index to average CT value
    alpha: noise distribution threshold
    """
    D, H, W = shape
    n = len(materials)
    visited = set()
    regions = {i: set() for i in materials}
    
    # 1. Calculate pairwise isosurface thresholds
    iso = {}
    for i in materials:
        for j in materials:
            if i < j:
                iso[(i, j)] = (m[i] + m[j]) / 2
                
    # 2. Determine L_i and U_i for each material
    bounds = {}
    for i in materials:
        lower_candidates = []
        upper_candidates = []
        for j in materials:
            if i != j:
                key = (min(i, j), max(i, j))
                val = iso[key]
                if val < m[i]:
                    lower_candidates.append(val)
                if val > m[i]:
                    upper_candidates.append(val)
        L_i = max(lower_candidates) if lower_candidates else -float('inf')
        U_i = min(upper_candidates) if upper_candidates else float('inf')
        bounds[i] = (L_i, U_i)
        
    # 3. Select seeds D_i
    seeds = {i: [] for i in materials}
    for d in range(D):
        for h in range(H):
            for w in range(W):
                Ip = grid[d, h, w]
                for i in materials:
                    L_i, U_i = bounds[i]
                    if L_i < Ip < U_i:
                        is_valid = True
                        for nd in range(max(0, d-1), min(D, d+2)):
                            for nh in range(max(0, h-1), min(H, h+2)):
                                for nw in range(max(0, w-1), min(W, w+2)):
                                    if nd == d and nh == h and nw == w:
                                        continue
                                    # 18-neighborhood: face and edge neighbors only
                                    dx, dy, dz = abs(nd-d), abs(nh-h), abs(nw-w)
                                    if max(dx, dy, dz) != 1 or (dx == 1 and dy == 1 and dz == 1):
                                        continue
                                    if abs(Ip - grid[nd, nh, nw]) >= alpha:
                                        is_valid = False
                                        break
                                if not is_valid: break
                            if not is_valid: break
                        if is_valid:
                            seeds[i].append((d, h, w))
                            
    # 4. Grow regions
    for i in materials:
        queue = list(seeds[i])
        visited.update(seeds[i])
        regions[i].update(seeds[i])
        while queue:
            cd, ch, cw = queue.pop(0)
            current_val = grid[cd, ch, cw]
            for nd in range(max(0, cd-1), min(D, cd+2)):
                for nh in range(max(0, ch-1), min(H, ch+2)):
                    for nw in range(max(0, cw-1), min(W, cw+2)):
                        if nd == cd and nh == ch and nw == cw:
                            continue
                        dx, dy, dz = abs(nd-cd), abs(nh-ch), abs(nw-cw)
                        if max(dx, dy, dz) != 1 or (dx == 1 and dy == 1 and dz == 1):
                            continue
                        if (nd, nh, nw) not in visited:
                            neighbor_val = grid[nd, nh, nw]
                            # Apply gradient constraint similar to seed selection [S1]
                            if abs(current_val - neighbor_val) < alpha:
                                visited.add((nd, nh, nw))
                                regions[i].add((nd, nh, nw))
                                queue.append((nd, nh, nw))
                                
    # 5. Identify Doubt Voxels X
    X = set()
    for d in range(D):
        for h in range(H):
            for w in range(W):
                if (d, h, w) not in visited:
                    X.add((d, h, w))
                    
    # 6. Define Closure Voxels C_i
    closure_voxels = {}
    for i in materials:
        C_i = set()
        for cd, ch, cw in regions[i]:
            for nd in range(max(0, cd-1), min(D, cd+2)):
                for nh in range(max(0, ch-1), min(H, ch+2)):
                    for nw in range(max(0, cw-1), min(W, cw+2)):
                        if nd == cd and nh == ch and nw == cw:
                            continue
                        dx, dy, dz = abs(nd-cd), abs(nh-ch), abs(nw-cw)
                        if max(dx, dy, dz) != 1 or (dx == 1 and dy == 1 and dz == 1):
                            continue
                        if (nd, nh, nw) in X:
                            C_i.add((cd, ch, cw))
                            break
                if (cd, ch, cw) in C_i: break
        closure_voxels[i] = C_i
        
    return regions, X, closure_voxels
```

**Edge Cases and Pitfalls:**
*   **Precision:** The threshold calculation $\text{iso}(x, y) = (m_x + m_y)/2$ assumes a Gaussian-like noise kernel. If the noise distribution is significantly non-Gaussian, this approximation may be inaccurate [S1].
*   **Boundaries:** Voxels at boundaries between materials are likely to have high gradients or CT values outside the strict bounds $L_i, U_i$, causing them to be classified as doubt voxels $X$. This is expected and intended, as they are passed to Graph-cut [S1].
*   **Disconnected Regions:** The resulting segments $\{R_i\}$ can be disconnected. This is acceptable as the method is a pre-processing step [S1].

## Subtopics

### Interactive Region Selection and Growing
A GUI-based region selection process based on NeRFShop that allows users to scribble on an image and extend the selection via region growing [S2]. It differs from the automatic Restricted Region Growing by being user-initiated and interactive [S2].
*   **Definition:** A method for local stylization and appearance editing in NeRFs where users define regions of interest [S2].
*   **Steps:**
    1.  User scribbles on a rendered image [S2].
    2.  For each selected ray, perform raymarching and map the estimated ray termination to the nearest voxel, setting it in $E$ (initial selection) [S2].
    3.  Extend the initial selection with region growing, controlled by the number of voxels popped from the growing queue per-iteration and the total number of iterations [S2].
    4.  Optionally create a growing grid $G$ from the selection to model smooth transitions [S2].
    5.  Incorporate binary operations with a second grid for addition and deletion of selected voxels [S2].
*   **When to choose:** When interactive, user-guided segmentation is required for local editing in neural radiance fields, rather than automatic material segmentation in CT data [S2].

## Operating characteristics
*   **Time Complexity:** The operation has $O(s \cdot n)$ complexity, where $s$ is the number of voxels in the volumetric data and $n$ is the number of materials [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method is described as "very fast" [S1]. It drastically reduces the size of the graph for the subsequent Graph-cut step by classifying the main bodies of materials and leaving only doubt voxels $X$ and closure voxels $C_i$ for the expensive global optimization [S1].
*   **Strengths:** Prevents "leaking" through weak boundaries, which is a common problem in simple region growing [S1]. Ensures correct geometrical shape of segmented parts by hard-constraining closure voxels in the subsequent Graph-cut [S1].
*   **Limitations:** It is a pre-processing step and does not produce the final segmentation on its own; doubt voxels must be processed by Graph-cut [S1]. It requires prior knowledge of the number of materials $n$ and their average CT values $m_i$ [S1].
*   **When to use:** When segmenting multi-material volumetric data (e.g., CT scans of mechanical parts) where boundaries are weak or noisy, and a fast initial classification is needed to reduce computational cost for global segmentation [S1].
*   **When not to use:** When a single-step segmentation without Graph-cut post-processing is required, as this method only classifies main bodies and leaves boundary voxels unclassified [S1].

## Background
Restricted Region Growing was proposed in the context of extracting isosurfaces from multi-material CT volumetric data of mechanical parts [S1]. It was introduced to address the limitations of simple region growing, which is prone to leaking through weak spots in object boundaries [S1]. The method is designed to work in conjunction with Graph-cut segmentation, serving as a pre-processing step to define hard constraints (closure voxels) and reduce the problem size [S1]. The approach relies on the assumption that CT values are blurred by a noise model with a Gaussian-like kernel [S1].

## Sources
[S1] Extraction of isosurfaces from multi-material CT volumetric data of mechanical parts, https://doi.org/10.1145/1364901.1364931, fetched 2026-11-01
[S2] LAENeRF: Local Appearance Editing for Neural Radiance Fields, https://doi.org/10.1109/cvpr52733.2024.00475, fetched 2026-10-26
