# Region Growing Segmentation

Also called: Local region growing, Region Growing for Volume Segmentation, Semi-automatic Feature Finding, Volume Seedling, Volumetric region growing

## Overview
Region growing segmentation is a fundamental semi-automatic technique that maps input volume data into sets of connected voxels (regions) according to a prescribed criterion examining local voxel properties, starting from a user-selected seed point [S3]. It solves the problem of isolating a region of interest (ROI) by iteratively adding neighboring voxels that satisfy a similarity condition, such as a threshold on density values or a cost function based on statistical properties [S1, S2, unofficial][S3]. Unlike methods that apply a uniform cutoff across the entire volume, region growing relies on local connectivity and statistical homogeneity, expanding recursively from a seed point to extract connected voxels with similar properties [S3]. Builds on [Region-growing Iso-surface Extraction](7568-region-growing-iso-surface-extraction.md).

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume $V$ of resolution $D_x \times D_y \times D_z$, and one or more seed voxels $s_i$ selected by the user [S1, unofficial][S3].
*   **Output:** A segmentation mask volume $M$ of the same resolution as $V$, where each voxel stores an identifier indicating the region it belongs to (or a binary flag if segmenting a single ROI) [S1, S2, unofficial].

**Data Structures:**
*   **Volume $V$:** Array of scalar values (e.g., density, intensity) [S1, unofficial][S3].
*   **Mask $M$:** Array of integers or booleans, initialized to "unvisited" or "background" [G].
*   **Queue $Q$:** A first-in-first-out (FIFO) data structure used for breadth-first traversal of voxels [G].
*   **Statistics:** Pre-computed or on-the-fly standard deviations ($\sigma_v, \sigma_g$) for the seed's neighborhood [S3].

**Algorithm Steps:**
1.  **Initialization:**
    *   Initialize mask $M$ with all voxels marked as unvisited/background [G].
    *   User selects a seed voxel $s$ at coordinates $(x_s, y_s, z_s)$ [S3].
    *   Compute local statistics for the seed:
        *   $v_s = V(x_s, y_s, z_s)$: Data value of the seed.
        *   $g_s = |\nabla V(x_s, y_s, z_s)|$: Gradient magnitude of the seed.
        *   Let $N(s)$ be the set of 26 immediate 3D neighbors of $s$ [S3].
        *   $\sigma_v = \text{std}(\{V(n) \mid n \in N(s)\})$: Standard deviation of data values in $N(s)$.
        *   $\sigma_g = \text{std}(\{|\nabla V(n)| \mid n \in N(s)\})$: Standard deviation of gradient magnitudes in $N(s)$.
    *   Push $s$ into queue $Q$.
    *   Mark the seed voxel as belonging to the region of interest in the mask volume [S2, unofficial].

2.  **Iteration:**
    *   While $Q$ is not empty:
        *   Dequeue current voxel $c$.
        *   For each of the 26 immediate neighbors $n$ of $c$:
            *   If $n$ is not marked in $M$ (unvisited):
                *   Evaluate the cost function $f(n)$ using the seed's statistics and the neighbor's properties [S3].
                *   If $f(n) < 1$, the voxel belongs to the region:
                    *   Mark the voxel as belonging to the region of interest in the mask volume [S2, unofficial].
                    *   Enqueue $n$ into $Q$.

3.  **Termination:**
    *   The process stops when $Q$ is empty, meaning no more unvisited neighbors satisfy the cost function criterion [S3].

**Cost Functions:**
Three primary cost functions are defined to determine voxel membership. A voxel is accepted if the cost function value is less than 1 [S3]:

1.  **Data Value Criterion ($f_{ca}$):**
    $$f_{ca} = \frac{|v - v_s|}{k \cdot \sigma_v}$$
    Where:
    *   $v$: Data value of the current neighbor voxel.
    *   $v_s$: Data value of the seed voxel.
    *   $k$: User-defined constant controlling strictness ($k > 0$, default $k=1$) [S3].
    *   $\sigma_v$: Standard deviation of the seed's 26 neighbors' data values.
    *   *Usage:* Works well for capturing homogeneous regions in which gradient magnitudes are nearly zero [S3].

2.  **Gradient Magnitude Criterion ($f_{cb}$):**
    $$f_{cb} = \frac{|g - g_s|}{k \cdot \sigma_g}$$
    Where:
    *   $g$: Gradient magnitude of the current neighbor voxel.
    *   $g_s$: Gradient magnitude of the seed voxel.
    *   $\sigma_g$: Standard deviation of the seed's 26 neighbors' gradient values.
    *   *Usage:* Used to capture only the boundaries of a region [S3].

3.  **Combined Criterion ($f_{cc}$):**
    $$f_{cc}(p) = f_{ca} \cdot p + f_{cb} \cdot (1 - p)$$
    Where:
    *   $p$: Weight specified by the user or system.
    *   Default $p = \frac{\sigma_v}{\sigma_v + \sigma_g}$ [S3].
    *   *Usage:* More flexible than $f_{ca}$ or $f_{cb}$ alone as it exploits both data values and gradient magnitudes, helping to verify connectivity and prevent leakage through noise [S3].

**Parameters:**
*   $k$: Strictness constant. Default: 1. Must be $> 0$ [S3].
*   $p$: Weight for combined criterion. Default: $\frac{\sigma_v}{\sigma_v + \sigma_g}$ [S3].
*   Connectivity: 26-neighbor (3D) connectivity is standard for volumetric data [S3].

**Edge Cases and Pitfalls:**
*   **Noise-induced Leakage:** Noisy data can cause features to grow into each other through thin connections (1-2 voxels wide) [S3]. This is mitigated by using $f_{cc}$ which uses gradient information to verify connectivity, or by post-processing cleanup to remove erroneous thin connections [S3].
*   **Seed Selection:** In noisy datasets, seed selection is difficult for small or thin regions. Interactive slicing and scatterplots (scalar vs. gradient magnitude) assist in selecting representative seeds [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def region_growing_segmentation(volume, seed_coords, k=1.0, p=None):
    """
    Segments a 3D volume using region growing from a seed point.
    
    Args:
        volume: 3D list of scalar values.
        seed_coords: Tuple (x, y, z) of the seed voxel.
        k: Strictness constant for cost functions.
        p: Weight for combined cost function. If None, calculated automatically.
        
    Returns:
        mask: 3D list of same shape as volume, with segment ID.
    """
    import math
    from collections import deque
    
    # Initialize mask: 0 = unvisited/background, 1 = segmented
    mask = [[[0 for _ in range(len(volume[0][0]))] for _ in range(len(volume[0]))] for _ in range(len(volume))]
    
    # Helper to get 26 neighbors
    def get_neighbors(coord, shape):
        x, y, z = coord
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz < shape[2]:
                        neighbors.append((nx, ny, nz))
        return neighbors

    # Helper to compute gradient magnitude (central difference)
    def compute_gradient_magnitude(vol, coord):
        x, y, z = coord
        gx = vol[min(x+1, len(vol)-1)][y][z] - vol[max(x-1, 0)][y][z]
        gy = vol[x][min(y+1, len(vol[0])-1)][z] - vol[x][max(y-1, 0)][z]
        gz = vol[x][y][min(z+1, len(vol[0][0])-1)] - vol[x][y][max(z-1, 0)]
        return math.sqrt(gx**2 + gy**2 + gz**2)

    # 1. Initialization
    seed_x, seed_y, seed_z = seed_coords
    seed_val = volume[seed_x][seed_y][seed_z]
    seed_grad = compute_gradient_magnitude(volume, seed_coords)
    
    # Get 26 neighbors of seed
    seed_neighbors = get_neighbors(seed_coords, (len(volume), len(volume[0]), len(volume[0][0])))
    
    # Compute standard deviations of neighbors
    neighbor_vals = [volume[nx][ny][nz] for nx, ny, nz in seed_neighbors]
    neighbor_grads = [compute_gradient_magnitude(volume, (nx, ny, nz)) for nx, ny, nz in seed_neighbors]
    
    mean_v = sum(neighbor_vals) / len(neighbor_vals)
    mean_g = sum(neighbor_grads) / len(neighbor_grads)
    sigma_v = math.sqrt(sum((val - mean_v)**2 for val in neighbor_vals) / len(neighbor_vals))
    sigma_g = math.sqrt(sum((grad - mean_g)**2 for grad in neighbor_grads) / len(neighbor_grads))
    
    # Handle division by zero if sigma is 0
    if sigma_v == 0: sigma_v = 1e-9
    if sigma_g == 0: sigma_g = 1e-9
    
    # Determine p
    if p is None:
        p = sigma_v / (sigma_v + sigma_g)
        
    # Queue for BFS
    queue = deque([seed_coords])
    mask[seed_x][seed_y][seed_z] = 1
    
    # 2. Iteration
    while queue:
        current = queue.popleft()
        current_val = volume[current[0]][current[1]][current[2]]
        current_grad = compute_gradient_magnitude(volume, current)
        
        neighbors = get_neighbors(current, (len(volume), len(volume[0]), len(volume[0][0])))
        
        for n in neighbors:
            if mask[n[0]][n[1]][n[2]] == 0: # Unvisited
                n_val = volume[n[0]][n[1]][n[2]]
                n_grad = compute_gradient_magnitude(volume, n)
                
                # Calculate cost functions
                f_ca = abs(n_val - seed_val) / (k * sigma_v)
                f_cb = abs(n_grad - seed_grad) / (k * sigma_g)
                f_cc = f_ca * p + f_cb * (1 - p)
                
                # Accept if cost < 1
                if f_cc < 1.0:
                    mask[n[0]][n[1]][n[2]] = 1
                    queue.append(n)
                    
    return mask
```

## Subtopics

### [Valley Cell Construction](9747-valley-cell-construction.md)
Valley Cell Construction decomposes a feature space into non-overlapping valley cells, where each cell contains exactly one isolated local maximum. It segments complex scalar fields into semantic regions based on gradient flow from maxima to minima, enabling clustering and transfer function design. Unlike [Watershed-based Morse-Smale Approximation](10474-watershed-based-morse-smale-approximation.md) which explicitly constructs the full Morse-Smale complex including ridges, this method focuses on partitioning the domain into cells bounded by valley lines.

### [Graph-based Isosurface Segmentation (Min-Cut)](9748-graph-based-isosurface-segmentation-min-cut.md)
This method segments a 3D volume by treating voxels containing a specific isosurface as nodes in a graph connected via 6-neighborhood, finding an optimal cut to separate user-defined foreground and background seed regions. Unlike traditional volume segmentation that operates on the entire voxel grid and suffers from label volume precision limits, this approach restricts the graph to the sparse subset of voxels intersecting the isosurface, integrating directly with isosurface rendering pipelines.

### [Restricted Region Growing](9750-restricted-region-growing.md)
Restricted Region Growing is a segmentation technique that defines rough locations for each material part in a volumetric model by growing regions from seed voxels, restricted by noise distribution to prevent leaking through weak boundaries. It serves as a fast pre-processing step to classify the main bodies of materials, thereby reducing the graph size for subsequent Graph-cut operations. Unlike general region growing, which is prone to leaking through weak spots in object boundaries, this method ensures robust segmentation by enforcing gradient and noise-distribution constraints during the growth process.

### [Watershed-based Morse-Smale Approximation](10474-watershed-based-morse-smale-approximation.md)
This method approximates the discrete Morse-Smale complex of a scalar field by intersecting watershed segmentations of the field and its complement, thereby avoiding the computationally expensive explicit extraction of critical points. It partitions a surface into monotonic regions based on a scalar function (e.g., atomic density), enabling the segmentation of features like protrusions and cavities in protein surfaces. Unlike sibling methods that rely on explicit critical point detection or graph cuts, this approach leverages the topological duality between a function and its inverse to define the complex structure implicitly through flow-based segmentation.

### [Global/Local Segmentation](10490-global-local-segmentation.md)
Global/Local Segmentation is a region-growing technique that mitigates errors from local decision-making by confining automatic segmentation to a user-specified mask. It sets itself apart from siblings like [Restricted Region Growing](9750-restricted-region-growing.md) by explicitly decoupling the spatial search domain (defined globally by the user) from the boundary optimization logic (which may use global criteria like dynamic programming).

### [Watershed Segmentation](13875-watershed-segmentation.md)
Watershed Segmentation is used in multimodal MRI volume rendering pipelines to generate brain and vessel masks from registered sequences, enabling the isolation of anatomical structures for visualization. It differs from sibling methods by relying on intensity subtraction and registered mask application rather than graph cuts or adaptive cost functions [G].

### [Adaptive Region Growing Cost Functions](14344-adaptive-region-growing-cost-functions.md)
Adaptive Region Growing Cost Functions are a set of criteria used to determine voxel membership during region growing, leveraging data values, gradient magnitudes, and their statistical properties to extract features robustly. Unlike methods that rely solely on data intensity or require post-processing adjacency checks to discard thin connections, this approach integrates gradient information directly into the cost function to better capture boundaries and handle noise. It builds on [Region Growing Segmentation](9712-region-growing-segmentation.md) by providing a flexible, adaptive mechanism for defining the "similarity" between a seed and candidate voxels [G].

### Magic Wand Tool for Sample Selection
A 2D segmentation tool based on Perona and Malik's anisotropic diffusion, used to alleviate the difficulty of perfectly drawing over feature boundaries with a lasso tool [S4, unofficial]. It solves the problem of manual boundary selection by numerically solving the diffusion equation $\frac{\partial S(t,x,y)}{\partial t} = \text{div}(g(|\nabla V(t,x,y)|) \nabla S(t,x,y))$ where $g(s) = v \cdot \exp(-s^2 / \kappa^2)$ [S4, unofficial]. Parameters $K$ ($\kappa$), iteration number $T$, and brush size are user-controllable, with regular term $v=1$ and normalization $h=1/(n+1)$ for stability [S4, unofficial].

### Explicit Segmentation via Filtering and Volume Growing
A preprocessing step to separate CSF, nerve roots, and bone structures from surrounding tissue using filtering and volume growing, necessary because CSF and discs have overlapping intensity values making implicit delineation difficult globally [S5]. The process involves noise reduction, semi-automatic volume growing within flexible bounding boxes, and isolation of target structures to allow separate transfer functions for color and opacity [S5].

### Brain Extraction (BET)
Automated brain extraction tool (BET) by Steve Smith (2002) used to strip away the scalp from MRI images to create high quality brain surface images [S6]. It uses a fractional intensity threshold (default 0.50) to estimate brain size [S6]. A key pitfall is that it starts stripping from the center of 'gravity' of the volume; if the COG is not near the center of the brain (e.g., clinical images with large neck portions), stripping may fail, requiring clipping of excess slices [S6].

### Active Contour Segmentation
A semi-automatic segmentation method to extract a volume containing the kidney by propagating 2D active contours across slices, used to create a mask for extracting the grayscale renal volume [S7, unofficial]. Steps include: 1) Manual initialization on a first slice, automatic adjustment, and propagation to subsequent slices; 2) Forming a closed 3D surface from external contours; 3) Dilating the binary volume to include all kidney information; 4) Using the dilated volume as a mask [S7, unofficial]. Processing time is approximately 3 minutes for an untrained user [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** Generally linear with respect to the number of voxels in the segmented region, $O(N_{region})$, as each voxel is visited once [G].
*   **Memory Usage:** Uses a second volume model of the same resolution as the input to store identifiers for each voxel [S1, unofficial].
*   **Measured Performance:** Region growing calculations took under 3 seconds on a PC with a 1.8GHz Pentium 4 processor for the plastic data set [S3].
*   **Strengths:**
    *   Semi-automatic: Requires minimal user input (seed points) [S3].
    *   Flexible: Can use various cost functions ($f_{ca}, f_{cb}, f_{cc}$) to handle different data characteristics [S3].
    *   Effective for homogeneous regions and boundary capture when using combined criteria [S3].
*   **Limitations:**
    *   Prone to leakage through noise causing growth through thin connections (1-2 voxels wide) if not restricted (e.g., by $f_{cc}$) [S3].
    *   Sensitive to seed selection; poor seed choice leads to incorrect segmentation [S3].
    *   May require post-processing cleanup to remove thin erroneous connections [S3].
*   **When to Use:** When features have distinct statistical properties (intensity/gradient) and the user can identify representative seed points [S3]. Useful for isolating specific structures in noisy data when combined with gradient-based criteria [S3].
*   **When Not to Use:** When boundaries are extremely weak or noisy without gradient support, or when global context is required to resolve ambiguities (consider Graph-cut or Active Contours) [G].

## Background
Region growing is a fundamental segmentation technique in image processing, with origins in the work of Ballard and Brown (1982) and Rosenfeld and Kak (1982) [S3]. In the context of volume data, it was adapted for nondestructive testing and industrial CT visualization, where it couples interactive browsing with local region growing to map input data into connected voxel sets [S3]. The method is similar to the "volume seedling" method introduced by Cohen et al. (1992) for identifying fine blood vessels in MRA data [S3]. It has been widely used in medical imaging for tasks such as brain extraction (BET by Steve Smith, 2002) [S6], kidney segmentation [S7, unofficial], and spinal structure isolation [S5].

## Sources
[S1] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S2] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S3] Visualizing industrial CT volume data for nondestructive testing applications, https://doi.org/10.1109/visual.2003.1250418, fetched 2026-10-27
[S4] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
[S5] Functional Analysis of the Vertebral Column Based on MR and Direct Volume Rendering, https://doi.org/10.1007/978-3-540-40899-4_42, fetched 2026-10-26
[S6] Volume Rendering the Cortex - University of South Carolina, https://people.cas.sc.edu/rorden/mricro/render/index.html, fetched 2026-10-27
[S7] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
