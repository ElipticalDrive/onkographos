# Connected Component Segmentation

Also called: Largest Connected Component Extraction, Spine Segmentation via Otsu Thresholding and Connected Components

## Overview
This method isolates the spine from medical volume data by combining automatic thresholding with connected component analysis [S1, unofficial]. It differs from general [Connected Component Labeling](20133-connected-component-labeling.md) by explicitly selecting the largest connected component as the final segmentation mask to filter out noise and smaller artifacts [S1, unofficial].

## How it works
**Inputs:** 3D volume data $V$ (float or int) [S1, unofficial].
**Outputs:** Binary segmentation mask $M$ (uint8, 1 for spine, 0 otherwise) [S1, unofficial].

1.  **Thresholding:** Compute an automatic threshold $T$ using Otsu's method on $V$ [S1, unofficial]. Create a binary mask $B$ where $B(x,y,z) = 1$ if $V(x,y,z) > T$, else $0$ [S1, unofficial].
2.  **Labeling:** Label connected components in $B$ using `connectivity=1` and return the number of labels $N$ [S1, unofficial]. Let $L(x,y,z)$ be the label ID for each voxel.
3.  **Selection:** Calculate the area (voxel count) for each label $k \in \{1, \dots, N\}$ [S1, unofficial]. Identify the label $k_{\text{max}}$ with the maximum area [S1, unofficial].
4.  **Masking:** Generate $M$ where $M(x,y,z) = 1$ if $L(x,y,z) == k_{\text{max}}$, else $0$ [S1, unofficial]. Cast $M$ to uint8 [S1, unofficial].

**Parameters:**
*   Connectivity: `1` (4-connectivity in 2D slice context) [S1, unofficial].
*   Thresholding: Otsu's method [S1, unofficial].

**Edge cases and pitfalls:** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def connected_component_segmentation(volume: list[list[list[float]]]) -> list[list[list[int]]]:
    # Step 1: Otsu Thresholding
    hist = [0] * 256
    for z in range(len(volume)):
        for y in range(len(volume[0])):
            for x in range(len(volume[0][0])):
                idx = int(volume[z][y][x]) % 256
                hist[idx] += 1
    total = sum(hist)
    sum_all = sum(i * hist[i] for i in range(256))
    sum_bg = 0
    wt_bg = 0
    max_var = 0.0
    T = 0
    for t in range(256):
        wt_bg += hist[t]
        if wt_bg == 0: continue
        wt_fg = total - wt_bg
        if wt_fg == 0: break
        sum_bg += t * hist[t]
        mu_bg = sum_bg / wt_bg
        mu_fg = (sum_all - sum_bg) / wt_fg
        var = wt_bg * wt_fg * (mu_bg - mu_fg) ** 2
        if var > max_var:
            max_var = var
            T = t

    # Create binary mask
    binary_mask = [[1 if volume[z][y][x] > T else 0 for x in range(len(volume[0][0]))] for y in range(len(volume[0]))] for z in range(len(volume))]

    # Step 2: Connected Component Labeling (connectivity=1)
    labels = [[0] * len(binary_mask[0][0]) for _ in range(len(binary_mask[0]))]
    num_labels = 0
    for z in range(len(binary_mask)):
        for y in range(len(binary_mask[0])):
            for x in range(len(binary_mask[0][0])):
                if binary_mask[z][y][x] == 1 and labels[z][y][x] == 0:
                    num_labels += 1
                    queue = [(z, y, x)]
                    labels[z][y][x] = num_labels
                    while queue:
                        cz, cy, cx = queue.pop(0)
                        # 4-connectivity neighbors in 2D slice
                        for dz, dy, dx in [(0, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0)]:
                            nz, ny, nx = cz + dz, cy + dy, cx + dx
                            if 0 <= nz < len(binary_mask) and 0 <= ny < len(binary_mask[0]) and 0 <= nx < len(binary_mask[0][0]):
                                if binary_mask[nz][ny][nx] == 1 and labels[nz][ny][nx] == 0:
                                    labels[nz][ny][nx] = num_labels
                                    queue.append((nz, ny, nx))

    # Step 3: Identify Largest Component
    areas = [0] * (num_labels + 1)
    for z in range(len(labels)):
        for y in range(len(labels[0])):
            for x in range(len(labels[0][0])):
                areas[labels[z][y][x]] += 1
    largest_label = max(range(1, num_labels + 1), key=lambda k: areas[k])

    # Step 4: Create Final Mask
    segmentation_mask = [[1 if labels[z][y][x] == largest_label else 0 for x in range(len(labels[0][0]))] for y in range(len(labels[0]))] for z in range(len(labels))]
    return segmentation_mask
```

## Subtopics

### [Connected Component Labeling via Union-Find](14247-connected-component-labeling-via-union-find.md)
Groups same-color pixels into connected components using Union-Find with Chebyshev distance. Sets itself apart by allowing configurable neighborhood ranges for distinct color regions. Choose for raster images prior to 3D manufacturing format generation.

### [Level-Set Graph Traversal for IV Decomposition](19443-level-set-graph-traversal-for-iv-decomposition.md)
Determines inclusion relationships and decomposition order of Isosurface Volumes by traversing a level-set graph from exterior inward. Sets itself apart by explicitly constructing a topological graph to manage inclusions. Choose when visualizing interior structures without occlusion.

## Operating characteristics
**Time Complexity:** Dominated by Otsu thresholding ($O(N)$) and Connected Component Labeling ($O(N \alpha(N))$ with Union-Find) [G].
**Memory Complexity:** $O(N)$ for binary mask, labels, and areas [G].
**Strengths:** Automatic thresholding removes manual parameter tuning [G]. Largest component selection effectively filters noise [G].
**Limitations:** Relies on Otsu's assumption of bimodal histogram, which may fail in complex medical data [G]. Connectivity definition (4 vs 8/26) significantly impacts results [G].
**When to use:** Spine segmentation in medical volumes where the spine is the dominant high-intensity structure [S1, unofficial].

## Background
Developed for medical image processing to segment the spine [S1, unofficial]. It is implemented as part of a GPU-based visualization pipeline [S1, unofficial].

## Sources
[S1] GitHub - priscilla100/medical_volume_renderer, https://github.com/priscilla100/medical_volume_renderer/, fetched 2026-10-29 (unofficial)
