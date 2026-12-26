# Assets Mining on Ground Feature Plane

Also called: Feature Plane Segmentation for Object Extraction, Ground Feature Plane Assets Mining

## Overview
Assets Mining on Ground Feature Plane is a post-processing technique for extracting individual object representations from a learned ground feature plane representation [S1]. It solves the problem of isolating specific scene elements (assets) from a continuous neural field by segmenting the 2D density feature plane into clusters and detecting contours to obtain bounding boxes and enclosed feature patches [S1]. It differs from its siblings by focusing on unsupervised extraction and reconfiguration of object-centric patches from the ground plane, rather than just efficient rendering or hierarchical scene modeling [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A learned ground feature plane representation consisting of a density plane $M_\sigma$ and a color plane $M_{rgb}$ (or $M_c$) [S1]. Optionally, a DINO feature plane $M_{dino}$ for complex real-world scenes [S1].
*   **Output:** A set of object neural representations $P = \{(p_\sigma, p_c)\}$, where each pair represents the feature patches for density and color enclosed within the bounding box of a detected object [S1].

**Data Structures:**
*   $M_\sigma$: 2D grid storing density features [S1].
*   $M_{rgb}$: 2D grid storing color features [S1].
*   $M_{dino}$: 2D grid storing DINO semantic features (optional) [S1].
*   $P$: List of tuples, each containing a sub-grid (patch) from $M_\sigma$ and $M_{rgb}$ [S1].

**Steps:**
1.  **Select Density Plane:** Use $M_\sigma$ for segmentation because it exhibits sharper object boundaries compared to the color plane $M_{rgb}$ [S1]. This preference is attributed to the neural rendering mechanism where the model learns a clean density field first to guide color learning [S1].
2.  **Segmentation:** Apply K-means clustering to $M_\sigma$ to segment it into clusters [S1]. The number of clusters $K$ is a customizable parameter [S1].
3.  **Binary Mask Generation:** Convert the clustering result into a binary mask for each cluster of interest [S1].
4.  **Contour Detection:** Apply contour detection to the binary mask to locate each object and generate a set of bounding boxes [S1].
5.  **Patch Extraction:** For each bounding box, extract the corresponding feature patches from $M_\sigma$ and $M_{rgb}$ [S1]. These patches form the object neural representations $P = \{(p_\sigma, p_c)\}$ [S1].
6.  **Hierarchical Unpacking (Optional):** For complex hierarchical scenes (e.g., computer on table on floor), repeat the clustering step on the remaining background or specific regions to gradually unpack the scene structure [S1].
7.  **Semantic Guidance (Optional):** For real-world scenes, learn a separate DINO ground feature plane $M_{dino}$ to provide explicit indications of object presence, allowing object discovery on the field with the most distinctive features [S1].
8.  **Scene Editing (Application):** To edit the scene, "paste" an object feature patch $(p_\sigma^i, p_c^i) \in P$ to a designated location on $M_\sigma$ and $M_{rgb}$ to insert object $i$ [S1]. The edited ground feature planes $M' = (M'_\sigma, M'_c)$ are paired with the original vertical feature axes $H = (H_\sigma, H_c)$ to decode 3D information using the original decoders $Dec_\sigma$ and $Dec_{rgb}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def assets_mining(M_sigma, M_rgb, M_dino=None, K=2, use_dino=False):
    """Extract object patches from ground feature planes."""
    # Step 1: Select feature plane
    plane = M_dino if use_dino and M_dino is not None else M_sigma
    H, W, C = len(plane), len(plane[0]), len(plane[0][0])

    # Step 2: K-means clustering
    # Initialize centroids with first K available pixels
    centroids = []
    idx = 0
    for y in range(H):
        for x in range(W):
            if idx < K:
                centroids.append(plane[y][x][:])
                idx += 1
    labels = [[0]*W for _ in range(H)]
    for iteration in range(100):
        new_labels = [[0]*W for _ in range(H)]
        for y in range(H):
            for x in range(W):
                vec = plane[y][x]
                min_dist, best_k = float('inf'), 0
                for k in range(K):
                    dist = sum((vec[c] - centroids[k][c])**2 for c in range(C))
                    if dist < min_dist:
                        min_dist, best_k = dist, k
                new_labels[y][x] = best_k
        if new_labels == labels:
            break
        labels = new_labels
        for k in range(K):
            count = 0
            new_centroid = [0.0]*C
            for y in range(H):
                for x in range(W):
                    if labels[y][x] == k:
                        for c in range(C):
                            new_centroid[c] += plane[y][x][c]
                        count += 1
            if count > 0:
                for c in range(C):
                    centroids[k][c] = new_centroid[c] / count

    # Step 3 & 4: Binary mask and contour detection for bounding boxes
    objects = []
    for k in range(K):
        mask = [[labels[y][x] == k for x in range(W)] for y in range(H)]
        contours = extract_contours(mask)
        for contour in contours:
            if len(contour) < 3:
                continue
            ys = [p[0] for p in contour]
            xs = [p[1] for p in contour]
            x_min, y_min = min(xs), min(ys)
            x_max, y_max = max(xs), max(ys)
            # Step 5: Extract patches
            patch_sigma = [row[x_min:x_max+1] for row in M_sigma[y_min:y_max+1]]
            patch_rgb = [row[x_min:x_max+1] for row in M_rgb[y_min:y_max+1]]
            objects.append((patch_sigma, patch_rgb))
    return objects

def extract_contours(mask):
    """Simple contour extraction returning list of (y, x) points."""
    H, W = len(mask), len(mask[0])
    visited = [[False]*W for _ in range(H)]
    contours = []
    for y in range(H):
        for x in range(W):
            if mask[y][x] and not visited[y][x]:
                contour = []
                stack = [(y, x)]
                while stack:
                    cy, cx = stack.pop()
                    if not mask[cy][cx] or visited[cy][cx]:
                        continue
                    visited[cy][cx] = True
                    contour.append((cy, cx))
                    for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                        ny, nx = cy+dy, cx+dx
                        if 0 <= ny < H and 0 <= nx < W and mask[ny][nx] and not visited[ny][nx]:
                            stack.append((ny, nx))
                contours.append(contour)
    return contours

def edit_scene(M_sigma, M_rgb, object_patches, target_location):
    """Insert an object into the scene by pasting its feature patches."""
    patch_sigma, patch_rgb = object_patches
    x, y = target_location
    h, w = len(patch_sigma), len(patch_sigma[0])
    M_prime_sigma = [row[:] for row in M_sigma]
    M_prime_rgb = [row[:] for row in M_rgb]
    for dy in range(h):
        for dx in range(w):
            M_prime_sigma[y+dy][x+dx] = patch_sigma[dy][dx]
            M_prime_rgb[y+dy][x+dx] = patch_rgb[dy][dx]
    return M_prime_sigma, M_prime_rgb
```

**Parameters:**
*   $K$: Number of clusters for K-means. Customizable based on desired object granularity [S1].
*   `use_dino`: Boolean flag to use DINO plane for segmentation [S1].

**Edge Cases and Pitfalls:**
*   **Hierarchical Scenes:** Objects arranged hierarchically (e.g., computer on table) may require repeated clustering to unpack [S1].
*   **Real-world Complexity:** Standard density planes may not provide clear object boundaries in complex real-world scenes; using a DINO plane $M_{dino}$ is recommended [S1].
*   **Plane Selection:** The density plane $M_\sigma$ is preferred over $M_{rgb}$ for segmentation because it exhibits sharper object boundaries [S1].

## Subtopics

### [Neural Groundplans / SUDS](22036-neural-groundplans-suds.md)
Unsupervised methods deriving object-centric 3D representations from dynamic fields using connected-component labeling in feature space. They differ by relying on feature clustering and density thresholds rather than semantic labels, and explicitly disentangle static and dynamic features via ground-aligned 2D grids.

## Operating characteristics
*   **Time Complexity:** Dominated by K-means clustering on the 2D feature plane and contour detection [S1]. Complexity depends on the resolution of the feature plane and the number of clusters $K$ [S1].
*   **Memory Complexity:** Requires storing the feature planes $M_\sigma, M_{rgb}$ and the extracted patches $P$ [S1].
*   **Strengths:** Enables intuitive scene editing by allowing users to "paste" object patches [S1]. Provides unsupervised object extraction [S1].
*   **Limitations:** Relies on the quality of the learned feature planes; sharp boundaries in $M_\sigma$ are crucial [S1]. Hierarchical scenes may require multiple passes [S1].
*   **When to Use:** When object-level manipulation or extraction is needed from a ground feature plane representation [S1].
*   **When Not to Use:** Not given in the sources.

## Background
The method originates from the AssetField paper, which introduces ground feature plane representations for neural rendering [S1]. It builds on the principle that density fields guide color field learning, resulting in sharper boundaries in the density feature plane [S1]. The technique leverages standard computer vision tools (K-means, contour detection) to bridge the gap between continuous neural fields and discrete object representations [S1].

## Sources
[S1] AssetField: Assets Mining and Reconfiguration in Ground Feature Plane Representation, https://doi.org/10.1109/iccv51070.2023.00301, fetched 2026-10-29
