# Template-Based Correspondence Module
## Overview
The Template-Based Correspondence Module (TCM) is a method for non-photorealistic radiance field optimization that broadcasts style from a reference view to novel views by enforcing semantic correspondence consistency [S1]. It addresses the limitation of Reference Ray Registration (R3), which fails to register reference rays to occluded regions in 360° scenes, by using a content-style mapping template to guide stylization across the entire scene [S1].
## How it works
**Inputs and Outputs:**
*   **Inputs:** $\omega_P$ (photorealistic radiance field), $\omega_{NP}$ (non-photorealistic radiance field to optimize), $I_R$ (content reference image), $S_R$ (style reference image), $\phi$ (camera pose for a content domain view), and $\phi_R$ (reference camera pose) [S1].
*   **Outputs:** Optimized $\omega_{NP}$ and stylized novel views rendered from $\omega_{NP}$ [S1].

**Data Structures:**
*   **Feature Maps:** 2D semantic feature maps $F_I$, $F_{IR}$, $F_{SR}$, $F_G$, and $\hat{F}_S$ extracted via a pre-trained VGG16 network [S1]. Features used for $L_{feat}$ are concatenated from stages 3 and 4 (relu 3*, relu 4*) [S1].
*   **Color Patches:** Average color values $\bar{C}$ computed at feature-level grid indices [S1].

**Parameters:**
*   $\lambda_0$: Balancing factor for feature loss, set to $5 \times 10^{-3}$ [S1].
*   $\lambda_c$: Balancing factor for color loss, set to $5$ [S1].
*   $\lambda_r, \lambda_f$: Balancing factors for reference and feature terms in the total objective, set to $1$ [S1].
*   $dist(a, b)$: Distance metric between feature vectors, implemented as cosine distance [S1].

**Steps:**
1.  **Extract Reference Features:** Compute semantic feature maps $F_{IR}$ from content reference $I_R$ and $F_{SR}$ from style reference $S_R$ using a pre-trained VGG16 extractor [S1].
2.  **Render and Extract Content Features:** For a content domain view $I$ rendered from $\omega_P$ under camera pose $\phi$, compute its semantic feature map $F_I$ using the same VGG16 extractor [S1].
3.  **Construct Guidance Feature ($F_G$):** Perform a search-and-replace process to map the reference style to the current content view [S1]. For each 2D position $(i, j)$ in $F_I$:
    *   Find the index $(i^*, j^*)$ in $F_I$ that minimizes the distance to the reference feature $F_{IR}$ at $(i, j)$:
        $$ (i^*, j^*) = \arg \min_{i_0, j_0} dist(F_I(i_0, j_0), F_{IR}(i, j)) $$
    *   Set the guidance feature at $(i, j)$ to the style reference feature at the matched index:
        $$ F_G(i, j) = F_{SR}(i^*, j^*) $$
    [S1]
4.  **Render Stylized View:** Render a stylized view $S$ from the non-photorealistic radiance field $\omega_{NP}$ under the same camera pose $\phi$ [S1].
5.  **Extract Stylized Features:** Compute the semantic feature map $\hat{F}_S$ for the stylized view $S$ using the VGG16 extractor [S1].
6.  **Compute Feature Loss ($L_{feat}$):** Enforce implicit feature-level supervision by forcing $\hat{F}_S$ to imitate $F_G$ and match the content structure $F_I$:
    $$ L_{feat} = \frac{1}{N} \sum_{i,j} dist(F_G(i, j), \hat{F}_S(i, j)) + \lambda_0 \| F_I(i, j) - \hat{F}_S(i, j) \|_2^2 $$
    where $N$ is the total number of pixels/elements [S1].
7.  **Compute Color Loss ($L_{color}$):** Address color mismatches that cosine distance optimization cannot eliminate by transferring average color in patches [S1]. For each position $(i, j)$, let $\bar{C}_{NP}$ be the average color of the patch in the stylized view at $(i, j)$, and $\bar{C}_R(i^*, j^*)$ be the average color of the reference patch matched by the feature distance minimization in Step 3:
    $$ L_{color} = \frac{1}{N} \sum_{i,j} \| \bar{C}_{NP}(i, j) - \bar{C}_R(i^*, j^*) \|_2^2 $$
    [S1]
8.  **Optimize:** Minimize the total objective $L_{NP} = \lambda_f L_{feat} + \lambda_r L_{ref} + \lambda_c L_{color}$ to update $\omega_{NP}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cosine_distance(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return 1.0 - dot / (norm_a * norm_b) if norm_a > 0 and norm_b > 0 else 0.0

def squared_l2_norm(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))

def mean_grid(grid):
    return sum(val for row in grid for val in row) / (len(grid) * len(grid[0]))

def extract_features(image):
    # Pre-trained VGG16 extractor applied to image [S1]
    return image

def render_radiance_field(field, pose):
    # Renders image from radiance field at given pose [S1]
    return field

def get_patch_average_color(view, i, j):
    # Returns average color of the patch at feature-level index (i, j) [S1]
    return view[i][j]

def get_patch_average_color_from_reference(match_idx):
    # Returns average color of reference patch matched by feature distance [S1]
    return match_idx

def compute_reference_loss(field, pose):
    # Computes L_ref from Reference Ray Registration (R3) [S1]
    return 0.0

def template_based_correspondence_module(omega_P, omega_NP, I_R, S_R, phi, phi_R, lambda_0=5e-3, lambda_c=5, lambda_f=1, lambda_r=1):
    # 1. Extract Reference Features
    F_IR = extract_features(I_R)
    F_SR = extract_features(S_R)

    # 2. Render and Extract Content Features
    I = render_radiance_field(omega_P, phi)
    F_I = extract_features(I)

    H, W = len(F_I), len(F_I[0])
    F_G = [[None for _ in range(W)] for _ in range(H)]
    matches = [[(0, 0) for _ in range(W)] for _ in range(H)]

    # 3. Construct Guidance Feature F_G
    for i in range(H):
        for j in range(W):
            target = F_IR[i][j]
            min_dist = float('inf')
            best_idx = (0, 0)
            for i0 in range(H):
                for j0 in range(W):
                    d = cosine_distance(F_I[i0][j0], target)
                    if d < min_dist:
                        min_dist = d
                        best_idx = (i0, j0)
            matches[i][j] = best_idx
            i_star, j_star = best_idx
            F_G[i][j] = F_SR[i_star][j_star]

    # 4. Render Stylized View
    S = render_radiance_field(omega_NP, phi)

    # 5. Extract Stylized Features
    F_S_hat = extract_features(S)

    # 6. Compute Feature Loss
    feat_dist = [[cosine_distance(F_G[i][j], F_S_hat[i][j]) for j in range(W)] for i in range(H)]
    content_dist = [[squared_l2_norm(F_I[i][j], F_S_hat[i][j]) for j in range(W)] for i in range(H)]
    L_feat = mean_grid(feat_dist) + lambda_0 * mean_grid(content_dist)

    # 7. Compute Color Loss
    C_NP = [[get_patch_average_color(S, i, j) for j in range(W)] for i in range(H)]
    C_R = [[get_patch_average_color_from_reference(matches[i][j]) for j in range(W)] for i in range(H)]
    color_dist = [[squared_l2_norm(C_NP[i][j], C_R[i][j]) for j in range(W)] for i in range(H)]
    L_color = mean_grid(color_dist)

    # 8. Total Loss and Optimization
    L_ref = compute_reference_loss(omega_NP, phi_R)
    L_total = lambda_f * L_feat + lambda_r * L_ref + lambda_c * L_color
    # Update omega_NP using gradient descent on L_total [S1]
    # Optimize patch-wise following gradient cache strategy to save memory [S1]
    return omega_NP, L_total
```

**Edge Cases and Pitfalls:**
*   **Memory Limitation:** Semantic features are extracted at the image level, which can cause memory overflow during back-propagation [S1]. The optimization of $\omega_{NP}$ must be performed patch-wise following the gradient cache strategy [S1].
*   **Color Mismatch:** Cosine distance optimization alone cannot eliminate color mismatches [S1]. The coarse color-matching loss $L_{color}$ is required to address this [S1].
*   **Occlusion:** TCM is specifically designed to handle occluded regions in 360° scenes where R3 fails, by leveraging semantic consistency across the entire scene [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** High, due to storing feature maps for multiple views and the need for gradient caching during patch-wise optimization [S1].
*   **Strengths:** Overcomes occlusion issues in 360° scenes by broadcasting style based on semantic correspondence rather than just geometric ray registration [S1].
*   **Limitations:** Relies on the assumption that semantic correspondence is consistent before and after stylization [S1]. Computationally expensive due to feature matching and VGG16 extraction [S1].
*   **When to use:** When stylizing 360° scenes with significant occlusions where reference-based ray registration fails to cover all regions [S1].
*   **When not to use:** Not given in the sources.

## Background
The Template-Based Correspondence Module was introduced in the Ref-NPR paper [S1]. It builds on the Reference Ray Registration (R3) method, addressing its inability to handle occluded regions in 360° scenes [S1]. The method leverages the common assumption in scene stylization that semantic correspondence remains consistent across stylization [S1]. It uses VGG16 as the semantic feature extractor, following practices in prior work [S1]. The implementation is based on the ARF codebase and uses Plenoxels for scene representation [S1].

## Sources
[S1] Ref-NPR: Reference-Based Non-Photorealistic Radiance Fields for Controllable Scene Stylization, https://doi.org/10.1109/cvpr52729.2023.00413, fetched 2026-10-26
