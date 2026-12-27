# 3D Instance Segmentation with Contrastive Learning

Also called: Contrastive 3DGS Segmentation

## Overview
This method segments 3D Gaussian primitives into distinct object instances by training per-Gaussian semantic features using contrastive learning on 2D masks derived from text queries [S1]. It solves the problem of assigning semantic identity to Gaussian primitives, which do not strictly model object geometry and often include low-opacity primitives or large primitives shared among objects [S1]. It differs from sibling methods by relying on interactive 2D mask generation via GroundingDINO and SAM-HQ, followed by contrastive feature optimization and space-carving post-processing, rather than language-guided training or generalizable encoders [S1, 12438-langsplat-training-procedure.md, 16774-generalizable-semantic-gaussian-splatting.md].

## How it works
**Inputs:**
- A set of training images and camera poses [S1].
- A text query for each instance to be segmented (e.g., "pillar") [S1].
- Pre-trained 3D Gaussian Splatting parameters $\Theta_i = \{x_i, q_i, s_i, \alpha_i, c_i\}$ [S1, 15902-feature-3d-gaussian-splatting.md].

**Outputs:**
- A set of segmented instances $I_1, \dots, I_M$, where each instance is a subset of Gaussian primitives [S1].
- 2D masks $\{M_{q,j}\}$ for each instance $q$ in each training view $j$ [S1].

**Data Structures:**
- Per-Gaussian trainable feature vector $f_i \in \mathbb{R}^d$ (dimension $d$ not specified in sources) [S1].
- 2D masks $M_{q,j}$: Binary masks for instance $q$ in view $j$ [S1].

**Parameters:**
- Push loss margin: 0.3 [S1].
- Hard case threshold: 0.5 [S1].
- Feature similarity threshold $\tau$: 0.1 [S1].
- Pixel sampling counts: $M_u = 4096$ (pixels per image), $M_s = 4096$ (pixels per mask) [S1].
- Regularization weights: $\lambda_{\text{opacity}}$, $\lambda_{\text{scale}}$ (values not given in sources) [S1].

**Steps:**

1. **Generate 2D Masks:**
   For each training view and text query, use GroundingDINO to output bounding boxes [S1]. Feed these boxes to SAM-HQ to output 2D masks per instance [S1]. Define the "background" mask as the complement of the union of all instance masks [S1].

2. **Regularize 3DGS Training:**
   During the initial 3DGS optimization, add L1 regularization to opacity $\mathbf{o}_i$ and scaling $\mathbf{s}_i$ to discourage low-opacity primitives under surfaces and large primitives shared among objects [S1]:
   $$ \mathcal{L}_{\text{reg}} = \lambda_{\text{opacity}} \frac{1}{N} \sum_{i=1}^N \mathbf{o}_i + \lambda_{\text{scale}} \frac{1}{N} \sum_{i=1}^N \mathbf{s}_i $$
   where $N$ is the number of Gaussian primitives [S1].

3. **Train Per-Gaussian Features:**
   After 3DGS training is complete, the contrastive features are trained [S1]. Rasterize these features into per-pixel features $\hat{f}_p$ using standard alpha blending [S1]. Sample pixel pairs to compute contrastive loss [S1]:
   - Sample $M_u$ pixels uniformly in the image and $M_s$ pixels per mask [S1].
   - If two pixels belong to the same 2D mask, compute the pull loss (cosine distance) to pull their features together [S1].
   - If two pixels belong to different masks, compute the push loss (cosine distance) with a margin of 0.3 to push their features apart [S1].
   - Add extra loss terms for "hard cases" where the distance between features of different masks is larger than 0.5 [S1].
   - Weight the pull loss by the ratio of negative-to-positive pairs to counter imbalance [S1].
   - Include a regularization term to encourage rendered features $\hat{f}$ to be unit norm [S1].

4. **Interactive Segmentation:**
   User clicks inside the mask of an instance in any training view [S1]. Select the rendered feature $f_q$ corresponding to the clicked pixel as the query feature [S1]. Compute 2D masks $\{M_{q,j}\}$ for instance $q$ in each training view $j$ by comparing rendered features with $f_q$ [S1]. Segment instance $I_q$ by selecting all Gaussians with features $f_i$ such that $d(f_i, f_q) \leq \tau$, where $d$ is cosine distance and $\tau = 0.1$ [S1].

5. **Post-processing (Space Carving):**
   Remove residual Gaussians from the background reconstruction [S1]. For each Gaussian, check if at least one of the following conditions is met in *every* training image:
   1. Center projects inside instance 2D masks $\{M_{q,j}\}$ [S1].
   2. Center projects outside image boundary [S1].
   3. Center is not visible in current camera (e.g., behind camera) [S1].
   If met for all views, remove the Gaussian from the background [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return math.sqrt(dot(a, a))

def cosine_distance(a, b):
    na, nb = norm(a), norm(b)
    if na < 1e-6 or nb < 1e-6: return 0.0
    return 1.0 - dot(a, b) / (na * nb)

def project_center(center, camera):
    # Standard perspective projection returning (u, v, depth)
    # Assumes camera has intrinsic K and extrinsic [R|t]
    pass # Standard projection math [G]

def is_behind_camera(center, camera):
    # Check if center is behind the camera plane
    pass # Standard view-space depth check [G]

def is_inside_image(u, v, width, height):
    return 0 <= u < width and 0 <= v < height

def gaussian_pdf(u, v, sigma_u, sigma_v):
    return math.exp(-0.5 * ((u/sigma_u)**2 + (v/sigma_v)**2))

def rasterize_features(gaussians, pixel, camera, width, height):
    overlapping = [g for g in gaussians if is_inside_image(*project_center(g.center, camera), width, height)]
    overlapping.sort(key=lambda g: g.depth(camera))
    alpha_blend = 0.0
    feature = [0.0] * len(gaussians[0].feature)
    for g in overlapping:
        u, v = project_center(g.center, camera)
        alpha = g.alpha * gaussian_pdf(u, v, g.scale_u, g.scale_v)
        alpha = min(alpha, 1.0)
        feature = [f * (1.0 - alpha) + gf * alpha for f, gf in zip(feature, g.feature)]
        alpha_blend += alpha
        if alpha_blend >= 1.0: break
    return [f / max(alpha_blend, 1e-6) for f in feature]

def train_contrastive_features(gaussians, training_views, masks, M_u=4096, M_s=4096):
    # Initialize features randomly
    for g in gaussians:
        g.feature = [random.gauss(0, 1) for _ in range(len(g.feature))]
        g.feature = [f / norm(g.feature) for f in g.feature]

    for epoch in range(100):
        for view in training_views:
            sampled_pixels = []
            # Sample M_u pixels uniformly in image
            for _ in range(M_u):
                u = random.randint(0, view.width - 1)
                v = random.randint(0, view.height - 1)
                sampled_pixels.append((u, v))
            # Sample M_s pixels per mask
            for mask_id, mask_pixels in masks[view.id].items():
                for _ in range(M_s):
                    sampled_pixels.append(random.choice(mask_pixels))

            pixel_features = {p: rasterize_features(gaussians, p, view.camera, view.width, view.height) for p in sampled_pixels}

            loss = 0.0
            positive_dists = []
            negative_dists = []

            for p1 in sampled_pixels:
                for p2 in sampled_pixels:
                    if p1 == p2: continue
                    f1, f2 = pixel_features[p1], pixel_features[p2]
                    dist = cosine_distance(f1, f2)

                    if masks[view.id].get(p1) == masks[view.id].get(p2):
                        positive_dists.append(dist)
                    else:
                        negative_dists.append(dist)
                        if dist > 0.5:
                            loss += dist - 0.5

            if positive_dists:
                pull = sum(positive_dists) / len(positive_dists)
                weight = len(negative_dists) / max(len(positive_dists), 1)
                loss += weight * pull

            if negative_dists:
                push = sum(max(0, 0.3 - d) for d in negative_dists)
                loss += push

            norm_loss = sum(abs(norm(f) - 1.0) for f in pixel_features.values()) / len(pixel_features)
            loss += norm_loss

            # Standard optimizer step [G]
            # apply_gradients(gaussians, loss)

def segment_instance(query_pixel, gaussians, training_views, masks, tau=0.1):
    query_feature = rasterize_features(gaussians, query_pixel, query_pixel.camera, query_pixel.width, query_pixel.height)
    instance_gaussians = [g for g in gaussians if cosine_distance(g.feature, query_feature) <= tau]

    instance_masks = {}
    for view in training_views:
        view_pixels = []
        for u in range(view.width):
            for v in range(view.height):
                p = (u, v)
                f = rasterize_features(gaussians, p, view.camera, view.width, view.height)
                if cosine_distance(f, query_feature) <= tau:
                    view_pixels.append(p)
        instance_masks[view.id] = view_pixels

    return instance_gaussians, instance_masks

def space_carving(gaussians, instance_masks, training_views):
    to_remove = []
    for g in gaussians:
        should_remove = True
        for view in training_views:
            u, v = project_center(g.center, view.camera)
            inside = any((u, v) in inst for inst in instance_masks.values())
            outside = not is_inside_image(u, v, view.width, view.height)
            behind = is_behind_camera(g.center, view.camera)
            if not (inside or outside or behind):
                should_remove = False
                break
        if should_remove:
            to_remove.append(g)
    for g in to_remove:
        gaussians.remove(g)
```

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Measured Performance:** Not given in the sources [S1].
- **Scaling:** Not given in the sources [S1].
- **Strengths:** Interactive segmentation requires only one click per instance [S1]. 2D masks aggregate information from all views, resulting in better masks than SAM-HQ alone [S1]. Regularization and post-processing improve visual quality [S1].
- **Limitations:** Low-opacity Gaussians under surfaces may not receive enough gradients [S1]. Large Gaussians shared among objects may get conflicting gradients [S1]. Residual Gaussians may remain, requiring space carving [S1].
- **When to use:** When interactive segmentation of specific instances in a 3DGS scene is required, and text queries can be provided [S1].
- **When not to use:** Requires user interaction to select a query feature per instance, making it unsuitable for fully automatic batch processing [S1].

## Background
The method is described in "Splat and Replace: 3D Reconstruction with Repetitive Elements" [S1]. It builds on previous work [Bhalgat et al. 2023; Fan et al. 2023] and uses contrastive learning [Radford et al. 2021] [S1]. It addresses challenges in applying contrastive learning to 3DGS, such as low-opacity primitives and shared large primitives [S1].

## Sources
[S1] Splat and Replace: 3D Reconstruction with Repetitive Elements, https://doi.org/10.1145/3721238.3730727, fetched 2026-10-26
