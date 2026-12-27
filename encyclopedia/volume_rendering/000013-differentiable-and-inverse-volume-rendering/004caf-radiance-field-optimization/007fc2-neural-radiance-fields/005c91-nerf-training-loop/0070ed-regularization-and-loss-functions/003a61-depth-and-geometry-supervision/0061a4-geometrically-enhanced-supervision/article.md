# Geometrically Enhanced Supervision

Also called: Feature Splatting Supervision, MVS Feature Loss

## Overview
Geometrically Enhanced Supervision (GES) is a regularization technique for 3D Gaussian Splatting that prevents geometric degradation under sparse views by incorporating off-the-shelf Multi-View Stereo (MVS) features into the Gaussian primitives [S1]. Unlike standard methods that rely solely on photometric color loss—where color tends to overfit sparse input views at the expense of geometry—GES enforces consistency with expressive MVS feature maps [S1]. It distinguishes itself from sibling methods like [Depth and Geometry Supervision](8727-depth-and-geometry-supervision.md) by operating in the feature space rather than the depth or color space, and by explicitly fixing the sampled feature and color values during optimization to isolate geometry learning [S1].

## How it works
**Inputs:**
- A set of input images $\{I_i\}_{i=1}^N$ with known camera poses [G].
- A Feature Pyramid Network (FPN) from an MVS network (specifically CLMVSNet [S1]) to extract feature maps $\{F_i\}_{i=1}^N$ [S1].
- A set of 3D Gaussian primitives, each defined by position $\mathbf{p}$, opacity $\alpha$, and attributes including color $\mathbf{c}$ and MVS feature $\mathbf{f}$ [S1].

**Outputs:**
- Updated Gaussian primitives with optimized geometry (position, scale, orientation) while maintaining fixed color and feature attributes [S1].
- Rendered feature maps $\hat{\mathbf{f}}$ for the loss calculation [S1].

**Data Structures:**
- **Gaussian Primitive:** Stores 3D position $\mathbf{p}_{ij}$, opacity $\alpha_m$, color $\mathbf{c}_{ij}$, and MVS feature vector $\mathbf{f}_{ij}$ [S1].
- **Feature Map $F_i$:** Extracted from the FPN of CLMVSNet for each input image $I_i$ [S1].
- **Projection Function $\pi(\cdot)$:** Maps 3D point $\mathbf{p}_{ij}$ to 2D pixel coordinates in image $I_i$ [G].

**Steps:**
1. **Feature Extraction:** For each input image $I_i$, extract the corresponding feature map $F_i$ using the CLMVSNet FPN [S1].
2. **Primitive Initialization (Sampling):** For each Gaussian primitive $m$ associated with a 3D point $\mathbf{p}_{ij}$ (derived from MVS initialization where each 3D point corresponds to an image pixel), sample the RGB color and MVS feature from the respective image and feature map using the projection function $\pi(\cdot)$ [S1]:
   $$ \mathbf{f}_{ij} = F_i(\pi(\mathbf{p}_{ij})), \quad \mathbf{c}_{ij} = I_i(\pi(\mathbf{p}_{ij})) $$
   where $\pi(\cdot)$ projects the 3D point onto the 2D image plane [S1].
3. **Attribute Fixing:** Fix the values of $\mathbf{f}_{ij}$ and $\mathbf{c}_{ij}$ for all primitives [S1]. These attributes are not updated during gradient descent to prevent the network from overfitting appearance and feature values, thereby forcing the optimization to focus on geometry (position, scale, orientation) [S1].
4. **Feature Rendering:** Render the feature map for a target view by alpha-compositing the fixed features of $M$ Gaussian primitives along each ray [S1]:
   $$ \hat{\mathbf{f}} = \sum_{m=1}^{M} \mathbf{f}_m \cdot \alpha_m \prod_{o=1}^{m-1} (1 - \alpha_m) $$
   where $\alpha_m$ is the opacity of the $m$-th Gaussian primitive, and the product term represents the accumulated transmittance prior to primitive $m$ [S1]. This is performed using a tile-based renderer [S1].
5. **Loss Calculation:** Compute the feature loss $\mathcal{L}_{fea}$ using cosine similarity between the ground-truth sampled feature $\mathbf{f}_{ij}$ and the rendered feature $\hat{\mathbf{f}}_{ij}$ [S1]:
   $$ \mathcal{L}_{fea} = 1 - \frac{\mathbf{f}_{ij} \cdot \hat{\mathbf{f}}_{ij}}{\|\mathbf{f}_{ij}\| \|\hat{\mathbf{f}}_{ij}\|} $$
6. **Optimization:** Backpropagate the loss through the differentiable volume rendering process to update the geometric parameters (position, scale, orientation) of the Gaussian primitives [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return dot(a, a) ** 0.5

def project_3d_to_2d(point_3d, camera_pose):
    # Standard perspective projection: returns 2D pixel coordinates
    return camera_pose.project(point_3d)

def intersects_ray(primitive, ray):
    # Standard ray-primitive intersection test
    return ray.intersects(primitive.bounding_volume)

def geometrically_enhanced_supervision(input_images, camera_poses, clmvsnet_fpn, gaussians, target_view_index, image_resolution):
    # Step 1: Extract feature maps for all input images
    feature_maps = []
    for I_i in input_images:
        F_i = clmvsnet_fpn(I_i)
        feature_maps.append(F_i)

    # Step 2 & 3: Sample and fix attributes for each Gaussian primitive
    for gaussian in gaussians:
        # Determine which input image the Gaussian corresponds to based on MVS initialization
        i = gaussian.source_image_index
        pixel_coords = project_3d_to_2d(gaussian.position, camera_poses[i])

        # Sample features and colors from the corresponding image and feature map
        gaussian.feature = feature_maps[i][pixel_coords]
        gaussian.color = input_images[i][pixel_coords]

        # Fix attributes: detach from gradient computation to prevent appearance overfitting
        gaussian.feature.requires_grad = False
        gaussian.color.requires_grad = False

    # Step 4: Render features for the target view
    rendered_features = []
    for ray in generate_rays_for_view(camera_poses[target_view_index], image_resolution):
        # Find primitives intersecting the ray and sort by depth
        primitives_along_ray = [g for g in gaussians if intersects_ray(g, ray)]
        primitives_along_ray.sort(key=lambda g: g.position.distance(ray.origin))

        alpha_accum = 1.0
        feature_dim = len(primitives_along_ray[0].feature) if primitives_along_ray else 0
        rendered_f = [0.0] * feature_dim

        for primitive in primitives_along_ray:
            alpha = primitive.opacity
            f = primitive.feature

            # Alpha compositing: accumulate contribution weighted by transmittance
            contribution = [val * alpha * alpha_accum for val in f]
            rendered_f = [r + c for r, c in zip(rendered_f, contribution)]

            alpha_accum = alpha_accum * (1 - alpha)

        rendered_features.append(rendered_f)

    # Step 5: Compute Loss
    loss = 0.0
    target_feature_map = feature_maps[target_view_index]

    for rendered_f, ray in zip(rendered_features, generate_rays_for_view(camera_poses[target_view_index], image_resolution)):
        pixel_coords = ray.project_pixel()
        gt_f = target_feature_map[pixel_coords]

        # Cosine similarity loss
        cosine_sim = dot(rendered_f, gt_f) / (norm(rendered_f) * norm(gt_f) + 1e-8)
        loss += 1.0 - cosine_sim

    return loss
```

**Parameters:**
- **MVS Network:** CLMVSNet [S1].
- **Loss Weight:** Not specified in the sources.
- **Opacity $\alpha_m$:** Standard Gaussian opacity parameter [S1].

**Edge Cases and Pitfalls:**
- **Geometric Degradation:** Simultaneous learning of appearance (color) and feature with geometry causes geometric degradation under sparse views because color overfits the sparse input views [S1]. This is mitigated by fixing $\mathbf{f}_{ij}$ and $\mathbf{c}_{ij}$ [S1].
- **Textureless Regions:** Challenges in textureless areas are amplified with sparse views; GES addresses this by leveraging expressive MVS features [S1].

## Subtopics

### [Reference View Synthesis Loss](24161-reference-view-synthesis-loss.md)
A differentiable volumetric rendering loss that enforces consistency between rendered reference views and ground-truth observations using a Gaussian-Uniform mixture sampling strategy to learn geometry features close to the object surface, resolving incompleteness caused by occlusions.

## Operating characteristics
- **Time Complexity:** Depends on the number of Gaussian primitives $M$ and the number of rays [G]. Rendering features involves alpha-compositing over $M$ primitives per ray [S1].
- **Memory Complexity:** Requires storing MVS feature maps $\{F_i\}$ and the feature attribute $\mathbf{f}_{ij}$ for each Gaussian primitive [S1].
- **Strengths:** Prevents geometric degradation under sparse views where color alone would overfit [S1]. Enhances geometric expressiveness in challenging areas like textureless regions [S1].
- **Limitations:** Relies on the quality of the off-the-shelf MVS features (CLMVSNet) [S1]. Fixing color and features may limit the ability to refine appearance details [S1].
- **When to use:** Sparse view scenarios where standard photometric loss leads to compromised geometry [S1].

## Background
Geometrically Enhanced Supervision was proposed in "Sparse2DGS: Geometry-Prioritized Gaussian Splatting for Surface Reconstruction from Sparse Views" [S1]. It addresses the limitation of 3D/2D Gaussian Splatting, which couples color and geometry optimization through image-based loss, leading to severe degradation under sparse views [S1]. The method leverages off-the-shelf MVS features from CLMVSNet [S1] to provide dense geometric priors. It differentiates itself from previous feature-based methods by specifically fixing the sampled features and colors to enforce learning for geometry [S1].

## Sources
[S1] Sparse2DGS: Geometry-Prioritized Gaussian Splatting for Surface Reconstruction from Sparse Views, https://doi.org/10.1109/CVPR52734.2025.01056, fetched 2026-10-29
