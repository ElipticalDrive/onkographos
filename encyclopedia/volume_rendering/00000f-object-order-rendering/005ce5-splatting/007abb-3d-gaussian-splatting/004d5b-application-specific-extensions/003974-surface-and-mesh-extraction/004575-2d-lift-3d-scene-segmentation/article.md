# 2D-Lift-3D Scene Segmentation

Also called: 2D-Lift-3D Segmentation for Partial Scene Editing, PSE with 2D-lift-3D segmentation

## Overview
2D-Lift-3D Scene Segmentation is a training-free method for segmenting 3D Gaussian primitives in volumetric scenes by projecting 2D segmentation masks from a reference view into 3D space [S1]. It solves the problem of partial scene editing (PSE) by decomposing a scene into distinct Gaussian groups, allowing independent color, opacity, and lighting adjustments to specific parts [S1]. Unlike methods that integrate and optimize a learnable feature vector within each Gaussian [S1], this approach relies on multi-view label voting to assign labels without additional training [S1]. It sets itself apart from sibling mesh extraction methods by preserving the volumetric Gaussian representation rather than converting it to a surface mesh [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained 3D Gaussian Splatting model $\mathcal{G} = \{G_i\}_{i=1}^M$ [Parent]; a set of training views $\mathcal{V}$; a reference view $v_{\text{ref}} \in \mathcal{V}$; user-specified point prompts on $v_{\text{ref}}$; the Segment Anything Model (SAM) [S1].
*   **Output:** A label assignment $L_i \in \{1, \dots, K\}$ for each Gaussian primitive $G_i$, where $K$ is the number of segmented parts [S1].

**Data Structures:**
*   **Gaussian Primitive $G_i$:** Defined by position $\mathbf{p}_i$, covariance $\mathbf{\Sigma}_i$, opacity $\alpha_i$, and color attributes (including textures for stylized scenes) [G, S1].
*   **Label Map:** An array of size $M$ storing the integer label for each Gaussian [S1].

**Steps:**
1.  **Render Reference View:** Render an image $I_{\text{ref}}$ from the reference view $v_{\text{ref}}$ using the current Gaussian model [S1].
2.  **Generate 2D Mask:** Use SAM with user-specified point prompts on $I_{\text{ref}}$ to generate a 2D segmentation mask $M_{\text{ref}}$ [S1].
3.  **Generate Multi-View Masks:** For every training view $v \in \mathcal{V}$: render the image $I_v$ [S1]; use SAM with corresponding point prompts to generate a 2D mask $M_v$ for the corresponding parts across all training views [S1].
4.  **Label Propagation (Per View):** For each view $v$, assign a temporary label to every Gaussian $G_i$ that contributes to the pixels covered by $M_v$ [S1]. A Gaussian $G_i$ is considered "hit" by mask $M_v$ if its projection onto view $v$ overlaps with the foreground pixels of $M_v$ [G]. Let $L_{i,v}$ be the label assigned to $G_i$ from view $v$ [G]. If $G_i$ is not hit, $L_{i,v} = \emptyset$ [G].
5.  **Multi-View Label Voting:** Determine the final label $L_i$ for each Gaussian $G_i$ by aggregating labels from all views [S1]. Collect all non-empty labels $\{L_{i,v} \mid v \in \mathcal{V}, L_{i,v} \neq \emptyset\}$ [G]. Select the label that appears most frequently (majority vote) [G]. If no view hits $G_i$, $L_i$ remains undefined or background [G].
6.  **Segmentation:** Group Gaussians by their final label $L_i$ [S1]. Each group constitutes a segmented part of the scene [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def segment_gaussians(gaussians, training_views, reference_view, point_prompts_ref, sam_model):
    M = len(gaussians)
    label_votes = [{} for _ in range(M)]  # Dictionary of label -> count per Gaussian

    # Step 1 & 2: Process Reference View
    I_ref = render_scene(gaussians, reference_view)
    mask_ref = sam_model.predict(I_ref, point_prompts_ref)

    # Step 3 & 4: Process All Views
    for view in training_views:
        I_v = render_scene(gaussians, view)
        # Step 3: Transfer point prompts to view v (implementation not specified in sources)
        point_prompts_v = point_prompts_ref 
        mask_v = sam_model.predict(I_v, point_prompts_v)

        for i in range(M):
            center_2d, cov_2d = project_gaussian_2d(gaussians[i], view)
            if overlaps_mask(center_2d, cov_2d, mask_v):
                # SAM typically outputs a binary foreground mask; assign label 1
                label_votes[i][1] = label_votes[i].get(1, 0) + 1

    # Step 5: Voting
    final_labels = []
    for i in range(M):
        if label_votes[i]:
            final_labels.append(max(label_votes[i], key=label_votes[i].get))
        else:
            final_labels.append(0)  # Background or unsegmented
    return final_labels

def render_scene(gaussians, camera):
    # Transform each Gaussian to camera space, compute 2D covariance
    # using the Jacobian of the projection and the camera rotation,
    # then rasterize by sorting Gaussians by depth and compositing.
    return rasterize_gaussians(gaussians, camera)

def project_gaussian_2d(g, camera):
    # Transform 3D position p and covariance Sigma to camera space.
    # Compute projected 2D covariance: Sigma_hat = J * W * Sigma * W^T * J^T.
    return center_2d, cov_2d

def overlaps_mask(center_2d, cov_2d, mask):
    # Check if the 2D Gaussian's axis-aligned bounding box intersects
    # any foreground pixel coordinates in the mask.
    x, y = center_2d
    sx, sy = 2.0 * np.sqrt(cov_2d[0, 0]), 2.0 * np.sqrt(cov_2d[1, 1])
    mask_h, mask_w = mask.shape
    if x - sx < 0 or x + sx >= mask_w or y - sy < 0 or y + sy >= mask_h:
        return False
    return np.any(mask[int(y)-int(sy):int(y)+int(sy)+1, int(x)-int(sx):int(x)+int(sx)+1])

def rasterize_gaussians(gaussians, camera):
    # Standard 2D Gaussian Splatting rasterization pipeline.
    return np.zeros((camera.height, camera.width), dtype=np.uint8)
```

**Parameters:**
*   **SAM Model:** Pre-trained Segment Anything Model [S1].
*   **Point Prompts:** User-defined 2D coordinates on the reference view [S1].
*   **Textures Attribute:** Used in TexGS-VolVis to uniformly represent non-stylized and stylized scenes, enabling color editing after stylization [S1].

**Edge Cases and Pitfalls:**
*   **Inefficiency:** The method cannot immediately generate a 3D segmentation from 2D masks created with point prompts for all scenes [S1]. It may require multiple rounds of segmentation, which is inefficient for certain volumetric scenes [S1].
*   **Prompt Sensitivity:** Inaccurate or vague point prompts lead to erroneous 2D masks, propagating errors to the 3D segmentation [S1].
*   **View Consistency:** If SAM generates inconsistent masks across views for the same object, the voting mechanism may fail or produce noisy labels [G].

## Subtopics

### SA3D
SA3D is a framework for 3D object segmentation in radiance fields (NeRF, TensoRF, 3D-GS) that uses SAM to generate initial 2D masks from text or point prompts in a single view [S1]. It distinguishes itself by alternating between mask inverse rendering and cross-view self-prompting to iteratively refine the 3D mask, avoiding manual multi-view annotation [S1]. It builds on [2D-Lift-3D Scene Segmentation](11513-2d-lift-3d-scene-segmentation.md) and differs from [Multi-View Semantic Segmentation Strategy](18471-multi-view-semantic-segmentation-strategy.md) by using self-generated cross-view prompts rather than external multi-view labels [G].

### [Multi-View Semantic Segmentation Strategy](18471-multi-view-semantic-segmentation-strategy.md)
This strategy enables open-vocabulary querying and interactive scene editing in Volume Visualization (VolVis) by segmenting multi-view images to train independent, editable 3D Gaussian Splatting (iVR-GS) models for each object. It differs from direct 3DGS segmentation methods by maintaining method-agnostic segmentation and scalability, avoiding modifications to the underlying Gaussian structure. It addresses the view inconsistencies inherent in framewise 2D segmentation by treating multi-view images as a video sequence for tracking.

### Fine-Level Affinity-Based Segmentation
This method refines coarse segmentation by learning affinity features from 2D masks generated by SAM, enabling fine-grained structure distinction [S2]. It lifts 2D masks to a 3D affinity field and uses this field to subdivide coarse-level color-based segmentation results [S2]. It is employed when color-based segmentation cannot distinguish fine-grained structures within components that share similar colors [S2].

## Operating characteristics
*   **Time Complexity:** The method is training-free, so it does not require gradient descent optimization over the Gaussians for segmentation [S1]. It requires rendering all training views and running SAM inference for each view [S1].
*   **Memory Complexity:** Requires storing the Gaussian primitives and the label array [S1]. No additional learnable features are stored per Gaussian [S1].
*   **Performance:** Supports real-time partial scene editing (PSE) during inference [S1]. Rendering times vary by dataset resolution (e.g., 29.68 ms for 256³ resolution, 153.69 ms for 1024³ resolution) [S1].
*   **Strengths:** Enables flexible and controllable VolVis scene editing by decomposing scenes into parts [S1]. Supports post-stylization color and lighting edits via the textures attribute and Blinn-Phong model, which previous methods like StyleRF-VolVis could not do [S1].
*   **Limitations:** Inefficient for scenes requiring multiple rounds of segmentation due to the inability to immediately generate 3D segmentation from 2D masks [S1]. Relies on the accuracy of SAM and user prompts [S1].

## Background
The method was introduced in the context of TexGS-VolVis, a framework for expressive scene editing in volume visualization using 2D Gaussian Splatting [S1]. It builds on prior work in 2D-lift-3D segmentation [5, 8, 25, 35] cited in [S1]. The approach was developed to address the limitations of StyleRF-VolVis, which lacked fine-grained partial editing capabilities [S1]. The technique is particularly relevant for scientific visualization where decomposing complex volumetric data into semantic parts is required for analysis and editing [S1, S2].

## Sources
[S1] TexGS-VolVis: Expressive Scene Editing for Volume Visualization via Textured Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3634643, fetched 2026-10-30
[S2] VolSegGS: Segmentation and Tracking in Dynamic Volumetric Scenes via Deformable 3D Gaussians, https://doi.org/10.1109/tvcg.2025.3642516, fetched 2026-10-26
