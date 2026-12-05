# NeRF-RPN

Also called: NeRF Region Proposal Network

## Overview
NeRF-RPN is a region proposal network designed for 3D object detection directly within Neural Radiance Fields (NeRFs) without requiring rendered images or explicit mesh extraction [S1]. It solves the problem of identifying and localizing objects in a continuous volumetric representation by predicting 3D bounding boxes and objectness scores from the NeRF's internal feature volumes [S1]. Unlike methods that rely on rendering 2D views for detection, NeRF-RPN operates natively in 3D space, enabling the detection of objects without class labels and serving as a general framework for downstream 3D instance segmentation tasks like NeRF-RCNN [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model representing the scene, which encodes geometry and appearance into a voxel representation of 3D neural volume features [S1].
*   **Output:** A set of 3D bounding boxes (oriented, as rotated-IoU is used for filtering) and associated objectness scores [S1, S2].

**Data Structures:**
The method utilizes a multi-scale Object-NeRF architecture [S1]:
1.  **Scene Branch:** Encodes the global geometry and appearance of the scene using a voxel grid of 3D neural volume features [S1].
2.  **Object Branch:** Encodes features for each independent object candidate [S1].
3.  **Feature Volumes:** Multi-scale feature maps derived from the scene branch, used for proposal generation at different resolutions [S2].

**Algorithm Steps:**
The training and inference process involves the following steps:

1.  **Feature Extraction:** The pre-trained NeRF is processed to extract multi-scale feature volumes from its voxel representation [S1]. These volumes capture the spatial structure necessary for detection.
2.  **Proposal Generation (RPN):** A Region Proposal Network head processes the feature volumes to predict bounding box offsets and objectness scores [S2].
    *   The RPN can be implemented as either **Anchor-based** or **Anchor-free** [S2].
    *   *Anchor-free variant:* Predicts centerness to suppress off-center proposals, which is beneficial when the bounding box center is misaligned with the mass center or the NeRF input is noisy [S2].
    *   *Loss Computation:* For anchor-based models, a ratio of positive to negative anchors of 1:1 is used during training [S2]. For anchor-free models, all output proposals are used to compute the loss [S2].
3.  **Proposal Filtering (Inference):**
    *   **Boundary Check:** Discard any Region of Interest (ROI) whose geometry center lies beyond the defined scene boundary [S2].
    *   **Top-K Selection:** Select the top 2,500 proposals on each level of the feature volumes independently [S2].
    *   **Non-Maximum Suppression (NMS):** Apply NMS to the aggregated boxes using rotated-IoU with a threshold of 0.1 to remove redundant proposals [S2].
    *   **Final Selection:** Select the 2,500 boxes with the highest objectness scores after NMS [S2].

**Parameters:**
*   **NMS Threshold:** 0.1 (based on rotated-IoU) [S2].
*   **Top-K Proposals:** 2,500 per feature level and 2,500 final proposals [S2].
*   **Positive/Negative Anchor Ratio:** 1:1 (for anchor-based training) [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nerf_rpn_inference(nerf_scene_branch, scene_boundary):
    # Step 1: Extract multi-scale feature volumes from the scene branch [S1]
    feature_volumes = extract_feature_volumes(nerf_scene_branch)
    
    # Step 2: Generate proposals using the RPN head [S2]
    raw_proposals = []
    for level_idx, features in enumerate(feature_volumes):
        level_proposals = rpn_head_forward(features)
        for prop in level_proposals:
            prop.level = level_idx
        raw_proposals.extend(level_proposals)
        
    # Step 3: Filter proposals
    valid_proposals = []
    for prop in raw_proposals:
        # Discard ROIs whose geometry centers are beyond the scene boundary [S2]
        if is_inside_boundary(prop.center, scene_boundary):
            valid_proposals.append(prop)
            
    # Step 4: Select top proposals per level independently [S2]
    level_proposals_dict = {}
    for prop in valid_proposals:
        level_id = prop.level
        if level_id not in level_proposals_dict:
            level_proposals_dict[level_id] = []
        level_proposals_dict[level_id].append(prop)
        
    selected_proposals = []
    for level_id, props in level_proposals_dict.items():
        props.sort(key=lambda x: x.objectness_score, reverse=True)
        selected_proposals.extend(props[:2500])
        
    # Step 5: Non-Maximum Suppression on aggregated boxes [S2]
    nms_threshold = 0.1
    final_proposals = non_maximum_suppression(selected_proposals, iou_metric='rotated_iou', threshold=nms_threshold)
    
    # Step 6: Final selection of top 2,500 boxes by objectness score [S2]
    final_proposals.sort(key=lambda x: x.objectness_score, reverse=True)
    return final_proposals[:2500]

def extract_feature_volumes(scene_branch):
    # Standard multi-scale 3D feature extraction from voxel grid [G]
    volumes = []
    current = scene_branch.voxel_features
    for _ in range(3):
        volumes.append(current)
        current = conv3d(current, kernel_size=2, stride=2)
    return volumes

def rpn_head_forward(features):
    # Standard RPN head predicting offsets, objectness, and centerness [G]
    offsets = conv3d(features, channels=12)
    objectness = conv3d(features, channels=1)
    centerness = conv3d(features, channels=1)
    proposals = []
    for pos in grid_positions(features.shape):
        prop = Proposal(center=pos, offsets=offsets[pos], objectness=objectness[pos], centerness=centerness[pos])
        proposals.append(prop)
    return proposals

def is_inside_boundary(center, boundary):
    return boundary.min_x <= center.x <= boundary.max_x and \
           boundary.min_y <= center.y <= boundary.max_y and \
           boundary.min_z <= center.z <= boundary.max_z

def non_maximum_suppression(proposals, iou_metric, threshold):
    if not proposals: return []
    proposals.sort(key=lambda x: x.objectness_score, reverse=True)
    keep = []
    while proposals:
        current = proposals.pop(0)
        keep.append(current)
        remaining = []
        for p in proposals:
            if calculate_iou(current, p, metric=iou_metric) < threshold:
                remaining.append(p)
        proposals = remaining
    return keep

def calculate_iou(box1, box2, metric):
    # Standard 3D rotated IoU calculation [G]
    intersection = compute_intersection_volume(box1, box2)
    union = compute_union_volume(box1, box2)
    return intersection / union if union > 0 else 0.0

def conv3d(tensor, kernel_size, stride, channels=None):
    # Standard 3D convolution operation [G]
    pass

def grid_positions(shape):
    # Returns all integer grid coordinates for a 3D tensor [G]
    pass

def compute_intersection_volume(box1, box2):
    # Computes intersection volume of two oriented 3D boxes [G]
    pass

def compute_union_volume(box1, box2):
    # Computes union volume of two oriented 3D boxes [G]
    pass
```

## Subtopics

### [NeRF-RCNN](10610-nerf-rcnn.md)
NeRF-RCNN is a proposal-based 3D instance segmentation model that takes a pre-trained NeRF as input and outputs 3D Axis-Aligned Bounding Boxes (AABB), class labels, and discrete 3D masks of detected objects. It extends NeRF-RPN by appending a box prediction head (MLP) and a mask prediction head (3D CNN) to refine coarse proposals into precise instance-level geometry. Unlike Semantic-NeRF, which produces only semantic labels, NeRF-RCNN generates discrete instance masks and bounding boxes.

### [NeRF-MAE Pretraining Architecture](11771-nerf-mae-pretraining-architecture.md)
NeRF-MAE is a self-supervised pretraining method for Neural Radiance Fields that applies Masked Autoencoder principles to 3D radiance and density grids. It differs from supervised baselines like NeRF-RPN by training an encoder-decoder architecture on randomly masked input volumes, which forces the model to learn general-purpose scene understanding rather than task-specific features.

## Operating characteristics
*   **Performance:** Anchor-free models generally achieve higher Average Precision (AP) than anchor-based models across datasets (Hypersim, 3D-FRONT, ScanNet) when backbones are fixed [S2]. On Hypersim, anchor-free models also show higher recall [S2].
*   **Backbone Impact:** VGG19 generally achieves better recall and AP compared to ResNet-50 and Swin-S [S2]. However, on Hypersim, Swin-S demonstrates superior recall and AP for anchor-based models due to larger receptive fields and attention mechanisms handling noisier NeRF results [S2].
*   **Limitations:** Anchor-based models are limited by the fixed number of aspect ratios and scales, which struggles with the wide variation in 3D object sizes [S2]. Failure cases include missing proposals, merging of nearby objects, wrong rotation, and failure to detect tiny or second-level objects [S2].
*   **Complexity:** The method operates directly on the NeRF's voxel features, avoiding the computational cost of rendering multiple views for detection [S1].

## Background
NeRF-RPN was proposed by Hu et al. in 2023 [S1]. It addresses the need for 3D object detection in NeRFs without requiring explicit rendering or mesh extraction, leveraging the implicit 3D structure of the NeRF [S1]. The framework is designed to be general, capable of detecting objects without class labels, and serves as a foundation for more complex tasks like instance segmentation [S1].

## Sources
[S1] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
[S2] NeRF-RPN: A general framework for object detection in NeRFs, https://doi.org/10.1109/cvpr52729.2023.02253, fetched 2026-10-26
