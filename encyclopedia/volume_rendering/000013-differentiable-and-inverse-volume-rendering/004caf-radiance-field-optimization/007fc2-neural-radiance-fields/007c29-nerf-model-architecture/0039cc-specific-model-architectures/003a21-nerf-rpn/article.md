# NeRF-RPN
## Overview
NeRF-RPN is a general framework for 3D object detection within Neural Radiance Fields that regresses bounding boxes directly from the learned volume representation without requiring explicit mesh extraction or multi-view rendering [S1]. It uses a multi-scale Object-NeRF architecture where the scene branch encodes geometry and appearance via a voxel representation of 3D neural volume features, and the object branch encodes each independent object [S1]. The framework supports the detection of unlabeled objects [S1].

## How it works
**Inputs and Outputs:**
The method takes a pre-trained NeRF model as input, which encodes the scene's geometry and appearance [S1]. The output consists of 3D bounding boxes and class labels (or unlabeled detections) for detected objects [S1].

**Data Structures:**
The core architecture is a multi-scale Object-NeRF structure [S1].
1.  **Scene Branch:** Encodes global geometry and appearance using a voxel representation of 3D neural volume features [S1]. This branch serves as the backbone for feature extraction.
2.  **Object Branch:** Encodes independent objects within the scene [S1]. This branch is conditioned on learnable object activation codes, allowing for the classification and localization of specific entities [S1].

**Algorithm Steps:**
The detection process involves proposal generation and filtering proposals during inference [S2].

1.  **Feature Extraction:** The scene branch processes the 3D volume to generate multi-scale feature maps [S1].
2.  **Proposal Generation:** The network predicts bounding box proposals [S2]. Two head types are supported:
    *   **Anchor-based:** Predicts offsets relative to predefined anchors [S2].
    *   **Anchor-free:** Predicts box centers and dimensions directly, using a centerness score to suppress off-center proposals [S2].
3.  **Loss Computation:** During training, losses are computed for the predicted boxes [S2]. For anchor-based models, a positive-to-negative anchor ratio of 1:1 is used [S2]. For anchor-free models, all output proposals are used to compute the loss [S2].
4.  **Inference Filtering:**
    *   Discard Region of Interest (ROI) boxes whose geometry centers lie outside the defined scene boundary [S2].
    *   Select the top 2,500 proposals from each level of the feature volumes independently [S2].
    *   Apply Non-Maximum Suppression (NMS) to the aggregated boxes using rotated-IoU with a threshold of 0.1 [S2].
    *   Select the final 2,500 boxes with the highest objectness scores [S2].

**Formulas and Parameters:**
*   **Centerness:** Used in anchor-free models to weigh the quality of the proposal based on how centered the box is relative to the ground truth [S2].
*   **Rotated-IoU:** The intersection-over-union metric used for NMS, accounting for the orientation of 3D boxes [S2].
*   **Hyperparameters:**
    *   Top-K proposals per level: 2,500 [S2].
    *   NMS Threshold (rotated-IoU): 0.1 [S2].
    *   Final proposal count: 2,500 [S2].

**Edge Cases and Pitfalls:**
*   Failure cases include missing proposals, merging of nearby objects, wrong rotation, and failure to detect tiny or second-level objects [S2].
*   Anchor-based models are limited by the fixed number of aspect ratios and scales, which restricts performance when 3D objects vary greatly in size [S2].
*   Noisy NeRF inputs can misalign bounding box centers with mass centers, making centerness prediction critical for anchor-free variants [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nerf_rpn_inference(nerf_model, scene_boundary):
    """
    Performs object detection on a NeRF volume.
    :param nerf_model: Pre-trained NeRF with scene and object branches.
    :param scene_boundary: 3D bounding box defining the valid scene volume.
    :return: List of detected objects with boxes and scores.
    """
    # 1. Extract multi-scale features from the scene branch
    feature_volumes = nerf_model.scene_branch.extract_features()
    
    # 2. Generate proposals from each scale
    raw_proposals = []
    for level_features in feature_volumes:
        boxes, scores = nerf_model.rpn_head.predict(level_features)
        raw_proposals.append((boxes, scores))
    
    # 3. Filter proposals per level
    filtered_proposals = []
    for boxes, scores in raw_proposals:
        # Discard boxes with centers outside the scene boundary
        centers = get_box_centers(boxes)
        valid_mask = is_inside_boundary(centers, scene_boundary)
        valid_boxes = []
        valid_scores = []
        for b, s, v in zip(boxes, scores, valid_mask):
            if v:
                valid_boxes.append(b)
                valid_scores.append(s)
        
        # Select top 2,500 proposals per level
        top_k_indices = get_top_k_indices(valid_scores, k=2500)
        filtered_boxes = [valid_boxes[i] for i in top_k_indices]
        filtered_scores = [valid_scores[i] for i in top_k_indices]
        filtered_proposals.append((filtered_boxes, filtered_scores))
    
    # 4. Aggregate and apply NMS
    all_boxes = []
    all_scores = []
    for b_list, s_list in filtered_proposals:
        all_boxes.extend(b_list)
        all_scores.extend(s_list)
    
    # Apply NMS with rotated-IoU threshold 0.1
    nms_indices = non_maximum_suppression(all_boxes, all_scores, iou_threshold=0.1)
    
    # Select top 2,500 after NMS
    nms_scores = [all_scores[i] for i in nms_indices]
    final_indices = get_top_k_indices(nms_scores, k=2500)
    selected_indices = [nms_indices[i] for i in final_indices]
    
    # 5. Refine and output
    detected_objects = []
    for idx in selected_indices:
        obj = nerf_model.object_branch.refine(all_boxes[idx])
        detected_objects.append(obj)
    return detected_objects

def get_box_centers(boxes):
    """Extract center coordinates from box definitions [x_min, y_min, z_min, x_max, y_max, z_max]."""
    return [(b[0] + b[3]) / 2.0, (b[1] + b[4]) / 2.0, (b[2] + b[5]) / 2.0 for b in boxes]

def is_inside_boundary(centers, boundary):
    """Check if centers lie within the scene boundary min/max coordinates."""
    return [boundary.min_x <= c[0] <= boundary.max_x and
            boundary.min_y <= c[1] <= boundary.max_y and
            boundary.min_z <= c[2] <= boundary.max_z for c in centers]

def get_top_k_indices(scores, k):
    """Return indices of the top k scores in descending order."""
    indexed_scores = [(s, i) for i, s in enumerate(scores)]
    indexed_scores.sort(key=lambda x: x[0], reverse=True)
    return [idx for _, idx in indexed_scores[:k]]

def non_maximum_suppression(boxes, scores, iou_threshold):
    """
    Standard greedy NMS loop for 3D boxes using rotated-IoU.
    Returns indices of boxes to keep.
    """
    keep = []
    while boxes:
        best_idx = 0
        for i in range(1, len(boxes)):
            if scores[i] > scores[best_idx]:
                best_idx = i
        keep.append(best_idx)
        best_box = boxes.pop(best_idx)
        best_score = scores.pop(best_idx)
        remaining_boxes = []
        remaining_scores = []
        for i in range(len(boxes)):
            if rotated_iou(best_box, boxes[i]) < iou_threshold:
                remaining_boxes.append(boxes[i])
                remaining_scores.append(scores[i])
        boxes = remaining_boxes
        scores = remaining_scores
    return keep

def rotated_iou(box1, box2):
    """
    Computes intersection-over-union for two 3D boxes.
    [G] Standard geometric intersection/union calculation for oriented 3D volumes.
    """
    # Implementation depends on specific 3D box representation; 
    # returns intersection volume / union volume.
    return 0.0
```

## Subtopics

### [NeRF-RCNN](10610-nerf-rcnn.md)
NeRF-RCNN is a proposal-based 3D instance segmentation model that extends NeRF-RPN. It takes a pre-trained NeRF as input and appends a box prediction head (MLP) and a mask prediction head (3D CNN) to refine coarse proposals into precise instance-level geometry. Unlike Semantic-NeRF, which produces only semantic labels, NeRF-RCNN generates discrete instance masks and bounding boxes.

### [NeRF-MAE Pretraining Architecture](11771-nerf-mae-pretraining-architecture.md)
NeRF-MAE is a self-supervised pretraining method for Neural Radiance Fields that applies Masked Autoencoder principles to 3D radiance and density grids. It differs from supervised baselines like NeRF-RPN by training an encoder-decoder architecture on randomly masked input volumes, which forces the model to learn general-purpose scene understanding rather than task-specific features.

### NeRF-RPN Backbone and Head Selection
The performance of NeRF-RPN depends heavily on the choice of backbone and RPN head [S2].
*   **Head Selection:** Anchor-free models generally achieve higher Average Precision (AP) than anchor-based models across datasets (Hypersim, 3D-FRONT, ScanNet) when backbones are fixed [S2]. This is attributed to centerness prediction suppressing off-center proposals and the flexibility of not being limited by predefined anchor aspect ratios, which is crucial as 3D objects vary greatly in size [S2].
*   **Backbone Selection:** VGG19 generally achieves better recall and AP compared to ResNet-50 and Swin-S [S2]. However, on the Hypersim dataset, Swin-S demonstrates superior recall and AP for anchor-based models [S2]. This is because Hypersim scenes are noisier and more complex; Swin-S benefits from larger receptive fields, richer semantics from shifted windows, and attention mechanisms, which help handle noisy NeRF inputs [S2].

### NeRF-RPN Testing and Proposal Filtering
The inference pipeline includes specific filtering steps to ensure valid proposals [S2].
1.  **Boundary Check:** ROIs with geometry centers beyond the scene boundary are discarded [S2].
2.  **Top-K Selection:** The top 2,500 proposals are selected on each level of the feature volumes independently [S2].
3.  **NMS:** Non-Maximum Suppression is applied to aggregated boxes based on rotated-IoU with a threshold of 0.1 [S2].
4.  **Final Selection:** The 2,500 boxes with the highest objectness scores after NMS are selected [S2].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Performance varies by dataset and configuration [S2]:
*   **Hypersim:** Anchor-free models with Swin-S achieved Recall@25 of 70.8 and AP@25 of 27.7 [S2]. Anchor-based models with VGG19 achieved Recall@25 of 57.1 and AP@25 of 14.9 [S2].
*   **3D-FRONT:** Anchor-free models with VGG19 achieved Recall@25 of 96.3 and AP@25 of 65.7 [S2]. Anchor-based models with VGG19 achieved Recall@25 of 97.8 and AP@25 of 65.9 [S2].
*   **ScanNet:** Anchor-free models with VGG19 achieved Recall@25 of 89.2 and AP@25 of 34.4 [S2]. Anchor-based models with VGG19 achieved Recall@25 of 88.7 and AP@25 of 42.4 [S2].

**Strengths and Limitations:**
*   **Strengths:** It is a general framework that can detect unlabeled objects without rendering from any viewpoint [S1]. Anchor-free variants handle size variation and noisy inputs better [S2].
*   **Limitations:** Failure cases include missing proposals, merging of nearby objects, wrong rotation, and failure to detect tiny or second-level objects [S2]. Anchor-based models are limited by the fixed number of aspect ratios and scales [S2].

**When to use:**
Use when 3D object detection is required directly from a NeRF representation without explicit mesh extraction [S1]. Use anchor-free heads for scenes with high size variance or noisy NeRF inputs [S2]. Use Swin-S backbones for complex, noisy scenes like Hypersim [S2].

## Background
NeRF-RPN was proposed by Hu et al. in 2023 [S1]. It was introduced to enable the detection of all object bounding boxes in a scene using a multi-scale Object-NeRF architecture [S1]. The model allows for the regression of 3D bounding boxes directly from the NeRF, supporting both labeled and unlabeled object detection [S1].

## Sources
[S1] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
[S2] NeRF-RPN: A general framework for object detection in NeRFs, https://doi.org/10.1109/cvpr52729.2023.02253, fetched 2026-10-26
