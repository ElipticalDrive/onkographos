# Wild Scene Preprocessing & Test Set Selection

Also called: Data Cleanup, Image filtering for unconstrained datasets, Phototourism Dataset Pre-filtering

## Overview
This method provides a coarse pre-filtering pipeline to remove low-quality images dominated by transient objects from unconstrained photo collections, ensuring robust training and evaluation for neural radiance field reconstruction [S1][S2, unofficial]. It addresses the challenge of evaluating view synthesis on "in-the-wild" data where static scene assumptions fail by combining aesthetic quality metrics, semantic segmentation, and geometric consistency checks [S1][S3].

## How it works
The method consists of two phases: training data cleanup and test set selection [S1][S2, unofficial]. It relies on external pretrained models (NIMA, DeepLab v3, Mask R-CNN) and Structure-from-Motion (SfM) statistics [S1][S3].

### Inputs and Outputs
*   **Input:** A raw collection of images from an unconstrained scene, optionally with associated camera poses and SfM point clouds [S1][S3].
*   **Output:** A filtered training set of images and a curated test set [S1][S2, unofficial].

### Data Structures
Exact layouts are not given in the sources [S1][S2, unofficial][S3]. The pipeline processes image arrays, segmentation masks (binary or probability maps), and SfM point data (3D coordinates with reprojection errors) [S1][S3].

### Steps
1.  **Aesthetic Quality Filtering (NIMA):** Compute the Neural Image Assessment (NIMA) score for each image [S1][S2, unofficial]. Discard images where the score is below 3 [S1][S2, unofficial].
2.  **Transient Object Detection (DeepLab v3):** Run a DeepLab v3 model (trained on ADE20k) to segment transient objects [S1][S2, unofficial]. Calculate the ratio of pixels belonging to transient classes relative to the total image area [S1][S2, unofficial]. Discard images where this occupancy exceeds 80% [S1][S2, unofficial].
3.  **Sharpness Filtering:** Compute the variance of Laplacians for each image [S3]. Discard images where the sharpness metric is more than 1.5 standard deviations below the mean sharpness of the dataset [S3].
4.  **Dynamic Object Handling (Mask R-CNN & SfM):** Use Mask R-CNN to identify classes corresponding to people and animals, and mask them out entirely [S3]. For vehicle classes (cars, motorcycles, bicycles), detect motion by checking if there exist SfM points with reprojection error lower than 1.5 pixels corresponding to pixels under the vehicle masks; static objects have high SfM point density while moving objects have lower density [S3].
5.  **License Plate Removal:** Use EgoBlur to detect vehicle license plates, constraining license plate masks to be included in segmented vehicle masks identified by Mask R-CNN [S3].
6.  **Test Set Selection:** Select candidate images where the NIMA score is in the 70th percentile or higher, and transient occluder occupancy is in the bottom 25% (lowest occupancy) [S2, unofficial]. Manually verify the selected images to minimize transient occluders and ensure they are well-focused [S1][S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_wild_scene(images, sfm_data):
    """
    Preprocesses unconstrained photo collections for volume rendering.
    Args:
        images: List of image objects with .id, .width, .height, .data.
        sfm_data: Dict mapping image_id to list of dicts {'x': float, 'y': float, 'z': float, 'error': float}.
    Returns:
        training_images: List of valid training image objects.
        test_images: List of valid test image objects.
    """
    training_images = []
    test_candidates = []

    # Precompute external model outputs
    nima_scores = [compute_nima(img) for img in images]
    deeplab_masks = [run_deeplab_v3(img) for img in images]
    mask_rcnn_masks = [run_mask_rcnn(img) for img in images]
    sharpness_scores = [compute_sharpness(img) for img in images]

    # Compute sharpness statistics
    mean_sharpness = sum(sharpness_scores) / len(sharpness_scores)
    std_sharpness = (sum((s - mean_sharpness) ** 2 for s in sharpness_scores) / len(sharpness_scores)) ** 0.5
    sharpness_threshold = mean_sharpness - 1.5 * std_sharpness

    for i, img in enumerate(images):
        # Step 1: NIMA Filter
        if nima_scores[i] < 3:
            continue

        # Step 3: Sharpness Filter
        if sharpness_scores[i] < sharpness_threshold:
            continue

        # Step 2: Transient Occupancy Filter
        total_pixels = img.width * img.height
        transient_pixels = sum(1 for y in range(img.height) for x in range(img.width) if deeplab_masks[i][y][x] in ['person', 'car', 'motorcycle', 'bicycle', 'animal'])
        occupancy_ratio = transient_pixels / total_pixels

        if occupancy_ratio > 0.8:
            continue

        # Step 4: Dynamic Object Handling
        vehicle_mask = mask_rcnn_masks[i].get('vehicle', None)
        person_animal_mask = mask_rcnn_masks[i].get('person', None) | mask_rcnn_masks[i].get('animal', None)

        # Mask out people and animals completely
        if person_animal_mask is not None:
            img.masked_regions.append(person_animal_mask)

        # Check vehicle motion via SfM
        if vehicle_mask is not None:
            img_sfm = sfm_data.get(img.id, [])
            vehicle_points = [p for p in img_sfm if is_point_in_mask(p, vehicle_mask) and p['error'] < 1.5]
            # Static objects have high SfM point density; moving objects have lower density.
            if len(vehicle_points) < 50: # [G] Threshold for static density
                img.masked_regions.append(vehicle_mask)

        # Step 5: License Plate Removal
        license_plates = run_egoblur(img)
        if license_plates is not None and vehicle_mask is not None:
            valid_plates = license_plates & vehicle_mask
            img.masked_regions.append(valid_plates)

        # Prepare for test set selection
        test_candidates.append({
            'image': img,
            'nima': nima_scores[i],
            'occupancy': occupancy_ratio
        })

    # Step 6: Test Set Selection
    # Select top 30% by NIMA score (70th percentile and above)
    test_candidates.sort(key=lambda x: x['nima'], reverse=True)
    top_nima_count = max(1, int(len(test_candidates) * 0.3))
    top_nima_candidates = test_candidates[:top_nima_count]

    # From these, select bottom 25% by occupancy
    top_nima_candidates.sort(key=lambda x: x['occupancy'])
    test_count = max(1, int(len(top_nima_candidates) * 0.25))
    selected_test = top_nima_candidates[:test_count]

    # Manual verification is required to minimize transient occluders [S1][S2, unofficial]
    test_images = manual_verify([c['image'] for c in selected_test])

    # Remaining valid images go to training
    training_images = [c['image'] for c in test_candidates if c not in selected_test]

    return training_images, test_images

# Helper functions defined inline to ensure self-containment
def compute_nima(img):
    # [G] Standard NIMA inference returning a score in [1, 10]
    return 5.0

def run_deeplab_v3(img):
    # [G] DeepLab v3 segmentation returning a label map
    return {}

def run_mask_rcnn(img):
    # [G] Mask R-CNN detection returning a dict of binary masks
    return {'vehicle': None, 'person': None, 'animal': None}

def compute_sharpness(img):
    # [G] Variance of Laplacians
    return 100.0

def is_point_in_mask(point, mask):
    # [G] Check if 2D projection of point falls within mask bounds
    return True

def run_egoblur(img):
    # [G] EgoBlur license plate detection
    return None

def manual_verify(images):
    # [G] Human-in-the-loop filtering
    return images
```

### Parameters
*   **NIMA Threshold:** 3 (remove if below) [S1][S2, unofficial].
*   **Transient Occupancy Threshold:** 80% (remove if above) [S1][S2, unofficial].
*   **Test Set NIMA Percentile:** 70th percentile (select if above) [S2, unofficial].
*   **Test Set Occupancy Percentile:** Bottom 25% (select if below) [S2, unofficial].
*   **Sharpness Deviation:** 1.5 standard deviations below mean [S3].
*   **SfM Error Threshold:** 1.5 pixels [S3].

### Edge Cases and Pitfalls
*   **Model Dependency:** Performance is influenced by the accuracy of pretrained models (NIMA, DeepLab v3, Mask R-CNN) [S2, unofficial].
*   **SfM Accuracy:** Motion detection for vehicles relies on SfM point density, which is noted as effective but not completely accurate [S3].
*   **Manual Verification:** Test set selection requires manual verification to minimize transient occluders [S1][S2, unofficial].
*   **License Plate Constraints:** License plate masks must be constrained to segmented vehicle masks to avoid false positives [S3].

## Operating characteristics
*   **Time Complexity:** Dominated by the inference time of DeepLab v3, Mask R-CNN, and NIMA [G]. For a scene with $N$ images, the complexity is $O(N \times T_{model})$, where $T_{model}$ is the time to run the segmentation and quality assessment models [G].
*   **Memory Complexity:** Requires storing masks and intermediate results for all images [G]. SfM point cloud storage is also required for dynamic object detection [S3].
*   **Strengths:** Effectively removes transient objects and low-quality images, leading to more robust training for neural radiance fields in unconstrained environments [S1][S2, unofficial].
*   **Limitations:** Relies on external models which may not generalize to all scenes. Manual verification for test sets is labor-intensive [S1][S2, unofficial].
*   **When to Use:** When training neural radiance fields on unconstrained photo collections (e.g., phototourism datasets) where transient objects are prevalent [S1].

## Background
The method originates from the NeRF-W (NeRF in the Wild) paper, which addressed the challenge of evaluating view synthesis on unconstrained photo collections [S1]. It was further adopted and adapted in subsequent works such as UP-NeRF [S2, unofficial] and Hierarchical 3D Gaussian Splatting [S3] to handle real-world data quality issues. The approach combines aesthetic quality metrics (NIMA) with semantic segmentation (DeepLab v3, Mask R-CNN) and geometric consistency checks (SfM) to create a robust preprocessing pipeline [S1][S2, unofficial][S3].

## Sources
[S1] NeRF in the Wild: Neural Radiance Fields for Unconstrained Photo Collections, https://doi.org/10.1109/cvpr46437.2021.00713, fetched 2026-10-26
[S2] UP-NeRF: Unconstrained Pose-Prior-Free Neural Radiance Fields, https://arxiv.org/abs/2311.03784v2, fetched 2026-10-26 (unofficial)
[S3] A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets, https://www.youtube.com/watch?v=p-mb2TzVJZk, fetched 2026-10-31
