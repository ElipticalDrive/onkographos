# Detail-based Segmentation

Also called: Detail-based NeRF Segmentation, Frequency-based Object Segmentation

## Overview
Detail-based Segmentation is a divide-and-conquer preprocessing strategy for NeRF training that partitions a scene into multiple radiance fields based on the spatial frequency of detected objects [S1]. It assigns high-frequency objects to dedicated NeRFs while grouping low-frequency objects into a shared NeRF, thereby reducing the learning burden on individual networks and improving rendering quality for complex details [S1]. Unlike sibling methods that may rely on semantic segmentation or fixed geometric decomposition, this approach uses a frequency-based metric to determine the necessity of separate representations [S1].

## How it works
**Inputs:** A set of training images with known camera poses; an object detection model capable of generating bounding masks for objects within these images [S1].
**Outputs:** A set of segmented image crops (scaled) and a mapping of objects to specific NeRF instances (dedicated or shared) [S1].

**Data Structures:**
*   `ObjectRecord`: A structure storing metadata for each detected object instance.
    *   `object_id`: Unique identifier for the object class/instance.
    *   `max_frequency`: The maximum detail frequency recorded across all training images for this object.
    *   `masks`: A list of binary masks, one per training image, indicating the pixel locations of the object.
    *   `assigned_nerf_id`: Integer identifier for the NeRF network responsible for this object.

**Parameters:**
*   `threshold_frequency`: A user-adjustable scalar value used to distinguish between high-frequency and low-frequency objects [S1]. The threshold can be adjusted by users to better suit their specific needs [S1].

**Steps:**
1.  **Object Detection:** Apply an object detection algorithm to all training images to identify objects and generate binary masks covering the pixels occupied by each object [S1].
2.  **Frequency Calculation:** For each detected object in each image, calculate the "detail frequency" of the object within that specific image [S1]. The exact formula for detail frequency is not provided in the sources [S1].
3.  **Max Frequency Aggregation:** For each unique object, determine its maximum frequency across all training images where it appears. Store this as `max_frequency` in the `ObjectRecord` [S1].
4.  **Segmentation Decision:** Compare each object's `max_frequency` against `threshold_frequency` [S1]:
    *   If `max_frequency` > `threshold_frequency`: The object is considered high-frequency and is assigned a dedicated NeRF [S1].
    *   If `max_frequency` <= `threshold_frequency`: The object is considered low-frequency and is grouped with other low-frequency objects into a single shared NeRF [S1].
    *   *Note:* The method uses maximum frequency rather than average frequency because maximum frequency better reflects the importance of an object to the user's viewing experience [S1].
5.  **Image Extraction:** For each object (whether dedicated or shared), extract the corresponding region from each training image using the stored masks. The boundary of the extracted region is defined by the outermost pixels of the mask [S1].
6.  **Scaling:** Apply interpolation scaling to the extracted object regions to enlarge the target object within the new image frame, while retaining the original image dimensions [S1]. This process reduces the spatial frequency of the details the network needs to learn [S1].
7.  **Training Set Creation:** The scaled images form the dedicated training set for the corresponding NeRF network(s) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def detail_based_segmentation(training_images, camera_poses, object_detector, threshold_frequency):
    # Data structure to hold object statistics
    # Key: object_id, Value: {'max_freq': float, 'masks': list, 'assigned_nerf_id': int}
    object_records = {}

    # Step 1 & 2: Detect objects and calculate frequency per image
    for image_idx, image in enumerate(training_images):
        detections = object_detector.detect(image)
        for detection in detections:
            obj_id = detection.id
            mask = detection.mask
            freq = calculate_detail_frequency(image, mask) # Formula not provided in sources [S1]. [G]

            if obj_id not in object_records:
                object_records[obj_id] = {
                    'max_freq': 0.0,
                    'masks': [None] * len(training_images),
                    'assigned_nerf_id': None
                }

            # Update max frequency
            if freq > object_records[obj_id]['max_freq']:
                object_records[obj_id]['max_freq'] = freq

            # Store mask for this image
            object_records[obj_id]['masks'][image_idx] = mask

    # Step 3 & 4: Determine NeRF assignment based on max frequency
    shared_nerf_id = 0 # ID for the shared low-frequency NeRF
    dedicated_nerf_counter = 1 # ID for dedicated high-frequency NeRFs

    for obj_id, record in object_records.items():
        if record['max_freq'] > threshold_frequency:
            # High frequency: assign dedicated NeRF
            record['assigned_nerf_id'] = dedicated_nerf_counter
            dedicated_nerf_counter += 1
        else:
            # Low frequency: assign to shared NeRF
            record['assigned_nerf_id'] = shared_nerf_id

    # Step 5 & 6: Extract and scale images for each NeRF
    # Group objects by assigned_nerf_id
    nerf_training_sets = {}
    for obj_id, record in object_records.items():
        nerf_id = record['assigned_nerf_id']
        if nerf_id not in nerf_training_sets:
            nerf_training_sets[nerf_id] = []

        # Extract and scale for each image where the object exists
        for image_idx, mask in enumerate(record['masks']):
            if mask is not None:
                # Extract region using outermost pixels of mask
                cropped_image = extract_region(training_images[image_idx], mask)

                # Scale up the object using interpolation
                scaled_image = interpolate_scale(cropped_image, target_size=training_images[image_idx].shape)

                nerf_training_sets[nerf_id].append({
                    'image': scaled_image,
                    'camera_pose': camera_poses[image_idx],
                    'object_id': obj_id
                })

    return nerf_training_sets

def calculate_detail_frequency(image, mask):
    # Formula not provided in sources [S1]. [G]
    return 0.0

def extract_region(image, mask):
    # Extracts the region defined by the mask, using outermost pixels as boundaries.
    rows, cols = mask.shape
    y_coords = [r for r in range(rows) if any(mask[r, c] for c in range(cols))]
    x_coords = [c for c in range(cols) if any(mask[r, c] for r in range(rows))]
    if not y_coords or not x_coords:
        return image
    y_min, y_max = min(y_coords), max(y_coords)
    x_min, x_max = min(x_coords), max(x_coords)
    return image[y_min:y_max+1, x_min:x_max+1]

def interpolate_scale(cropped_image, target_size):
    # Scales the cropped image to the target size using interpolation.
    # Not specified in sources [S1]. [G]
    return cropped_image
```

## Operating characteristics
*   **Complexity:** The method adds a preprocessing overhead proportional to the number of training images and objects, involving detection, frequency calculation, and image scaling [S1]. The upscaling reduces the spatial frequency of details the network must learn, leading to improved rendering quality [S1].
*   **Performance:** The approach improves rendering quality for high-frequency regions by alleviating the weak learning ability of single NeRFs for such details [S1]. It allows for parallel training of multiple NeRFs, which can be beneficial for resource-constrained environments like mobile devices [S1].
*   **Limitations:** The method relies on the accuracy of the object detector and the definition of "detail frequency." The threshold frequency is a user-adjustable parameter that requires tuning for specific scenes [S1]. The sources do not provide specific quantitative performance metrics (e.g., SSIM improvements, training time reduction) for this specific segmentation module alone, though general NeRFlex results are mentioned in the context of mesh granularity [S1].

## Background
Detail-based Segmentation is part of the NeRFlex framework, which focuses on resource-aware, real-time, high-quality rendering of complex scenes on mobile devices [S1]. The method was introduced to address the limitation that a single NeRF has weak learning ability for high-frequency details, which results in lower rendering quality in those regions [S1]. By segmenting objects based on their detail frequency, the method abstracts away network details and can be directly applied to all NeRF variants without modifications [S1].

## Sources
[S1] NeRFlex: Resource-aware Real-time High-quality Rendering of Complex Scenes on Mobile Devices, https://doi.org/10.1109/icdcs63083.2025.00067, fetched 2026-10-29
