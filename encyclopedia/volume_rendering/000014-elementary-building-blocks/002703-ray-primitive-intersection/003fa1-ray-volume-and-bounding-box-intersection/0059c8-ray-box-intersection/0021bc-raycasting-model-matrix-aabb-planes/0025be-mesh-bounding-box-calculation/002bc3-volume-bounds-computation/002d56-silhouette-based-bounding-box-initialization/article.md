# Silhouette-based Bounding Box Initialization
## Overview
Silhouette-based Bounding Box Initialization computes an Axis-Aligned Bounding Box (AABB) that encloses a scene by projecting ground truth silhouettes from training cameras [S1, unofficial]. It sets itself apart from extent-based or octree methods by using silhouette union to define spatial bounds before adaptive learning or sparse voxel grid construction begins [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:** `train_cameras` (camera poses and intrinsics), `groundTruth` (silhouette masks), `scene` (target scene object), `datasetSize` (number of views), `silhouetteRadius` (expansion radius), `is_sparse` (boolean flag for scene sparsity), `skipIndex` and `skips` (view indices to exclude), `configs->silhouetteInitial` (enable flag) [S1, unofficial].
**Outputs:** `scene.bbox_depth_max/min`, `scene.bbox_height_max/min`, `scene.bbox_width_max/min` (AABB limits), `scene.adaptiveLRDevice` (learning rate parameters) [S1, unofficial].

### Data Structures
`Camera`: Contains projection matrix `cameraKernel[9]`, translation `translateMat[3]`, and image dimensions `targetImageSize[2]` [S1, unofficial].
`Scene`: Contains bounding box limits (`bbox_depth_max/min`, `bbox_height_max/min`, `bbox_width_max/min`) and device memory for learning rates (`adaptiveLRDevice`) [S1, unofficial].

### Algorithm Steps
1. Check `configs->silhouetteInitial`. If false, create `tempScene`, initialize it, compute bbox, copy limits to `scene`, and free `tempScene` [S1, unofficial].
2. If true and `is_sparse` is false, call `bbox_silhouette` directly on `scene` with `is_sparse=false` [S1, unofficial].
3. If true and `is_sparse` is true, create `tempScene`, initialize it with parameters `sceneWidth`, `sceneHeight`, `sceneDepth`, `true`, `true`, `0.1`, `-10.`, `0.5`, `1.`, call `bbox_silhouette` on `tempScene` with `is_sparse=true`, copy bbox limits and `adaptiveLRDevice` to `scene`, and free `tempScene` [S1, unofficial].
4. The `bbox_silhouette` step projects silhouettes, expands by `silhouetteRadius`, and computes the union to update the scene's bounding box fields [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Scene:
    def __init__(self):
        self.bbox_depth_max = self.bbox_depth_min = 0.0
        self.bbox_height_max = self.bbox_height_min = 0.0
        self.bbox_width_max = self.bbox_width_min = 0.0
        self.adaptive_lr_device = []
        self.width = self.height = self.depth = 0.0

    def init_self(self, w, h, d, f1, f2, p1, p2, p3, p4):
        self.width, self.height, self.depth = w, h, d
        # Internal flags and parameters initialized as per source [S1, unofficial]

    def free_self(self):
        del self.adaptive_lr_device

def compute_bbox_from_silhouettes(cameras, ground_truth, target_scene, dataset_size, radius, is_sparse, skip_idx, skips):
    # Projects silhouettes, expands by radius, computes union, updates target_scene bbox fields [G]
    pass

def copy_bboxes(src, dst):
    dst.bbox_depth_max, dst.bbox_depth_min = src.bbox_depth_max, src.bbox_depth_min
    dst.bbox_height_max, dst.bbox_height_min = src.bbox_height_max, src.bbox_height_min
    dst.bbox_width_max, dst.bbox_width_min = src.bbox_width_max, src.bbox_width_min

def silhouette_based_bbox_init(train_cameras, ground_truth, scene, dataset_size, silhouette_radius, is_sparse, skip_index, skips, configs):
    if not configs.silhouette_initial:
        temp_scene = Scene()
        temp_scene.init_self(scene.width, scene.height, scene.depth, True, True, 0.1, -10.0, 0.5, 1.0)
        compute_bbox_from_silhouettes(train_cameras, ground_truth, temp_scene, dataset_size, silhouette_radius, True, skip_index, skips)
        copy_bboxes(temp_scene, scene)
        temp_scene.free_self()
    elif not is_sparse:
        compute_bbox_from_silhouettes(train_cameras, ground_truth, scene, dataset_size, silhouette_radius, False, skip_index, skips)
    else:
        temp_scene = Scene()
        temp_scene.init_self(scene.width, scene.height, scene.depth, True, True, 0.1, -10.0, 0.5, 1.0)
        compute_bbox_from_silhouettes(train_cameras, ground_truth, temp_scene, dataset_size, silhouette_radius, True, skip_index, skips)
        copy_bboxes(temp_scene, scene)
        scene.adaptive_lr_device = temp_scene.adaptive_lr_device.copy() # [G] standard device memory copy
        temp_scene.free_self()
```

### Parameters
`silhouetteRadius`: Expansion radius for silhouette projections [S1, unofficial].
`skipIndex`: Single view index to exclude [S1, unofficial].
`skips`: List of view indices to exclude [S1, unofficial].
`configs->silhouetteInitial`: Boolean flag enabling the method [S1, unofficial].

### Edge Cases and Pitfalls
Sparse scenes require a temporary scene with specific padding parameters (`0.1`, `-10.`, `0.5`, `1.0`) to compute bounds correctly [S1, unofficial]. Large-scale scenes may exceed GPU memory limits during simultaneous processing, necessitating sub-scene decomposition [S2].
## Subtopics

### Sub-scene Spatial Decomposition and Bounding Box Computation
A spatial decomposition methodology that assigns cameras to sub-scenes to facilitate precise resource allocation and spatial indexing for large-scale scene reconstruction [S2]. It computes the initial bounding box for a sub-scene as the union of the individual camera projection bounding boxes associated with that sub-scene, then refines the region by computing the minimum bounding rectangle that encompasses the entire scene range observed by all cameras in the sub-scene [S2]. This resulting rectangle is used as the scene bounding box for the sub-scene [S2]. It uses Instant-NGP as the baseline model for training sub-scene models, chosen for its speed to meet near-real-time requirements for large-scale reconstruction [S2]. Default parameters include `MaxNum` (maximum cameras per sub-scene) of 113 to prevent GPU memory overflow on 24GB GPUs, `TopNum` (initial maximum cameras per cluster) of 90, and `Training iterations` of $5 \times 10^3$ [S2].

## Operating characteristics
The method handles sparse and dense representations differently by routing sparse scenes through a temporary scene structure with explicit padding parameters [S1, unofficial]. Sub-scene decomposition limits peak memory usage by restricting the number of cameras processed simultaneously (e.g., `MaxNum=113`) [S2]. The sub-scene variant uses Instant-NGP as a baseline to meet near-real-time reconstruction requirements [S2].
## Background
The method was employed in Clear-plenoxels for initializing bounding boxes and adaptive learning rates using silhouette information [S1, unofficial]. The sub-scene decomposition variant was introduced in BirdNeRF for fast neural reconstruction of large-scale scenes from aerial imagery, addressing GPU memory constraints and enabling near-real-time reconstruction [S2].
## Sources
[S1] nortonBryan/Clear-plenoxels, https://github.com/nortonBryan/Clear-plenoxels, fetched 2026-10-27 (unofficial)
[S2] BirdNeRF: fast neural reconstruction of large-scale scenes from aerial imagery., https://doi.org/10.1038/s41598-025-21206-z, fetched 2026-10-26
