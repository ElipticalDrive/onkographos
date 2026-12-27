# Volume Partitioning Pipeline
## Overview
The Volume Partitioning Pipeline preprocesses 3D volumetric data by identifying foreground regions, optionally partitioning them spatially or by intensity, cropping them to tight bounding boxes, and exporting them as compact raw files with associated metadata [S1, unofficial]. It solves the problem of managing large, sparse, or heterogeneous volumes by reducing memory footprint and preparing data for efficient downstream rendering or compression [S1, unofficial]. It differs from sibling methods like [VolumeSegmenter Pipeline](11584-volumesegmenter-pipeline.md) by focusing on explicit partitioning and bounding-box extraction rather than general segmentation [S1, unofficial].
## How it works
**Inputs and Outputs:**
- **Input:** A 3D volume (typically uint8 or uint16), processing parameters (mode, components, threshold, etc.) [S1, unofficial].
- **Output:** A directory containing one `.raw` file per component (containing cropped, downsampled voxel data) and a `metadata.json` file describing the structure, origins, and integrity of the data [S1, unofficial].

**Data Structures:**
- **Metadata JSON:** A single JSON object with the following fields:
  - `schema_version` (int): Set to 2.
  - `dtype` (str): Data type, e.g., 'uint8'.
  - `array_order` (str): Memory layout, e.g., 'ZYX'.
  - `coordinate_order` (str): Spatial axis order, e.g., 'XYZ'.
  - `input_file` (str): Path to original input.
  - `input_sha256` (str): SHA-256 hash of input.
  - `dimensions_xyz` (list[int]): Original volume dimensions.
  - `original_bytes` (int): Size of original volume in bytes.
  - `parameters` (dict): The parameters used for processing.
  - `foreground_metrics` (dict): Metrics about foreground detection (e.g., `original_nonzero`, `retained_nonzero`).
  - `components` (list[dict]): One entry per partitioned component. Each entry contains:
    - `file` (str): Filename of the component raw file.
    - `dimensions_xyz` (list[int]): Dimensions of the cropped component.
    - `origin_xyz` (list[int]): Origin of the crop box in original coordinates.
    - `spacing_xyz` (list[float]): Voxel spacing.
    - `extent_xyz` (list[int]): Size of the crop box.
    - `bytes` (int): Size of the raw file.
    - `sha256` (str): SHA-256 hash of the raw file.
  - `output_bytes` (int): Total size of all component raw files.
  - `processing_seconds` (float): Time taken to process.
  - `reconstruction` (str): Note on how to reconstruct the original or interpret the data.

**Parameters:**
- `mode` (str): Processing mode. Choices: 'original', 'crop', 'partition'. Default: 'partition' [S1, unofficial].
- `components` (int): Number of partitions. Range: 1–15. Default: 8 [S1, unofficial].
- `spatial_weight` (float): Weight for k-means partitioning. Range: [0,1]. Default: 0.5 [S1, unofficial].
- `downsample` (int): Downsampling factor applied to all axes. Range: >= 1. Default: 1 [S1, unofficial].
- `threshold` (float or None): Foreground cutoff value. Range: [0,255]. If None, uses automatic background thresholding [S1, unofficial].
- `cleanup` (str): Foreground cleanup strategy. Choices: 'none', 'connected', 'opening', 'legacy'. Default: 'none' [S1, unofficial].
- `min_region_voxels` (int): Minimum voxel count for valid regions. Default: 512 [S1, unofficial].
- `strategy` (str): Partition strategy. Choices: 'spatial', 'kmeans'. Default: 'spatial' [S1, unofficial].
- `seed` (int): Random seed for k-means. Default: 42 [S1, unofficial].

**Steps:**
1. **Validate Inputs:** Ensure `mode` is one of 'original', 'crop', 'partition'. Ensure `components` is between 1 and 15. Ensure `spatial_weight` is in [0,1]. Ensure `downsample` is an integer >= 1. If `threshold` is provided, ensure it is in [0,255] [S1, unofficial].
2. **Read Volume and Compute Cutoff:** Read the input volume. Determine the cutoff value: if `mode` is 'original', cutoff = 0.0; otherwise, if `threshold` is None, compute `cutoff = background_threshold(original, seed)`; else, `cutoff = float(threshold)` [S1, unofficial].
3. **Compute Foreground Mask:** Call `select_foreground(cutoff, cleanup, min_region_voxels)` to generate a boolean mask and metrics. Create a `retained` array where `retained = np.where(mask, original, 0).astype(np.uint8)` [S1, unofficial].
4. **Partition (if mode is 'partition'):** If `strategy` is 'spatial', call `spatial_partition(retained, components)` to get label IDs. If `strategy` is 'kmeans', call `kmeans_partition(retained, components, seed, spatial_weight)` to get label IDs. If `mode` is 'crop' or 'original', set `labels = (retained > 0).astype(np.uint8)` (single foreground label) [S1, unofficial].
5. **Process Components:** Iterate over unique label IDs > 0. For each ID: compute the bounding box `(lo, hi)` from the coordinates of voxels with this label; extract the subvolume defined by `(lo, hi)`; apply the mask for this label to the subvolume; downsample the data by the `downsample` factor along all axes: `data = data[::downsample, ::downsample, ::downsample].copy()`; write `data` to `component_{id}.raw`; record dimensions, origin, spacing, extent, bytes, and SHA-256 hash of the file [S1, unofficial].
6. **Generate Metadata:** Create `metadata.json` with schema version 2, dtype, array/coordinate order, input metadata, parameters, foreground metrics, component records, and a reconstruction note [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import hashlib
import json
from pathlib import Path

def volume_partitioning_pipeline(input_path, output_dir, params):
    mode = params.get('mode', 'partition')
    components = params.get('components', 8)
    spatial_weight = params.get('spatial_weight', 0.5)
    downsample = params.get('downsample', 1)
    threshold = params.get('threshold', None)
    cleanup = params.get('cleanup', 'none')
    min_region_voxels = params.get('min_region_voxels', 512)
    strategy = params.get('strategy', 'spatial')
    seed = params.get('seed', 42)
    spacing_xyz = params.get('spacing_xyz', [1.0, 1.0, 1.0])

    if mode not in ('original', 'crop', 'partition'):
        raise ValueError(f"Invalid mode: {mode}")
    if not (1 <= components <= 15):
        raise ValueError(f"Components must be 1-15, got {components}")
    if not (0 <= spatial_weight <= 1):
        raise ValueError(f"spatial_weight must be in [0,1], got {spatial_weight}")
    if not isinstance(downsample, int) or downsample < 1:
        raise ValueError(f"downsample must be integer >= 1, got {downsample}")
    if threshold is not None and not (0 <= threshold <= 255):
        raise ValueError(f"threshold must be in [0,255], got {threshold}")

    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)

    original = np.load(input_path)
    if mode == 'original':
        cutoff = 0.0
    else:
        if threshold is None:
            # [G] background_threshold implementation not provided in sources; uses percentile heuristic here
            cutoff = float(np.percentile(original[original > 0], 10)) if np.any(original > 0) else 0.0
        else:
            cutoff = float(threshold)

    # [G] select_foreground implementation not provided in sources; uses simple threshold here
    mask = original > cutoff
    retained = np.where(mask, original, 0).astype(np.uint8)

    if mode == 'partition':
        if strategy == 'spatial':
            # [G] spatial_partition implementation not provided in sources
            labels = np.zeros_like(retained, dtype=np.uint8)
        elif strategy == 'kmeans':
            # [G] kmeans_partition implementation not provided in sources
            labels = np.zeros_like(retained, dtype=np.uint8)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    else:
        labels = (retained > 0).astype(np.uint8)

    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels > 0]

    component_records = []
    total_output_bytes = 0

    for label_id in unique_labels:
        coords = np.argwhere(labels == label_id)
        if len(coords) == 0:
            continue
        lo = coords.min(axis=0)
        hi = coords.max(axis=0)

        subvol = retained[lo[0]:hi[0]+1, lo[1]:hi[1]+1, lo[2]:hi[2]+1]
        submask = mask[lo[0]:hi[0]+1, lo[1]:hi[1]+1, lo[2]:hi[2]+1]
        subvol = np.where(submask, subvol, 0).astype(np.uint8)

        if downsample > 1:
            subvol = subvol[::downsample, ::downsample, ::downsample].copy()

        filename = f"component_{label_id}.raw"
        filepath = out / filename
        subvol.tofile(filepath)
        file_bytes = subvol.nbytes
        total_output_bytes += file_bytes

        sha256_hash = hashlib.sha256(subvol.tobytes()).hexdigest()

        component_records.append({
            "file": filename,
            "dimensions_xyz": list(subvol.shape),
            "origin_xyz": lo.tolist(),
            "spacing_xyz": spacing_xyz,
            "extent_xyz": (hi - lo + 1).tolist(),
            "bytes": file_bytes,
            "sha256": sha256_hash
        })

    metadata = {
        "schema_version": 2,
        "dtype": "uint8",
        "array_order": "ZYX",
        "coordinate_order": "XYZ",
        "input_file": str(input_path),
        "input_sha256": hashlib.sha256(original.tobytes()).hexdigest(),
        "dimensions_xyz": list(original.shape),
        "original_bytes": original.nbytes,
        "parameters": params,
        "foreground_metrics": {"original_nonzero": int(np.count_nonzero(original)), "retained_nonzero": int(np.count_nonzero(retained))},
        "original_nonzero": int(np.count_nonzero(original)),
        "retained_nonzero": int(np.count_nonzero(retained)),
        "components": component_records,
        "output_bytes": total_output_bytes,
        "processing_seconds": 0.0,
        "reconstruction": "Components can be reconstructed by placing each component's data at its origin_xyz with its extent_xyz, then upsampling if needed."
    }

    with open(out / "metadata.json", "w") as f:
        json.dump(metadata, f, separators=(',', ':'))
```
## Subtopics

### [Bounded-Memory Large Volume Export](11587-bounded-memory-large-volume-export.md)
Processes large 3D volumes with bounded memory by streaming chunks, computing intensity baselines, cropping to disjoint aligned bricks, and writing compressed outputs. It differs by explicitly enforcing a memory bound through chunked streaming and packing only foreground voxels into a compact, offset-indexed raw file, discarding background values entirely.

### [K-Means Spatial-Intensity Partitioning](11588-k-means-spatial-intensity-partitioning.md)
Partitions a 3D volume into components by clustering foreground voxels based on a weighted combination of spatial coordinates and intensity values. It sets itself apart by incorporating intensity into the clustering metric, producing multiple semantic partitions rather than a single binary mask.

### [Greedy Axis-Aligned Spatial Partitioning](11589-greedy-axis-aligned-spatial-partitioning.md)
Creates a disjoint spatial partition of a 3D volume into axis-aligned bounding boxes using a greedy heuristic that minimizes bounding box volume. It differs by using a direct greedy box-splitting approach rather than slab-projection slices for out-of-core processing.

### [Automatic Crop Box Generation via Otsu Thresholding](17117-automatic-crop-box-generation-via-otsu-thresholding.md)
Automatically computes a tight bounding box for a 3D volume by thresholding a downsampled level using Otsu's method, identifying connected components, and projecting the result to the target resolution. It sets itself apart by focusing on global intensity separation rather than spatial clustering.

### [Temporal Sequence Segmentation](17546-temporal-sequence-segmentation.md)
Splits a volumetric time sequence into multiple short segments of varying length to facilitate robust clustering and reduce computational load. It differs by grouping neighboring time steps based on high similarity and temporal continuity without seeking global distinct boundaries.

### Data Partitioning
Divides display data into N equal sizes according to the sub-display system size [S2]. It is used in swept-volume volumetric displays to reduce the data needed for rendering by assigning slices' data from (Nslice/2+1) to Nslice with from 0 to (Nslice/2-1) [S2]. Parameter: N: Number of sub-display modules [S2].

### Feature Plane Splitting
Handles segmented datasets by replacing small blocks of N voxels with a single voxel split by a feature plane into two regions of constant values [S3]. Steps: Identify small blocks of N voxels in segmented datasets. Replace each block with a single voxel. Define a feature plane that splits the voxel into two regions [S3]. Assign constant values to each region [S3]. Comparison: Has little overhead over storing precomputed gradients. Feature planes provide minimal geometric information about underlying volume regions that can be effectively exploited for volume rendering [S3].

### VolumeRange Partitioning
Partitions the interval $[t_0, t_1]$ of a VolumeRange into $n_{\text{samples}}$ sub-intervals using provided midpoints $t_s$, returning lower bounds, upper bounds, and deltas for each sample [S4, unofficial]. Steps: Compute midpoints between consecutive samples: $mids = (t_s[..., 1:, :] + t_s[..., :-1, :]) \times 0.5$. Construct lower bounds by concatenating $t_0$ with mids: $lower = \text{torch.cat}([self.t_0[..., \text{None}, :], mids], \text{dim}=-2)$ [S4, unofficial]. Construct upper bounds by concatenating mids with $t_1$: $upper = \text{torch.cat}([mids, self.t_1[..., \text{None}, :]], \text{dim}=-2)$ [S4, unofficial]. Compute deltas as the difference between upper and lower: $\delta = upper - lower$ [S4, unofficial]. Parameter: $t_s$: Input tensor of shape $[\text{batch\_size}, *shape, n_{\text{samples}}, 1]$ containing sample positions [S4, unofficial]. Layout: Returns a tuple of three tensors $(lower, upper, \delta)$, each with shape $[\text{batch\_size}, *shape, n_{\text{samples}}, 1]$ [S4, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Scales well with volume size when using bounded-memory export. Standard partitioning may hit memory limits for very large volumes [S1, unofficial].
- **Strengths:** Reduces data size significantly by cropping and downsampling. Prepares data for efficient rendering/compression [S1, unofficial]. Bounded-memory export allows processing of volumes larger than RAM [S1, unofficial].
- **Limitations:** Loss of information due to cropping and downsampling. Partitioning quality depends on parameters [G]. K-means may be slow for large volumes.
- **When to use:** When dealing with large, sparse volumes that need to be processed or rendered efficiently [S1, unofficial]. When memory is constrained.
- **When not to use:** When full resolution and full volume extent are required [S1, unofficial]. When real-time processing of the entire volume is needed without preprocessing [G].
## Background
The Volume Partitioning Pipeline is a preprocessing method for volumetric data, often used in conjunction with volume rendering and compression pipelines [S1, unofficial]. It builds on techniques for foreground detection, spatial partitioning, and data compression [G]. The specific implementation described in [S1, unofficial] is part of the VolumeSegmenter project, which aims to provide tools for segmenting and processing volumetric data [S1, unofficial]. The method is used to prepare data for downstream tasks such as rendering, compression, and analysis [S1, unofficial].
## Sources
[S1] Winson-L/VolumeSegmenter, https://github.com/Winson-L/VolumeSegmenter, fetched 2026-10-27 (unofficial)
[S2] PDF An Improved Design of 3D Swept-Volume Volumetric Display, https://jcomputers.us/vol9/jcp0901-34.pdf, fetched 2026-10-28
[S3] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S4] gsgen3d/gsgen, https://github.com/gsgen3d/gsgen, fetched 2026-10-27 (unofficial)
[S5] Reading Volume Datasets from Storage – Using Segmentation Metadata, for an Enhanced User Experience, https://doi.org/10.12700/aph.18.5.2021.5.12, fetched 2026-10-30
