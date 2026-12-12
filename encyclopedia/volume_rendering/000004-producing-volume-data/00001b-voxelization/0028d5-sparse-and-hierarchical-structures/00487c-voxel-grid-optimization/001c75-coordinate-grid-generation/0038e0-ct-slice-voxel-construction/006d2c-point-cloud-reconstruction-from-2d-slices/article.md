# Point Cloud Reconstruction from 2D Slices


## Overview
This method reconstructs a 3D shell/point cloud from a series of 2D image slices by extracting boundary points from binary masks and assigning them depth coordinates [S1, unofficial]. It differs from volumetric voxelization (e.g., [CT Slice Voxel Construction](8351-ct-slice-voxel-construction.md)) by producing a sparse set of surface points rather than a dense grid of voxels [G].

## How it works
**Inputs:**
- A directory of 2D image files (e.g., `.tif`) [S1, unofficial].
- `slice_thickness`: Distance between slices in the z-axis [S1, unofficial].
- `xy_scale`: Scaling factor for x and y coordinates [S1, unofficial].
- `target_resolution`: Target width and height for resizing images [S1, unofficial].
- `threshold_min`, `threshold_max`: Range for binary mask creation [S1, unofficial].

**Outputs:**
- A numpy array of shape $(-1, 3)$ containing unique 3D points $[x, y, z]$ as `float32` [S1, unofficial].

**Data Structures:**
- `points`: A list of lists/arrays containing three float values $[x, y, z]$ [S1, unofficial].
- `masks`: A list of 2D numpy arrays (uint8), padded with blank masks at the start and end [S1, unofficial].

**Parameters:**
- `slice_thickness`: Typical value 0.2 [S1, unofficial].
- `xy_scale`: Typical value 1.0 [S1, unofficial].
- `target_resolution`: Typical value $(100, 100)$ [S1, unofficial].
- `threshold`: Typical range $[0, 100]$ for binary mask generation [S1, unofficial].

**Steps:**
1. **Load and Preprocess:** Iterate through the input directory [S1, unofficial]. Filter for image files (e.g., ending in `.tif`) [S1, unofficial]. Read each image in grayscale [S1, unofficial]. Resize each image to `target_resolution` using `cv2.resize` [S1, unofficial].
2. **Mask Generation:** For each resized image, create a binary mask [S1, unofficial]. Pixels with values in $[threshold\_min, threshold\_max]$ are set to 255 (white); others are set to 0 (black) using `cv2.inRange` [S1, unofficial].
3. **Padding:** Append a blank mask (all zeros) to the beginning and end of the mask list to handle boundary conditions for the first and last slices [S1, unofficial].
4. **Point Extraction Loop:** Initialize `depth` to 0 [S1, unofficial]. Iterate through the masks from index $1$ to $N-2$ (where $N$ is the total number of masks including padding) [S1, unofficial]. Let $M_{prev}$, $M_{curr}$, and $M_{next}$ be the masks at indices $i-1$, $i$, and $i+1$ respectively [S1, unofficial].
    a. **Previous Boundary Points:** Create a temporary mask $M_{prev\_slice}$ where pixels are taken from $M_{curr}$ only if the corresponding pixel in $M_{prev}$ is 0 [S1, unofficial]. Add all non-zero points from $M_{prev\_slice}$ to `points` at `depth` [S1, unofficial].
    b. **Next Boundary Points:** Create a temporary mask $M_{next\_slice}$ where pixels are taken from $M_{curr}$ only if the corresponding pixel in $M_{next}$ is 0 [S1, unofficial]. Add all non-zero points from $M_{next\_slice}$ to `points` at `depth` [S1, unofficial].
    c. **Contour Points:** Extract contours from $M_{curr}$ using `cv2.findContours` with `RETR_TREE` and `CHAIN_APPROX_NONE` [S1, unofficial]. Add all contour points to `points` at `depth` [S1, unofficial].
    d. **Depth Increment:** Increase `depth` by `slice_thickness` [S1, unofficial].
5. **Rescaling:** For each point $[x, y, z]$ in `points`, update $x \leftarrow x \times xy\_scale$ and $y \leftarrow y \times xy\_scale$ [S1, unofficial].
6. **Deduplication:** Convert `points` to a numpy array of `float32` [S1, unofficial]. Reshape to $(-1, 3)$ [S1, unofficial]. Remove duplicate points using `np.unique` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import cv2
import numpy as np
import os

def add_points(mask, points_list, depth):
    """Extracts coordinates from a binary mask and appends them to points_list."""
    mask_points = np.where(mask == 255)
    for ind in range(len(mask_points[0])):
        y = mask_points[0][ind]
        x = mask_points[1][ind]
        points_list.append([x, y, depth])

def reconstruct_point_cloud(image_folder, slice_thickness=0.2, xy_scale=1.0, 
                            target_res=(100, 100), threshold=(0, 100)):
    files = [f for f in os.listdir(image_folder) if f.endswith('.tif')]
    images = []
    for f in files:
        img = cv2.imread(os.path.join(image_folder, f), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, target_res)
        images.append(img)
    
    if not images:
        return np.empty((0, 3), dtype=np.float32)

    masks = []
    masks.append(np.zeros_like(images[0], dtype=np.uint8))
    
    for img in images:
        mask = cv2.inRange(img, threshold[0], threshold[1])
        masks.append(mask)
        
    masks.append(np.zeros_like(images[-1], dtype=np.uint8))
    
    points = []
    depth = 0.0
    
    for i in range(1, len(masks) - 1):
        prev_mask = masks[i-1]
        curr_mask = masks[i]
        next_mask = masks[i+1]
        
        prev_slice = np.zeros_like(curr_mask)
        prev_slice[prev_mask == 0] = curr_mask[prev_mask == 0]
        add_points(prev_slice, points, depth)
        
        next_slice = np.zeros_like(curr_mask)
        next_slice[next_mask == 0] = curr_mask[next_mask == 0]
        add_points(next_slice, points, depth)
        
        _, contours, _ = cv2.findContours(curr_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            for point in contour:
                points.append([point[0][0], point[0][1], depth])
                
        depth += slice_thickness
        
    for i in range(len(points)):
        points[i][0] *= xy_scale
        points[i][1] *= xy_scale
        
    if not points:
        return np.empty((0, 3), dtype=np.float32)
        
    points_arr = np.array(points, dtype=np.float32)
    unique_points = np.unique(points_arr, axis=0)
    
    return unique_points
```

**Edge Cases and Pitfalls:**
- **Empty Slices:** If a slice contains no foreground pixels, the mask is all zeros [G]. The logic still holds, but no points are added for that depth [G].
- **Boundary Conditions:** Padding with blank masks ensures that the first and last actual slices are processed correctly against a "null" neighbor, preventing edge artifacts where the object might abruptly start or end [S1, unofficial].
- **Duplicate Points:** Points may be added multiple times if they appear in both contour extraction and boundary slice logic, or if adjacent slices share boundary pixels [S1, unofficial]. `np.unique` handles this [S1, unofficial].
- **Coordinate System:** The code assumes standard image coordinates (x horizontal, y vertical) [G]. The z-axis is discrete and determined by the loop index [G].
- **OpenCV Version:** `cv2.findContours` return value order changed between OpenCV 2.x and 3/4.x [G]. The pseudocode uses the three-value return format `(image, contours, hierarchy)` to match the source implementation [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G]. Standard contour extraction and point iteration scale linearly with the number of pixels and slices [G].
- **Memory Complexity:** Not given in the sources [G]. Scales linearly with the number of extracted points before deduplication [G].
- **Strengths:** Produces a lightweight representation suitable for rendering shells or generating meshes [G]. Simple to implement [G].
- **Limitations:** Does not capture internal volume information [G]. Resolution is limited by the input slice spacing and image resolution [G]. Artifacts may occur if slices are not perfectly aligned or if the thresholding is inconsistent [G].
- **When to use:** When only the surface geometry is needed for visualization or meshing, and memory is constrained [G].
- **When not to use:** When volumetric analysis (e.g., density, internal structure) is required [G]. Use [CT Slice Voxel Construction](8351-ct-slice-voxel-construction.md) or direct voxelization instead [G].

## Background
This method is a practical approach for converting 2D image stacks (such as TIFF sequences from microscopes or CT scanners) into 3D point clouds for visualization or further processing (e.g., mesh generation) [S1, unofficial]. It relies on basic image processing techniques (thresholding, contour detection) and geometric assembly [G]. It is often used in bio-imaging and medical visualization pipelines where a quick 3D representation of a structure (like a tumor or cell) is needed without the computational cost of full volumetric rendering [S1, unofficial]. The specific implementation described is derived from community solutions for creating PLY files from 2D image series [S1, unofficial].

## Sources
[S1] How to create a 3D image with series of 2D Image, https://stackoverflow.com/questions/66699525/how-to-create-a-3d-image-with-series-of-2d-image, fetched 2026-10-26 (unofficial)
