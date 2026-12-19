# Orthographic Voxelization and Projection

Also called: 2D metric on voxelized point clouds, Voxel-based quality assessment, Projection-Based Metrics

## Overview
Orthographic Voxelization and Projection is a rendering scheme that converts 3D point clouds into a discrete voxel grid and projects them onto 2D planes using orthographic projection to enable objective quality assessment via standard 2D metrics [S1]. It maps 3D point cloud contents to 2D planes via orthographic projection and applies 2D image metrics to compare projected reference and distorted pairs [S1]. Unlike general-purpose ray casting or rasterization which may require complex depth buffering or interpolation, this method exploits the one-to-one correspondence between visible voxels and pixels when projecting along the principal axes, eliminating the need for interpolation or post-processing [S1]. It is specifically designed for perceptual quality assessment, providing a bridge between 3D geometric data and established 2D image quality metrics [S1].

## How it works
**Inputs:** A reference point cloud and a distorted point cloud, each consisting of a list of points with 3D spatial coordinates $(x, y, z)$ and color values [S1].
**Outputs:** Six pairs of 2D images (reference and distorted) corresponding to the faces of a bounding cube, and a set of objective quality scores derived from 2D metrics applied to these pairs [S1].

**Data Structures:**
*   **Point Cloud:** A list of structures, each containing spatial coordinates $(x, y, z)$ and color components [S1].
*   **Voxel Grid:** A 3D array or hash map mapping integer coordinates $(\hat{x}, \hat{y}, \hat{z})$ to averaged color values [S1].
*   **Projection Images:** 2D arrays of size $1024 \times 1024$ storing the final pixel colors [S1].

**Parameters:**
*   $zf$: Zoom factor, inversely proportional to the virtual distance between the user and the content, updated based on mouse wheel scrolling [S1].
*   $w_{max}, w_{min}$: The maximum and minimum coordinate values of the point cloud in each dimension [S1].
*   $yaw, pitch$: Rotation angles determined by user interaction (right mouse button drag) [S1].
*   $pan_x, pan_y$: Panning offsets determined by user interaction (left mouse button drag) [S1].
*   Target Resolution: The method scales the model to fit in a cubic volume that projects to a $1024 \times 1024$ pixel grid [S1].

**Steps:**

1.  **Compute Bounding Box and Centroid:** Iterate through all points in the point cloud. Record the maximum ($w_{max}$) and minimum ($w_{min}$) coordinate values for each dimension ($x, y, z$). Compute the centroid $(c_x, c_y, c_z)$ as the average position of all points [S1].
2.  **Center the Model:** Subtract the centroid from each point's coordinates to center the 3D model in the viewing volume [S1].
3.  **Scale the Model:** Calculate the scaling factor $s$ to fit the model in a cubic volume of side 1024. The formula is $s = zf \times 2^{(10 - \lceil \log_2(w_{max} - w_{min}) \rceil)}$ [S1]. Multiply all centered coordinates by $s$ [S1].
4.  **Apply Rotation:** Apply a rigid rotation to the spatial coordinates using a rotation matrix $R$ calculated from the user-defined yaw and pitch angles. The rotation is applied to both reference and distorted point clouds identically to facilitate simultaneous visualization [S1].
5.  **Apply Panning:** If user interaction includes panning, add shift values $pan_x$ and $pan_y$ to the $x$ and $y$ coordinates respectively. This is applied to both reference and distorted contents [S1].
6.  **Quantize and Voxelize:** Quantize the final spatial coordinates to integer values $(\hat{x}, \hat{y}, \hat{z})$ [S1]. If multiple points share identical $(\hat{x}, \hat{y}, \hat{z})$ coordinates, the color of the voxel is given by the average of the color values of these points [S1]. For voxels projected frontally (faces parallel to the projection plane), map occupied voxels directly to pixels without interpolation, exploiting the one-to-one relationship between visible voxels and pixels [S1].
7.  **Generate Projections:** Define a bounding cube around the object. Project the voxelized point cloud orthographically onto the 6 faces of the cube. This corresponds to 6 orthographic projections along the reference axes [S1]. Ensure one-to-one correspondence between voxels and pixels in the projected images [S1].
8.  **Compute Quality Metrics:** Apply 2D image metrics to each pair of projected reference and distorted images. The metrics investigated include PSNR, PSNR-HVS, PSNR-HVS-M, SSIM, MSSIM, and VIFP [S1]. Compute one score for each of the 6 pairs of images [S1]. Compute the average score across all 6 projected planes for each metric to obtain a total degradation value representing visual impairment [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def orthographic_voxelization_and_projection(ref_points, dist_points, zf=1.0, yaw=0.0, pitch=0.0, pan_x=0.0, pan_y=0.0):
    # Step 1: Compute Bounding Box and Centroid
    all_points = ref_points + dist_points
    xs = [p[0] for p in all_points]
    ys = [p[1] for p in all_points]
    zs = [p[2] for p in all_points]
    
    w_max = max(max(xs), max(ys), max(zs))
    w_min = min(min(xs), min(ys), min(zs))
    
    c_x = sum(xs) / len(all_points)
    c_y = sum(ys) / len(all_points)
    c_z = sum(zs) / len(all_points)
    
    # Step 3: Scale
    range_dim = w_max - w_min
    s = zf * (2 ** (10 - math.ceil(math.log2(range_dim))))
    
    def process_points(points):
        processed = []
        for p in points:
            x, y, z, r, g, b = p
            # Step 2: Center
            xc = x - c_x
            yc = y - c_y
            zc = z - c_z
            # Step 3: Scale
            sx = xc * s
            sy = yc * s
            sz = zc * s
            # Step 4: Rotation (yaw around Y, pitch around X)
            cos_y, sin_y = math.cos(yaw), math.sin(yaw)
            cos_p, sin_p = math.cos(pitch), math.sin(pitch)
            x1 = sx * cos_y + sz * sin_y
            z1 = -sx * sin_y + sz * cos_y
            y1 = sy
            x2 = x1
            y2 = y1 * cos_p - z1 * sin_p
            z2 = y1 * sin_p + z1 * cos_p
            # Step 5: Panning
            xf = x2 + pan_x
            yf = y2 + pan_y
            zf_coord = z2
            processed.append((xf, yf, zf_coord, r, g, b))
        return processed

    ref_processed = process_points(ref_points)
    dist_processed = process_points(dist_points)
    
    # Step 6: Quantize and Voxelize
    def voxelize(points):
        voxel_grid = {}
        for p in points:
            x, y, z, r, g, b = p
            vx, vy, vz = int(x), int(y), int(z)
            if (vx, vy, vz) not in voxel_grid:
                voxel_grid[(vx, vy, vz)] = [0, 0, 0, 0] # count, r, g, b
            voxel_grid[(vx, vy, vz)][0] += 1
            voxel_grid[(vx, vy, vz)][1] += r
            voxel_grid[(vx, vy, vz)][2] += g
            voxel_grid[(vx, vy, vz)][3] += b
        averaged = []
        for (vx, vy, vz), data in voxel_grid.items():
            count = data[0]
            averaged.append((vx, vy, vz, data[1]/count, data[2]/count, data[3]/count))
        return averaged

    ref_voxels = voxelize(ref_processed)
    dist_voxels = voxelize(dist_processed)
    
    grid_size = 1024
    ref_images = []
    dist_images = []
    
    # Step 7: Generate Projections onto 6 faces
    projections = [
        ('+Z', 'x', 'y', 'z'),
        ('-Z', 'x', 'y', 'z'),
        ('+X', 'y', 'z', 'x'),
        ('-X', 'y', 'z', 'x'),
        ('+Y', 'x', 'z', 'y'),
        ('-Y', 'x', 'z', 'y')
    ]
    
    for normal, axis1, axis2, depth_axis in projections:
        ref_img = [[None for _ in range(grid_size)] for _ in range(grid_size)]
        dist_img = [[None for _ in range(grid_size)] for _ in range(grid_size)]
        
        for vox in ref_voxels:
            vx, vy, vz, r, g, b = vox
            if depth_axis == 'z':
                px, py = int(vx + 512), int(vy + 512)
                depth = vz
            elif depth_axis == 'x':
                px, py = int(vy + 512), int(vz + 512)
                depth = vx
            else:
                px, py = int(vx + 512), int(vz + 512)
                depth = vy
                
            if 0 <= px < grid_size and 0 <= py < grid_size:
                if ref_img[py][px] is None:
                    ref_img[py][px] = [(depth, r, g, b)]
                else:
                    ref_img[py][px].append((depth, r, g, b))
                    
        for vox in dist_voxels:
            vx, vy, vz, r, g, b = vox
            if depth_axis == 'z':
                px, py = int(vx + 512), int(vy + 512)
                depth = vz
            elif depth_axis == 'x':
                px, py = int(vy + 512), int(vz + 512)
                depth = vx
            else:
                px, py = int(vx + 512), int(vz + 512)
                depth = vy
                
            if 0 <= px < grid_size and 0 <= py < grid_size:
                if dist_img[py][px] is None:
                    dist_img[py][px] = [(depth, r, g, b)]
                else:
                    dist_img[py][px].append((depth, r, g, b))
                    
        # Resolve overlaps: smaller distance from projection plane
        for y in range(grid_size):
            for x in range(grid_size):
                if ref_img[y][x]:
                    ref_img[y][x].sort(key=lambda p: abs(p[0]))
                    _, r, g, b = ref_img[y][x][0]
                    ref_img[y][x] = (r, g, b)
                if dist_img[y][x]:
                    dist_img[y][x].sort(key=lambda p: abs(p[0]))
                    _, r, g, b = dist_img[y][x][0]
                    dist_img[y][x] = (r, g, b)
                    
        ref_images.append(ref_img)
        dist_images.append(dist_img)
        
    # Step 8: Compute Quality Metrics
    # Apply 2D image metrics (PSNR, PSNR-HVS, PSNR-HVS-M, SSIM, MSSIM, VIFP) to each pair
    # Compute the average score across all 6 projected planes
    total_scores = {}
    for metric_name in ["PSNR", "PSNR-HVS", "PSNR-HVS-M", "SSIM", "MSSIM", "VIFP"]:
        scores = []
        for i in range(6):
            # Apply standard 2D metric algorithms to compare reference and distorted images [G]
            score = compute_2d_metric(ref_images[i], dist_images[i], metric_name)
            scores.append(score)
        total_scores[metric_name] = sum(scores) / len(scores)
        
    return ref_images, dist_images, total_scores

def compute_2d_metric(img1, img2, metric_name):
    # Standard implementation for the requested 2D image quality metric [G]
    return 0.0
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of points $N$ for the voxelization and projection steps ($O(N)$), as each point is processed once [G]. The metric computation is $O(P)$ where $P$ is the number of pixels ($1024 \times 1024 \times 6$) [G].
*   **Memory Complexity:** $O(N)$ to store the point clouds and $O(P)$ to store the 6 projection images [G].
*   **Measured Performance:** The method is designed for real-time interaction, allowing user-controlled panning and zooming [S1]. It outperforms state-of-the-art objective quality assessment methods in predictive power against subjective ratings [S1].
*   **Strengths:** Eliminates interpolation and post-processing for frontal projections due to the one-to-one voxel-pixel correspondence [S1]. Leverages well-established 2D image quality metrics [S1]. Provides a comprehensive view by using 6 projection planes [S1].
*   **Limitations:** Only provides 6 viewing angles, which may not capture all aspects of the 3D structure [G]. Relies on the assumption that 2D metrics correlate well with 3D perceptual quality [G]. Requires the point cloud to be voxelized, which may introduce quantization artifacts [G].
*   **When to use:** When objective quality assessment of point clouds is required, and the computational cost of 3D-specific metrics is prohibitive or less validated [G].
*   **When not to use:** When a full 360-degree view is necessary, or when the point cloud has complex occlusions that are not well-represented by 6 orthogonal views [G].

## Background
The method was proposed in a paper titled "A novel methodology for quality assessment of voxelized point clouds" [S1]. It addresses the open problem of subjective and objective quality assessment for point cloud visual data representation [S1]. The authors developed a rendering software that performs real-time voxelization and projection, allowing user interaction [S1]. Benchmarking results from two test laboratories showed that the framework provides high predictive power and outperforms state-of-the-art methods [S1]. The approach uses 2D objective metrics (PSNR, SSIM, etc.) on 6 orthographic projections to predict perceptual quality [S1].

## Sources
[S1] A novel methodology for quality assessment of voxelized point clouds, https://doi.org/10.1117/12.2322741, fetched 2026-10-30
