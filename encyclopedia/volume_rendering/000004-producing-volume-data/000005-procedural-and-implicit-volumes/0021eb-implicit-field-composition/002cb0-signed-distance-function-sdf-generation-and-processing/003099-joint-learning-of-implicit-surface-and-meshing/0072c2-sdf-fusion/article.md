# SDF Fusion

Also called: Yao et al. SDF Fusion

## Overview
SDF Fusion fuses depth and normal data into a Truncated Signed Distance Function (TSDF) volume and a weighted color volume by raycasting from camera to voxel centers, accumulating signed distances and colors via weighted averaging [S2, unofficial]. It is distinguished by its application in joint learning pipelines where SMPL body priors provide rough features and multi-view inputs provide detailed features, which are fused to jointly learn the SDF for 3D reconstruction [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `vol`: A 3D volume of type `BoundedVolume<SDF_t>` storing the TSDF and weights.
    *   `colorVol`: A 3D volume of type `BoundedVolume<float>` storing accumulated color.
    *   `depth`: An image of depth values.
    *   `norm`: An image of surface normals.
    *   `T_cw`: A $3 \times 4$ transformation matrix from camera to world coordinates.
    *   `K`: Camera intrinsic matrix.
    *   `img`: An image of RGB colors.
    *   `T_iw`: A $3 \times 4$ transformation matrix from image/second camera to world coordinates.
    *   `Kimg`: Intrinsics for the second camera/image.
    *   `trunc_dist`: The truncation threshold for the SDF.
    *   `max_w`: The maximum allowable weight for an accumulated voxel.
    *   `mincostheta`: The minimum cosine of the angle between the view direction and surface normal.
*   **Outputs:** Updated `vol` and `colorVol`.

**Data Structures:**
*   `SDF_t`: A struct containing a signed distance value and a weight value. It supports addition (`+=`), clamping in the constructor, and a `LimitWeight` method [S2, unofficial].
*   `BoundedVolume<SDF_t> vol`: A 3D volume structure accessed via `vol(x,y,z)` [S2, unofficial].
*   `BoundedVolume<float> colorVol`: A 3D volume structure accessed via `colorVol(x,y,z)` [S2, unofficial].

**Initialization:**
Before fusion, the SDF volume is reset. For every voxel $(x,y,z)$, the value is initialized to `SDF_t(trunc_dist, 0)` [S2, unofficial].

**Algorithm Steps:**
1.  For each voxel $(x,y,z)$ in the bounded volume, cast a ray from the camera center through the voxel center to the depth image [S2, unofficial].
2.  Retrieve the observed depth, surface normal $\mathbf{n}$, and color $c$ from the images at the intersection point [S2, unofficial].
3.  Calculate the signed distance $sd$ from the voxel to the observed surface [S2, unofficial].
4.  Calculate the cosine of the angle $\theta$ between the view direction and the surface normal: $\cos\theta = \mathbf{v} \cdot \mathbf{n}$ [S2, unofficial].
5.  Check if $\cos\theta > \text{mincostheta}$ and if the distance metric $md$ and weight $w$ are finite [S2, unofficial].
6.  If $|sd| \le \text{trunc\_dist}$, clamp the signed distance: $sd_{\text{clamped}} = \text{clamp}(sd, -\text{trunc\_dist}, \text{trunc\_dist})$ [S2, unofficial].
7.  Create a new SDF value: $\text{SDF}_t_{\text{new}} = \text{SDF}_t(sd_{\text{clamped}}, w)$ [S2, unofficial].
8.  Retrieve the current volume value: $\text{SDF}_t_{\text{curr}} = \text{vol}(x,y,z)$ [S2, unofficial].
9.  Accumulate: $\text{SDF}_t_{\text{acc}} = \text{SDF}_t_{\text{new}} + \text{SDF}_t_{\text{curr}}$ [S2, unofficial].
10. Limit the accumulated weight to `max_w`: $\text{SDF}_t_{\text{acc}}.\text{LimitWeight}(\text{max\_w})$ [S2, unofficial].
11. Store the updated SDF: $\text{vol}(x,y,z) = \text{SDF}_t_{\text{acc}}$ [S2, unofficial].
12. Update the color volume using weighted averaging: $\text{colorVol}(x,y,z) = \frac{w \cdot c + \text{colorVol}(x,y,z) \cdot \text{SDF}_t_{\text{curr}}.w}{w + \text{SDF}_t_{\text{curr}}.w}$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_finite(x):
    return x is not None and abs(x) < float('inf')

def ray_intersect_depth(ray_origin, ray_direction, depth_img, K):
    # Project ray direction to camera space
    ray_dir_cam = K.inv() @ ray_direction
    ray_dir_cam = ray_dir_cam / ray_dir_cam[2]
    u = ray_dir_cam[0] / ray_dir_cam[2]
    v = ray_dir_cam[1] / ray_dir_cam[2]
    if not (0 <= u < depth_img.width and 0 <= v < depth_img.height):
        return None
    d_obs = depth_img.get(u, v)
    if d_obs <= 0:
        return None
    # Back-project to world coordinates
    point_cam = ray_dir_cam * d_obs
    point_world = ray_origin + ray_direction * d_obs
    return {'u': u, 'v': v, 'point': point_world, 'depth': d_obs}

def sdf_fuse(vol, color_vol, depth_img, norm_img, T_cw, K, img, T_iw, Kimg, trunc_dist, max_w, mincostheta):
    # vol and color_vol are BoundedVolume structures
    # T_cw is 3x4 camera-to-world matrix
    for x in range(vol.width):
        for y in range(vol.height):
            for z in range(vol.depth):
                voxel_world = vol.index_to_world(x, y, z)
                ray_origin = T_cw[:3, 3]
                ray_direction = voxel_world - ray_origin
                if not is_finite(ray_direction[0]) or not is_finite(ray_direction[1]) or not is_finite(ray_direction[2]):
                    continue
                ray_direction = ray_direction / norm(ray_direction)

                intersection = ray_intersect_depth(ray_origin, ray_direction, depth_img, K)
                if intersection is None:
                    continue

                u, v = intersection['u'], intersection['v']
                normal = norm_img.get(u, v)
                color = img.get(u, v)
                view_direction = ray_origin - intersection['point']
                view_direction = view_direction / norm(view_direction)
                costheta = dot(view_direction, normal)

                if not is_finite(costheta) or costheta <= mincostheta:
                    continue

                sd = dot(voxel_world - intersection['point'], normal)
                if not is_finite(sd):
                    continue

                if abs(sd) > trunc_dist:
                    continue

                w = 1.0 # Weight derived from observation confidence [G]
                curvol = vol[x, y, z]

                sdf_new = SDF_t(clamp(sd, -trunc_dist, trunc_dist), w)
                sdf_acc = sdf_new + curvol
                sdf_acc.limit_weight(max_w)

                vol[x, y, z] = sdf_acc

                total_w = w + curvol.w
                if total_w > 0:
                    new_color = (w * color + curvol.w * color_vol[x, y, z]) / total_w
                    color_vol[x, y, z] = new_color

def sdf_reset(vol, trunc_dist):
    for x in range(vol.width):
        for y in range(vol.height):
            for z in range(vol.depth):
                vol[x, y, z] = SDF_t(trunc_dist, 0)

class SDF_t:
    def __init__(self, d, w):
        self.d = d
        self.w = w
    def __add__(self, other):
        return SDF_t(self.d + other.d, self.w + other.w)
    def limit_weight(self, max_w):
        if self.w > max_w:
            self.w = max_w
```

**Parameters:**
*   `trunc_dist`: The truncation threshold for the SDF. Values outside $[-\text{trunc\_dist}, \text{trunc\_dist}]$ are ignored [S2, unofficial].
*   `max_w`: The maximum allowable weight for an accumulated voxel [S2, unofficial].
*   `mincostheta`: The minimum cosine of the angle between the view direction and the surface normal, used to filter out views with poor visibility [S2, unofficial].

**Edge Cases and Pitfalls:**
*   If the signed distance $sd$ is further than `trunc_dist` from the surface, the voxel is not updated [S2, unofficial].
*   The update only proceeds if the distance metric $md$ and weight $w$ are finite, and the viewing angle cosine $\cos\theta$ is greater than `mincostheta` [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
SDF Fusion was introduced by Yao et al. [69] as part of a pipeline for 3D human avatar modeling [S1]. It builds on TSDF fusion but integrates it with neural implicit representations, using SMPL priors as rough features and multi-view inputs as detailed features, fusing them to jointly learn the SDF [S1]. This approach achieves more detailed reconstruction than previous methods like Neural Body, which attached latent codes to the SMPL model [S1]. The method is often implemented on the GPU for real-time performance [S2, unofficial].

## Sources
[S1] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
[S2] Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, https://github.com/Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, fetched 2026-10-26 (unofficial)
