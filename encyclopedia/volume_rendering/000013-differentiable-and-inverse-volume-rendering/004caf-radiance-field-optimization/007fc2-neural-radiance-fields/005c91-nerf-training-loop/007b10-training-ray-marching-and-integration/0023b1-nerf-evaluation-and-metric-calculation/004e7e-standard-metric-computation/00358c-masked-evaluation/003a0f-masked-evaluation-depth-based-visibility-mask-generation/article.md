# Masked Evaluation (Depth-based Visibility Mask Generation)

Also called: Depth reprojection masking, Invisible Mask Computation, Invisible Region Detection via Depth Warping

## Overview
This method generates a binary visibility mask to identify pixels in a reference view that are occluded (invisible) when viewed from a new camera pose [S1]. It identifies invisible regions to guide subsequent inpainting processes [S1]. It differs from sibling methods like [View-Consistency Metric](15720-view-consistency-metric-e-warp.md) by explicitly using depth warping errors to detect occlusion rather than relying solely on photometric color differences or optical flow consistency [S1, G].

## How it works
**Inputs:**
- A reference view with RGB image $I_{rgb}$ and depth map $I_d$ [S1].
- A new (source) view with RGB image $I'_{rgb}$ and depth map $I'_d$ [S1].
- Camera intrinsics and extrinsics for both views [G].
- A trained NeRF or depth estimation model to provide initial depth values if not given directly [G].

**Outputs:**
- A final binary mask $m$ of the same spatial dimensions as the reference view, where $m_{ij}=1$ indicates an invisible (occluded) pixel and $m_{ij}=0$ indicates a visible pixel [S1].
- Masked RGB image $\bar{I}_{rgb}$ and masked depth map $\bar{I}_d$ for subsequent processing (e.g., inpainting) [S1].

**Data Structures:**
- $I_d, I'_d$: 2D arrays of floating-point depth values.
- $m, m'$: 2D binary arrays (uint8 or bool).
- $v_{ij}$: Depth value at pixel $(i,j)$ in the reference view.
- $v'_{ij}$: Warped depth value at pixel $(i,j)$ from the new view.

**Steps:**
1. **Depth Warping:** For each pixel $(i,j)$ in the reference view, project the corresponding 3D point from the new view's depth map $I'_d$ into the reference view's coordinate system using the relative camera pose [G]. Let the resulting depth value be $v'_{ij}$ [S1].
2. **Per-View Invisible Mask Generation:** Compute the intermediate mask $m'$ for the current new view using the indicator function:
   $$ m'_{ij} = \mathbb{I}(v'_{ij} - v_{ij} > \varepsilon) $$
   where $\mathbb{I}(\cdot)$ is the indicator function (1 if true, 0 otherwise) [S1]. If the warped depth $v'_{ij}$ is larger than the reference depth $v_{ij}$, the point is considered occluded in the reference view because the surface seen in the new view is behind the surface seen in the reference view [S1].
3. **Final Mask Aggregation:** The final mask $m$ is computed by performing a logical AND operation across the masks $m'$ generated from the compared views [S1]. A pixel is marked invisible only if it is occluded in all compared views [S1].
4. **Masking Inputs:** Apply the final mask to the reference RGB and depth images:
   $$ \bar{I}_{rgb} = I_{rgb} \otimes (1 - m) $$
   $$ \bar{I}_d = I_d \otimes (1 - m) $$
   where $\otimes$ denotes element-wise multiplication [S1].

**Parameters:**
- $\varepsilon$: A small positive threshold value to allow for minor warping errors or depth estimation noise [S1]. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Precision:** Depth values must be consistent in units and coordinate systems [G]. Misalignment in camera poses will cause false occlusions [G].
- **Degenerate Input:** If $I_d$ or $I'_d$ contains invalid values (e.g., infinity or zero), they must be handled or filtered out before warping [G].
- **Boundary Conditions:** Pixels at the image border may not have valid correspondences in the new view [G]. These should be treated as invisible or masked out [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_visibility_mask(ref_depth, new_depth, ref_K, new_K, ref_pose, new_pose, epsilon):
    """
    Generates an invisible mask for a reference view based on depth warping from a new view.
    [G] Assumes standard pinhole camera model and 4x4 pose matrices.
    """
    height, width = len(ref_depth), len(ref_depth[0])
    mask = [[0] * width for _ in range(height)]
    
    # Standard 4x4 matrix inversion [G]
    def invert_4x4(M):
        inv = [[0.0]*4 for _ in range(4)]
        inv[0][0] = M[1][1]*M[2][2]*M[3][3] - M[1][1]*M[2][3]*M[3][2] - M[1][2]*M[2][1]*M[3][3] + M[1][2]*M[2][3]*M[3][1] + M[1][3]*M[2][1]*M[3][2] - M[1][3]*M[2][2]*M[3][1]
        inv[0][1] = -M[0][1]*M[2][2]*M[3][3] + M[0][1]*M[2][3]*M[3][2] + M[0][2]*M[2][1]*M[3][3] - M[0][2]*M[2][3]*M[3][1] - M[0][3]*M[2][1]*M[3][2] + M[0][3]*M[2][2]*M[3][1]
        inv[0][2] = M[0][1]*M[1][2]*M[3][3] - M[0][1]*M[1][3]*M[3][2] - M[0][2]*M[1][1]*M[3][3] + M[0][2]*M[1][3]*M[3][1] + M[0][3]*M[1][1]*M[3][2] - M[0][3]*M[1][2]*M[3][1]
        inv[0][3] = -M[0][1]*M[1][2]*M[2][3] + M[0][1]*M[1][3]*M[2][2] + M[0][2]*M[1][1]*M[2][3] - M[0][2]*M[1][3]*M[2][1] - M[0][3]*M[1][1]*M[2][2] + M[0][3]*M[1][2]*M[2][1]
        inv[1][0] = -M[1][0]*M[2][2]*M[3][3] + M[1][0]*M[2][3]*M[3][2] + M[1][2]*M[2][0]*M[3][3] - M[1][2]*M[2][3]*M[3][0] - M[1][3]*M[2][0]*M[3][2] + M[1][3]*M[2][2]*M[3][0]
        inv[1][1] = M[0][0]*M[2][2]*M[3][3] - M[0][0]*M[2][3]*M[3][2] - M[0][2]*M[2][0]*M[3][3] + M[0][2]*M[2][3]*M[3][0] + M[0][3]*M[2][0]*M[3][2] - M[0][3]*M[2][2]*M[3][0]
        inv[1][2] = -M[0][0]*M[1][2]*M[3][3] + M[0][0]*M[1][3]*M[3][2] + M[0][2]*M[1][0]*M[3][3] - M[0][2]*M[1][3]*M[3][0] - M[0][3]*M[1][0]*M[3][2] + M[0][3]*M[1][2]*M[3][0]
        inv[1][3] = M[0][0]*M[1][2]*M[2][3] - M[0][0]*M[1][3]*M[2][2] - M[0][2]*M[1][0]*M[2][3] + M[0][2]*M[1][3]*M[2][0] + M[0][3]*M[1][0]*M[2][2] - M[0][3]*M[1][2]*M[2][0]
        inv[2][0] = M[1][0]*M[2][2]*M[3][3] - M[1][0]*M[2][3]*M[3][2] - M[1][2]*M[2][0]*M[3][3] + M[1][2]*M[2][3]*M[3][0] + M[1][3]*M[2][0]*M[3][2] - M[1][3]*M[2][2]*M[3][0]
        inv[2][1] = -M[0][0]*M[2][2]*M[3][3] + M[0][0]*M[2][3]*M[3][2] + M[0][2]*M[2][0]*M[3][3] - M[0][2]*M[2][3]*M[3][0] - M[0][3]*M[2][0]*M[3][2] + M[0][3]*M[2][2]*M[3][0]
        inv[2][2] = M[0][0]*M[1][2]*M[3][3] - M[0][0]*M[1][3]*M[3][2] - M[0][2]*M[1][0]*M[3][3] + M[0][2]*M[1][3]*M[3][0] + M[0][3]*M[1][0]*M[3][2] - M[0][3]*M[1][2]*M[3][0]
        inv[2][3] = -M[0][0]*M[1][2]*M[2][3] + M[0][0]*M[1][3]*M[2][2] + M[0][2]*M[1][0]*M[2][3] - M[0][2]*M[1][3]*M[2][0] - M[0][3]*M[1][0]*M[2][2] + M[0][3]*M[1][2]*M[2][0]
        inv[3][0] = -M[1][0]*M[2][1]*M[3][3] + M[1][0]*M[2][3]*M[3][1] + M[1][1]*M[2][0]*M[3][3] - M[1][1]*M[2][3]*M[3][0] - M[1][3]*M[2][0]*M[3][1] + M[1][3]*M[2][1]*M[3][0]
        inv[3][1] = M[0][0]*M[2][1]*M[3][3] - M[0][0]*M[2][3]*M[3][1] - M[0][1]*M[2][0]*M[3][3] + M[0][1]*M[2][3]*M[3][0] + M[0][3]*M[2][0]*M[3][1] - M[0][3]*M[2][1]*M[3][0]
        inv[3][2] = -M[0][0]*M[1][1]*M[3][3] + M[0][0]*M[1][3]*M[3][1] + M[0][1]*M[1][0]*M[3][3] - M[0][1]*M[1][3]*M[3][0] - M[0][3]*M[1][0]*M[3][1] + M[0][3]*M[1][1]*M[3][0]
        inv[3][3] = M[0][0]*M[1][1]*M[2][3] - M[0][0]*M[1][3]*M[2][1] - M[0][1]*M[1][0]*M[2][3] + M[0][1]*M[1][3]*M[2][0] + M[0][3]*M[1][0]*M[2][1] - M[0][3]*M[1][1]*M[2][0]
        return inv

    K_ref_inv = invert_4x4(ref_K) # Assuming 4x4 for consistency, or 3x3 if last row is [0,0,0,1]
    rel_pose = multiply_matrix_4x4(new_pose, invert_4x4(ref_pose))
    R = rel_pose[:3, :3]
    t = rel_pose[:3, 3]
    
    for y in range(height):
        for x in range(width):
            z_ref = ref_depth[y][x]
            if z_ref <= 0 or z_ref == float('inf'):
                mask[y][x] = 1
                continue
                
            cam_x = K_ref_inv[0][0]*x + K_ref_inv[0][1]*y + K_ref_inv[0][2]
            cam_y = K_ref_inv[1][0]*x + K_ref_inv[1][1]*y + K_ref_inv[1][2]
            cam_z = K_ref_inv[2][0]*x + K_ref_inv[2][1]*y + K_ref_inv[2][2]
            
            X = cam_x * z_ref
            Y = cam_y * z_ref
            Z = cam_z * z_ref
            
            X_new = R[0][0]*X + R[0][1]*Y + R[0][2]*Z + t[0]
            Y_new = R[1][0]*X + R[1][1]*Y + R[1][2]*Z + t[1]
            Z_new = R[2][0]*X + R[2][1]*Y + R[2][2]*Z + t[2]
            
            u_new_hom = new_K[0][0]*X_new + new_K[0][1]*Y_new + new_K[0][2]*Z_new
            v_new_hom = new_K[1][0]*X_new + new_K[1][1]*Y_new + new_K[1][2]*Z_new
            w_new = new_K[2][0]*X_new + new_K[2][1]*Y_new + new_K[2][2]*Z_new
            
            if w_new <= 0:
                mask[y][x] = 1
                continue
                
            u_new = u_new_hom / w_new
            v_new = v_new_hom / w_new
            
            u0, v0 = int(u_new), int(v_new)
            u1, v1 = min(u0 + 1, width - 1), min(v0 + 1, height - 1)
            
            if u0 < 0 or u0 >= width or v0 < 0 or v0 >= height:
                mask[y][x] = 1
                continue
                
            du = u_new - u0
            dv = v_new - v0
            
            d00 = new_depth[v0][u0]
            d01 = new_depth[v0][u1]
            d10 = new_depth[v1][u0]
            d11 = new_depth[v1][u1]
            
            d0 = d00 * (1 - du) + d01 * du
            d1 = d10 * (1 - du) + d11 * du
            v_prime = d0 * (1 - dv) + d1 * dv
            
            if v_prime <= 0 or v_prime == float('inf'):
                mask[y][x] = 1
                continue
            
            if v_prime - z_ref > epsilon:
                mask[y][x] = 1
            else:
                mask[y][x] = 0
                    
    return mask

def multiply_matrix_4x4(A, B):
    C = [[0.0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                C[i][j] += A[i][k] * B[k][j]
    return C
```

## Subtopics

### [Occlusion-Aware Masking](8889-occlusion-aware-masking.md)
Generates a consistency mask $M_l$ to identify pixels with geometric inconsistencies during feature-level regularization. It distinguishes itself by explicitly comparing rendered depth maps between views to detect warping errors, rather than relying solely on photometric color differences or optical flow consistency.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of pixels in the reference view and the number of new views used for comparison [G]. Depth warping and interpolation are the dominant operations [G].
- **Memory Complexity:** Linear with respect to the number of pixels, storing depth maps and masks [G].
- **Strengths:** Explicitly handles occlusions by leveraging geometric consistency [S1]. Effective for identifying regions that lack multi-view support [S1].
- **Limitations:** Relies on accurate depth estimation or rendering [G]. Sensitive to camera pose errors and depth noise [G]. Does not account for textureless regions where depth estimation might be unreliable [G].
- **When to Use:** When inpainting or regularizing radiance fields in regions that are occluded in some views but visible in others [S1].
- **When Not to Use:** When depth information is unavailable or highly unreliable [G]. When computational resources are extremely limited and a simpler photometric consistency check suffices [G].

## Background
The method originates from the PERF (Panoramic Neural Radiance Field) paper, which addresses the challenge of completing large-size occlusions in complex 3D panoramic scenes using collaborative RGBD inpainting [S1]. It was developed to overcome the limitations of adversarial learning and high-level semantic constraints, which fail to fill large invisible regions effectively [S1].

## Sources
[S1] PERF: Panoramic Neural Radiance Field From a Single Panorama, https://doi.org/10.1109/tpami.2024.3387307, fetched 2026-10-26
