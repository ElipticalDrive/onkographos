# Axis Threshold Clipping

Also called: Gaussian Axis Clipping

## Overview
Axis Threshold Clipping is a culling technique for 3D Gaussian Splatting that discards Gaussians whose projected screenspace bounding quad exceeds a maximum axis length threshold $\tau_\lambda$ [S1]. It solves the performance bottleneck on mobile hardware where Gaussians with means outside the view frustum but large splat sizes inside the frustum are unnecessarily processed [S1]. It differs from general volume clipping methods like [Clipping Volumes](13345-clipping-volumes.md) by operating on the projected 2D footprint of splats rather than 3D volume primitives, and from [Interactive Box Clipping](17032-interactive-box-clipping.md) by using a single scalar threshold on the quad dimensions rather than arbitrary plane intersections [G].

## How it works
**Inputs:**
- A set of 3D Gaussians, each defined by a mean position $\mu$, covariance matrix $\Sigma$, and other attributes (opacity, color) [G].
- The current camera projection matrix $P$ and view matrix $V$ [G].
- A clipping threshold parameter $\tau_\lambda$ [S1].

**Outputs:**
- A subset of Gaussians eligible for rasterization [G].

**Data Structures:**
- Gaussian attributes: Standard 3DGS representation [G].
- Screenspace Quad: An axis-aligned bounding box (AABB) in pixel space enclosing the projected Gaussian [G].

**Steps:**
1. For each Gaussian $i$ with mean $\mu_i$:
   a. Project the mean $\mu_i$ to screenspace coordinates $p_i$ using the camera projection matrix [G].
   b. Compute the projected covariance matrix $\Sigma'$ in screenspace using the standard 3DGS projection pipeline [G].
   c. Calculate the bounding box of the projected Gaussian in pixels. A common approximation uses $3\sigma$ bounds covering approximately 99.7% of the probability mass [G]. The width $w$ and height $h$ of the axis-aligned quad are derived from the standard deviations of the projected covariance [G].
   d. Determine the maximum axis length $L_{\text{max}} = \max(w, h)$ [S1].
   e. Compare $L_{\text{max}}$ against the threshold $\tau_\lambda$ [S1].
   f. If $L_{\text{max}} > \tau_\lambda$, discard the Gaussian [S1]. Otherwise, include it for rendering [S1].

**Parameters:**
- $\tau_\lambda$: The clipping threshold for the maximum axis of the screenspace quad. Typical value: 40 pixels [S1].

**Edge Cases and Pitfalls:**
- **Large Splats:** The method specifically targets Gaussians with large splat sizes that extend into the view frustum despite their mean being outside, which are often missed by simple frustum culling based on the mean position alone [S1].
- **Precision:** Eigenvalue decomposition must be stable for near-degenerate Gaussians (very thin or very flat) [G].
- **Boundaries:** The threshold $\tau_\lambda$ is a trade-off between performance and visual quality. Values must be chosen carefully to balance culling efficiency with scene coverage [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def axis_threshold_clipping(gaussians, camera, tau_lambda):
    """
    Filter Gaussians based on their projected screenspace quad size.
    
    Args:
        gaussians: List of Gaussian objects with attributes:
                   - mean: (3,) array
                   - cov: (3,3) array (3D covariance)
                   - opacity: scalar
                   - colors: (3,) array
        camera: Camera object with methods:
                - project_point(point): Returns (x, y) in pixel coordinates
                - get_jacobian(point): Returns 2x3 Jacobian matrix J for projection
        tau_lambda: float, maximum allowed axis length in pixels
        
    Returns:
        List of Gaussian objects that pass the clipping test
    """
    valid_gaussians = []
    
    for g in gaussians:
        # 1. Project mean to screenspace
        p = camera.project_point(g.mean)
        
        # 2. Compute Jacobian at the mean position
        J = camera.get_jacobian(g.mean)
        
        # 3. Transform covariance to screenspace: Sigma' = J * Sigma * J^T
        sigma_3d = g.cov
        sigma_screen = J @ sigma_3d @ J.T
        
        # 4. Extract 2D covariance from the projected 3D covariance
        # The projection maps 3D to 2D. We take the top-left 2x2 block.
        sigma_2d = sigma_screen[:2, :2]
        
        # 5. Compute eigenvalues of the 2D covariance matrix
        # For a 2x2 symmetric matrix [[a, b], [b, c]], eigenvalues are:
        # lambda = ((a+c) +/- sqrt((a-c)^2 + 4b^2)) / 2
        a, b, c = sigma_2d[0, 0], sigma_2d[0, 1], sigma_2d[1, 1]
        trace = a + c
        det = a * c - b * b
        discriminant = max(0, trace**2 - 4 * det)
        sqrt_disc = discriminant ** 0.5
        lambda1 = (trace + sqrt_disc) / 2
        lambda2 = (trace - sqrt_disc) / 2
        
        # Eigenvalues should be real and non-negative for a valid covariance
        # Take the square root to get standard deviations
        std_devs = [max(0, lambda1) ** 0.5, max(0, lambda2) ** 0.5]
        
        # 6. Calculate bounding box dimensions using 3-sigma rule
        width_px = 2 * 3 * std_devs[0]
        height_px = 2 * 3 * std_devs[1]
        
        # 7. Determine maximum axis
        max_axis = max(width_px, height_px)
        
        # 8. Compare against threshold
        if max_axis <= tau_lambda:
            valid_gaussians.append(g)
            
    return valid_gaussians
```

## Subtopics

### Automatic Axis Aligned Cutting Tool
A clipping tool that divides the volume into eight octants and hides those located between the viewpoint and the Region of Interest (ROI) to allow fast and intuitive data observation [S2]. It differs from standard plane clipping by implicitly determining cut planes based on the viewpoint's position relative to a user-defined origin, ensuring the origin remains visible [S2]. It is chosen when medical experts need to quickly explore anatomical structures without manually adjusting multiple clipping planes [S2].

**Definition:**
- Divides the volume into eight octants and hides octants between the viewpoint and ROI [S2].
- Uses a sphere with 26 sectors to discard volume parts where the viewpoint is located, keeping the origin visible [S2].

**Steps:**
1. Divide the volume into eight octants with an origin set by the user [S2].
2. Identify octants located between the viewpoint and the ROI [S2].
3. Hide the identified octants [S2].
4. Define a sphere with 26 sectors around the user-set origin. Sectors consist of 6 cases for cutting a half, 12 for cutting a quarter, and 8 for cutting an eighth [S2].
5. Determine the sector containing the viewpoint. Discard octants that occlude the origin based on the sector: 4 octants if in a half-cut sector, 2 if in a quarter, 1 if in an eighth [S2].
6. In a GLSL shader, move the mask volume texture coordinates onto the octants to be hidden. Discard all voxels whose mask value is zero [S2].

**Layout:**
- Mask volume: Same physical size as original volume, but with 10x larger voxel size and 1/10th image resolution. Values are 0 (discard) or non-zero (keep) [S2].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(N)$ where $N$ is the number of Gaussians, as each Gaussian requires projection and eigenvalue decomposition [G].
- Memory: $O(1)$ additional memory per Gaussian for the projection calculation [G].

**Measured Performance:**
- On mobile VR (Quest3), using $\tau_\lambda = 40$ results in 19 FPS, compared to 6 FPS without the threshold, for the Bike scene with 790k splats [S1].

**Scaling:**
- Performance gain increases with the number of Gaussians and the proportion of large splats outside the frustum [S1].

**Strengths and Limitations:**
- Strengths: Significantly improves rendering performance on mobile hardware by skipping expensive rasterization of large, distant Gaussians [S1].
- Limitations: The method is specific to Gaussian Splatting and not applicable to traditional ray-marched volume rendering [G].

**When to use it:**
- Use when rendering 3D Gaussian Splatting on mobile or low-power hardware where performance is critical [S1].
- Use when the scene contains many Gaussians with large splat sizes that are outside the view frustum but contribute to the background [S1].

**When not to use it:**
- Do not use when visual fidelity is paramount and performance is not a constraint, as it may clip valid Gaussians [G].
- Do not use for traditional volume rendering methods that do not use Gaussian splats [G].

## Background
Originating from research on Gaussian Splatting in VR, Axis Threshold Clipping was introduced to address the high computational cost of rendering large numbers of Gaussians on mobile devices [S1]. The method leverages the fact that Gaussians with means outside the view frustum but large splat sizes inside the frustum are often processed unnecessarily by standard frustum culling [S1]. The technique was tested on the Quest3 mobile VR headset [S1].

## Sources
[S1] Shape-Shifting Splats: Realtime Context Translation for Gaussian Splatting in VR, https://doi.org/10.1109/vr67842.2026.00046, fetched 2026-11-01
[S2] High-Quality Multimodal Volume Visualization of Intracerebral Pathological Tissue, https://doi.org/10.2312/vcbm/vcbm08/167-176, fetched 2026-10-26
