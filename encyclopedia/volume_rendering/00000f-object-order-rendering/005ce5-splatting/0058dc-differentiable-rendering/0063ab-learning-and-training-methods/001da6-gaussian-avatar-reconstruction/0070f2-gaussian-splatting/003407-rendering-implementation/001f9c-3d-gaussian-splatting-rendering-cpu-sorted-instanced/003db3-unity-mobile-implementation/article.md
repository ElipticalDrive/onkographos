# Unity Mobile Implementation

Also called: SplattingAvatar Unity Renderer

## Overview
This method implements the rendering phase of Gaussian Avatar Reconstruction within the Unity engine, optimized for mobile devices [S1, unofficial]. It solves the problem of real-time, high-fidelity rendering of dynamic 3D Gaussian Splatting avatars by relying on a warped mesh for rigging and standard alpha blending for compositing [S1, unofficial]. It sets itself apart from its siblings by prioritizing maximum compatibility with Unity's standard rendering pipeline and mobile performance constraints, using a simple front-to-back sorting and quad-based rasterization rather than tiled or sort-free GPU-native approaches [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of 3D Gaussians defined by position, covariance, color, and opacity; a rigged mesh (FBX) defining the avatar's pose; camera parameters [S1, unofficial].
- **Outputs:** A rendered 2D image with an alpha channel [S1, unofficial].

**Data Structures:**
- **Gaussian Data:** Stored in a `.ply` file [S1, unofficial]. Contains attributes for each Gaussian: position ($\mathbf{x}$), 3D covariance matrix ($\Sigma$), spherical harmonics coefficients (for color), and opacity ($\alpha$) [S1, unofficial].
- **Embedding Data:** Stored in a `.json` file [S1, unofficial]. Describes the mapping between static anchor features and dynamic Gaussian attributes [S1, unofficial].
- **Mesh Data:** Stored in an `.fbx` file [S1, unofficial]. Contains the rigged mesh topology and bone hierarchy [S1, unofficial]. Triangle order must be maintained for correct rendering [S1, unofficial].

**Steps:**
1. **Export and Import:** Export the canonical mesh as `.obj` to Mixamo for autorigging [S1, unofficial]. Export one `.ply` file of the Gaussians, one `.json` file describing the embedding, and the rigged `.fbx` file to Unity [S1, unofficial]. The `.fbx` file can be rigged by other software if triangle order is preserved [S1, unofficial].
2. **Pose and Projection:** Apply bone transformations from the rigged mesh to the Gaussian positions to obtain world-space positions [S1, unofficial]. Project the 3D Gaussians into camera space [S1, unofficial]. Calculate the 2D covariance matrix $\Sigma'$ in screen space for each Gaussian based on the camera projection and the 3D covariance [S1, unofficial].
3. **Sorting:** Sort all Gaussians by their z-axis coordinate in camera coordinates from near to far [S1, unofficial]. This sorting is performed in Unity's compute shaders on the GPU [S1, unofficial].
4. **Rasterization:** For each visible Gaussian, draw one front-parallel quad primitive centered at its projected position [S1, unofficial]. The quad's size and shape are determined by the 2D covariance $\Sigma'$ [S1, unofficial]. This one-primitive-one-Gaussian strategy ensures proper occlusion handling with other regular scene objects [S1, unofficial].
5. **Fragment Shader:** For each pixel covered by a quad, compute the color and alpha [S1, unofficial]. Emit color with alpha pre-multiplication [S1, unofficial]. Set the blend function to `(ONE, ONE_MINUS_SRC_ALPHA)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_gaussian_avatar(gaussians, camera_matrix, mesh_bone_transforms):
    projected = []
    for g in gaussians:
        # Apply bone transformation to position
        world_pos = mesh_bone_transforms @ g.position
        # Project to camera space
        cam_pos = camera_matrix @ world_pos
        # Calculate 2D covariance in screen space
        # Compute projection Jacobian J from camera_matrix
        # cov_2d = J @ g.cov_3d @ J.T
        projected.append({
            'pos': cam_pos,
            'cov_2d': cov_2d,
            'color': g.color,
            'alpha': g.alpha
        })

    # Sort by depth (z-axis in camera coordinates, near to far)
    projected.sort(key=lambda g: g['pos'].z)

    # Render
    for g in projected:
        # Draw one front-parallel quad primitive centered at g.pos
        # Quad bounds derived from eigenvalues of g.cov_2d
        render_quad(g.pos, g.cov_2d, g.color, g.alpha)

def render_quad(center, cov_2d, color, alpha):
    # Fragment shader simulation
    inv_cov = np.linalg.inv(cov_2d)
    for pixel in quad_bounds(center, cov_2d):
        diff = pixel - center
        dist_sq = diff.T @ inv_cov @ diff
        frag_alpha = np.exp(-0.5 * dist_sq) * alpha
        frag_color = color * frag_alpha
        # Blend with (ONE, ONE_MINUS_SRC_ALPHA)
        blend(frag_color, frag_alpha)
```

**Edge Cases and Pitfalls:**
- **Triangle Order:** If the `.fbx` file is rigged by external software, the triangle order must be maintained to ensure correct rendering [S1, unofficial].
- **Occlusion:** The one-primitive-one-Gaussian strategy is critical for handling occlusion with other scene objects [S1, unofficial].
- **Mobile Performance:** On mobile devices, sorting and drawing overhead can be significant; the method achieves steady 30 FPS on an iPhone 13 [S1, unofficial].

## Subtopics

### [Unity Sentis Implementation for Gaussian Splats](10691-unity-sentis-implementation-for-gaussian-splats.md)
This method implements the rendering phase of Gaussian Avatar Reconstruction by leveraging the Unity Sentis framework to execute Multi-Layer Perceptrons (MLPs) as custom compute shaders on the GPU. It solves the problem of dynamically predicting 3D Gaussian attributes (position, scale, rotation, opacity, and spherical harmonics) from static anchor features and a time-varying context encoding $\Psi(x)$ without CPU-GPU synchronization bottlenecks. Unlike static splatting, this approach allows for real-time appearance changes by invoking the MLP with different encodings, while maintaining a fixed memory footprint since the number of predicted Gaussians remains constant.

## Operating characteristics
- **Performance:** Over 300 FPS on a modern GPU; steady 30 FPS on an iPhone 13 [S1, unofficial].
- **Strengths:** High compatibility with Unity's standard pipeline; proper occlusion handling with other objects; good rendering quality for head avatars, especially in eye and hair regions [S1, unofficial].
- **Limitations:** Sorting is performed on the GPU via compute shaders rather than the CPU, but mobile performance is lower than on modern desktop GPUs [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial].

## Background
The method is part of the SplattingAvatar project, which focuses on Gaussian Avatar Reconstruction [S1, unofficial]. It was developed to provide a practical implementation for mobile devices, leveraging Unity's capabilities and compute shaders [S1, unofficial]. The approach builds on general 3D Gaussian Splatting rendering principles but adapts them for the constraints and features of the Unity engine and mobile hardware [S1, unofficial].

## Sources
[S1] SplattingAvatar, https://arxiv.org/abs/2403.05087, fetched 2026-10-27 (unofficial)
