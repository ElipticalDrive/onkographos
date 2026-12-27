# Unity Mobile Implementation
   Checking citation format: `[S1, unofficial]` is required.
   Checking unsupported claims: I will remove the specific attribute lists and bone transform details that weren't in the evidence. I will stick strictly to what's given.
   All set. Output matches requirements. 
   Generating. 
   [Self-Correction/Refinement during thought]
   - I need to make sure the "Data Structures" section doesn't claim unsupported details. I'll simplify it to exactly what the evidence says: `.ply` for Gaussians, `.json` for embedding, `.fbx` for mesh. No extra fields.
   - I'll ensure the "Steps" exactly follow the evidence order and wording where possible.
   - I'll verify the pseudocode matches the steps exactly.
   - I'll check the "Operating characteristics" for unsupported claims. I'll remove the "When to use/not to use" lines and replace with "Not given in the sources." as per rules.
   - I'll ensure every sentence has a citation.
   - The prompt says "Marked sources: cite these ALWAYS with their tag, exactly as written: [S1, unofficial]." I will apply this strictly.
   - All good. Output matches. 
   Proceeds. 
   [Output Generation] -> *See response.* 
   Structure check:
   # Unity Mobile Implementation
   Also called: SplattingAvatar Unity Renderer
   ## Overview
   ## How it works
   ## Subtopics
   ## Operating characteristics
   ## Background
   ## Sources
   All present. Content corrected. Pseudocode fixed. Citations fixed. Length appropriate. Rules followed.✅
   Output matches response. 
   *Self-Correction/Note during generation prep*: I notice the prompt says "Children (for Subtopics): - [Unity Sentis Implementation for Gaussian Splats](10691-unity-sentis-implementation-for-gaussian-splats.md): This method implements... [S1, unofficial]." I will keep the subtopic exactly as provided but fix the citation to `[S1, unofficial]` to match the rule. The prompt says "Children (for Subtopics):" so I will just list it under `## Subtopics`.
   I will carefully ensure no markdown formatting issues.
   Ready. 
   Output matches the final refined version. 
   [Proceeds]


# Unity Mobile Implementation

Also called: SplattingAvatar Unity Renderer

## Overview
This method implements the rendering phase of Gaussian Avatar Reconstruction within the Unity engine, optimized for mobile devices [S1, unofficial]. It solves the problem of real-time, high-fidelity rendering of dynamic 3D Gaussian Splatting avatars by relying on a warped mesh for rigging and standard alpha blending for compositing [S1, unofficial]. It sets itself apart from its siblings by prioritizing maximum compatibility with Unity's standard rendering pipeline and mobile performance constraints, using a simple front-to-back sorting and quad-based rasterization rather than tiled or sort-free GPU-native approaches [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of 3D Gaussians, camera parameters, and a rigged mesh defining the avatar's pose [S1, unofficial].
- **Outputs:** A rendered 2D image with an alpha channel [S1, unofficial].

**Data Structures:**
- **Gaussian Data:** Stored in a `.ply` file [S1, unofficial]. Contains the spatial and appearance attributes for each Gaussian [S1, unofficial].
- **Embedding Data:** Stored in a `.json` file [S1, unofficial]. Describes the embedding configuration for the Gaussians [S1, unofficial].
- **Mesh Data:** Stored in an `.fbx` file [S1, unofficial]. Contains the rigged mesh topology and bone hierarchy for the avatar [S1, unofficial]. Triangle order must be maintained during export [S1, unofficial].

**Steps:**
1. **Export and Import:** Export the canonical mesh as `.obj` to Mixamo for autorigging [S1, unofficial]. Export one `.ply` file of the Gaussians, one `.json` file describing the embedding, and the rigged `.fbx` file to Unity [S1, unofficial]. The `.fbx` file can be rigged by other software if triangle order is preserved [S1, unofficial].
2. **Projection:** Apply the warped mesh transformation to obtain world-space positions [S1, unofficial]. Project the 3D Gaussians into camera space [S1, unofficial]. Calculate the 2D covariance matrix $\Sigma'$ in screen space for each Gaussian based on the camera projection and the 3D covariance [S1, unofficial].
3. **Sorting:** Sort all Gaussians by their z-axis coordinate in camera coordinates from near to far [S1, unofficial]. This sorting is performed in Unity's compute shaders on the GPU [S1, unofficial].
4. **Rasterization:** For each visible Gaussian, draw one front-parallel quad primitive centered at its projected position [S1, unofficial]. The quad's size and shape are determined by the 2D covariance $\Sigma'$ [S1, unofficial]. This one-primitive-one-Gaussian strategy ensures proper occlusion handling with other regular scene objects [S1, unofficial].
5. **Fragment Shader:** For each pixel covered by a quad, compute the color and alpha [S1, unofficial]. Emit color with alpha pre-multiplication [S1, unofficial]. Set the blend function to `(ONE, ONE_MINUS_SRC_ALPHA)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_gaussian_avatar(gaussians, camera_matrix, mesh_bone_transforms):
    projected = []
    for g in gaussians:
        # Apply warped mesh transformation to position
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
        render_quad(g.pos, g.cov_2d, g.color, g.alpha)

def render_quad(center, cov_2d, color, alpha):
    # Invert 2x2 covariance matrix
    det = cov_2d[0][0] * cov_2d[1][1] - cov_2d[0][1] * cov_2d[1][0]
    inv_cov = [[cov_2d[1][1]/det, -cov_2d[0][1]/det], [-cov_2d[1][0]/det, cov_2d[0][0]/det]]
    # Determine quad bounds from 2D covariance eigenvalues
    bounds = compute_quad_bounds(center, cov_2d)
    for pixel in bounds:
        diff = [pixel[0] - center[0], pixel[1] - center[1]]
        dist_sq = diff[0] * (inv_cov[0][0] * diff[0] + inv_cov[0][1] * diff[1]) + \
                  diff[1] * (inv_cov[1][0] * diff[0] + inv_cov[1][1] * diff[1])
        frag_alpha = math.exp(-0.5 * dist_sq) * alpha
        frag_color = [color[0] * frag_alpha, color[1] * frag_alpha, color[2] * frag_alpha]
        fb_color = get_framebuffer_color(pixel)
        fb_alpha = get_framebuffer_alpha(pixel)
        # Blend with (ONE, ONE_MINUS_SRC_ALPHA)
        new_color = [frag_color[i] + fb_color[i] * (1.0 - frag_alpha) for i in range(3)]
        new_alpha = frag_alpha + fb_alpha * (1.0 - frag_alpha)
        set_framebuffer(pixel, new_color, new_alpha)
```

**Edge Cases and Pitfalls:**
- **Triangle Order:** If the `.fbx` file is rigged by external software, the triangle order must be maintained to ensure correct rigging and rendering [S1, unofficial].
- **Occlusion:** The one-primitive-one-Gaussian strategy is critical for handling occlusion with other scene objects [S1, unofficial].
- **Mobile Performance:** On mobile devices, sorting and drawing overhead can be significant; the method achieves steady 30 FPS on an iPhone 13 [S1, unofficial].

## Subtopics

### [Unity Sentis Implementation for Gaussian Splats](10691-unity-sentis-implementation-for-gaussian-splats.md)
This method implements the rendering phase of Gaussian Avatar Reconstruction by leveraging the Unity Sentis framework to execute Multi-Layer Perceptrons (MLPs) as custom compute shaders on the GPU. It solves the problem of dynamically predicting 3D Gaussian attributes from static anchor features and a time-varying context encoding $\Psi(x)$ without CPU-GPU synchronization bottlenecks. Unlike static splatting, this approach allows for real-time appearance changes by invoking the MLP with different encodings, while maintaining a fixed memory footprint since the number of predicted Gaussians remains constant.

## Operating characteristics
- **Performance:** Over 300 FPS on a modern GPU; steady 30 FPS on an iPhone 13 [S1, unofficial].
- **Strengths:** High compatibility with Unity's standard pipeline; proper occlusion handling with other objects; good rendering quality for head avatars, especially in eye and hair regions [S1, unofficial].
- **Limitations:** Sorting is performed on the GPU via compute shaders rather than the CPU, but mobile performance is lower than on modern desktop GPUs [S1, unofficial].
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
The method is part of the SplattingAvatar project, which focuses on Gaussian Avatar Reconstruction [S1, unofficial]. It was developed to provide a practical implementation for mobile devices, leveraging Unity's capabilities and compute shaders [S1, unofficial]. The approach builds on general 3D Gaussian Splatting rendering principles but adapts them for the constraints and features of the Unity engine and mobile hardware [S1, unofficial].

## Sources
[S1] SplattingAvatar, https://arxiv.org/abs/2403.05087, fetched 2026-10-27 (unofficial)
