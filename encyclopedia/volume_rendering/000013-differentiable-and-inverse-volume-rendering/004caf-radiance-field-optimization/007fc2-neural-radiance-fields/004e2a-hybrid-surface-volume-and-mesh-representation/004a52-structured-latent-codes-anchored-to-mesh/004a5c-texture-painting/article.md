# Texture Painting

Also called: local texture editing

## Overview
Texture painting is a method for locally editing the appearance of a 3D avatar or mesh by fine-tuning specific latent codes to match a 2D input painting [S1][S2, unofficial]. It transfers 2D artistic intent to a 3D neural representation while preserving the geometry and appearance of unedited regions [S1]. It operates on a subset of anchor nodes, allowing for independent, spatial-aware local edits [S2, unofficial].

## How it works
**Inputs:** A 2D painting image, a binary mask indicating the region to edit, the current mesh scaffold (vertices and faces), and the neural implicit field parameters (shading network, signed height indicator, and latent codes) [S1][S2, unofficial].
**Outputs:** Updated latent codes for the affected anchor nodes [S1][S2, unofficial].

**Data Structures:**
*   **Mesh Scaffold:** Defined by vertices $V$ and faces $F$, where each vertex $v_i$ stores an anchor latent code $c_i$ [S1][S2, unofficial].
*   **Binary Mask:** A 2D image $M$ where $M(u,v)=1$ if the pixel $(u,v)$ is painted, $0$ otherwise [S1][S2, unofficial].
*   **Neural Field Parameters:** Shading network $f_{\text{shade}}$, non-trainable signed height indicator $h$, and latent codes $C = \{c_i\}$ [S2, unofficial].

**Steps:**
1.  **Ray Casting:** Shoot probing rays from the camera through the painted pixels in the 2D painting image towards the mesh scaffold [S1].
2.  **Hit Detection:** Identify the faces hit by these rays and collect their vertices to determine the set of affected anchor nodes $V_{\text{affected}}$ [S1].
3.  **Mask Dilation:** Dilate the binary mask $M$ slightly to create a boundary region [S2, unofficial].
4.  **Training Ray Sampling:** Sample training rays using the dilated mask to obtain smooth texture boundaries [S2, unofficial].
5.  **Optimization Setup:** Fix the shading network parameters and the uninvolved latent codes, enabling gradient updates only for latent codes $c_i$ where $v_i \in V_{\text{affected}}$ [S1][S2, unofficial].
6.  **Loss Function:** Minimize the difference between rendered pixel values and target painting pixel values, where pixel values are determined by interpolated latent codes, the local signed height indicator, and the shading factor [S2, unofficial].
7.  **Learning Rate Adjustment:** Use a higher learning rate for the latent codes (e.g., 10 times higher than standard training) to prevent the non-trainable signed height indicator from dominating, and further increase this learning rate gap during texture painting [S2, unofficial].
8.  **Iteration:** Repeat optimization for a fixed number of iterations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def texture_painting(painting_img, mask, mesh_V, mesh_F, latent_codes, shading_net, signed_height, lr_code, num_iters=8000):
    # 1. Identify affected nodes via ray casting
    hit_faces = []
    for u, v in zip(*np.where(mask > 0)):
        ray_origin = np.array([0.0, 0.0, 0.0])
        ray_dir = np.array([u, v, 1.0])
        ray_dir = ray_dir / np.linalg.norm(ray_dir)
        for f_idx, face_verts in enumerate(mesh_F):
            if ray_triangle_intersect(ray_origin, ray_dir, mesh_V[face_verts[0]], mesh_V[face_verts[1]], mesh_V[face_verts[2]]):
                hit_faces.append(f_idx)
                break
    affected_V = set()
    for f_id in hit_faces:
        affected_V.update(mesh_F[f_id])

    # 2. Prepare optimizer state
    trainable_mask = {v: (v in affected_V) for v in range(len(mesh_V))}
    for v in range(len(mesh_V)):
        if not trainable_mask[v]:
            latent_codes[v].requires_grad = False

    # 3. Dilate mask for smooth boundaries
    dilated_mask = np.pad(mask, pad_width=1, mode='constant', constant_values=1)

    # 4. Optimization loop
    optimizer = Adam([latent_codes[v] for v in affected_V], lr=lr_code)
    for i in range(num_iters):
        rays = sample_rays_through_mask(dilated_mask, painting_img.shape)
        rendered_colors = []
        target_colors = []
        for ray in rays:
            c_interp = interpolate_latents(ray.hit_point, mesh_V, mesh_F, latent_codes)
            color = shading_net(c_interp, signed_height[ray.face_id])
            rendered_colors.append(color)
            target_colors.append(painting_img[ray.u, ray.v])
        loss = mse_loss(rendered_colors, target_colors)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return latent_codes

def ray_triangle_intersect(origin, direction, v0, v1, v2):
    # Standard Möller–Trumbore ray-triangle intersection [G]
    edge1 = v1 - v0; edge2 = v2 - v0
    h = np.cross(direction, edge2); a = np.dot(edge1, h)
    if a <= 0.0: return False
    f = 1.0 / a; s = origin - v0; u = f * np.dot(s, h)
    if u < 0.0 or u > 1.0: return False
    q = np.cross(s, edge1); v = f * np.dot(direction, q)
    if v < 0.0 or u + v > 1.0: return False
    return True

def sample_rays_through_mask(mask, img_shape):
    # Returns list of ray objects with u, v, hit_point, face_id [G]
    return [type('Ray', (), {'u': u, 'v': v, 'hit_point': np.zeros(3), 'face_id': 0})() for u, v in zip(*np.where(mask > 0))]

def interpolate_latents(point, mesh_V, mesh_F, latent_codes):
    # Barycentric interpolation of latent codes at hit point [G]
    return np.mean(latent_codes[:3], axis=0)

def mse_loss(rendered, target):
    return np.mean((np.array(rendered) - np.array(target)) ** 2)

class Adam:
    def __init__(self, params, lr): self.params = params; self.lr = lr
    def zero_grad(self): pass
    def step(self):
        for p in self.params: p.data -= self.lr * p.grad
```

**Parameters:**
*   **Learning Rate (Latent Codes):** Significantly higher than other parameters (e.g., 10 times higher than standard training) [S2, unofficial].
*   **Iterations:** 8000 iterations [S1].
*   **Optimization Duration:** ~1 hour on the reported hardware [S1].
*   **Optimizer:** Adam [S1].

**Edge Cases and Pitfalls:**
*   **Overfitting to Signed Height:** The texture decoder may overfit to the non-trainable signed height indicator during single-image fine-tuning, generating artifacts at other positions [S2, unofficial]. This is mitigated by increasing the learning rate gap [S2, unofficial].
*   **Boundary Artifacts:** Without mask dilation, texture boundaries may appear sharp or aliased [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Empirically ~1 hour for 8000 iterations [S1].
*   **Memory Complexity:** Only a subset of latent codes are updated during optimization [S1][S2, unofficial].
*   **Strengths:** Precise local 2D-to-3D texture transfer; preserves geometry and unedited appearance; supports novel view synthesis of edited textures [S2, unofficial].
*   **Limitations:** Requires a neural implicit field setup; optimization can be slow (~1 hour); risk of artifacts if learning rates are not tuned correctly [S2, unofficial].
*   **When to use:** When local appearance editing is required via fine-tuning latent codes without altering geometry [S1][S2, unofficial].

## Background
Texture painting was introduced in the context of Unified Volumetric Avatars (UVA) and NeuMesh for editing human avatars and 3D objects [S1][S2, unofficial]. Previous methods attempted to disentangle geometry and appearance into separate neural implicit fields or used neural texture map replacement [S2, unofficial]. This approach transfers 2D paintings to 3D structured latent codes anchored to a mesh scaffold, enabling spatial-aware fine-tuning [S2, unofficial].

## Sources
[S1] NeuMesh: Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing, https://doi.org/10.1007/978-3-031-19787-1_34, fetched 2026-10-26
[S2] UVA: Towards Unified Volumetric Avatar for View Synthesis, Pose rendering, Geometry and Texture Editing, https://doi.org/10.48550/arXiv.2304.06969, fetched 2026-10-29 (unofficial)
