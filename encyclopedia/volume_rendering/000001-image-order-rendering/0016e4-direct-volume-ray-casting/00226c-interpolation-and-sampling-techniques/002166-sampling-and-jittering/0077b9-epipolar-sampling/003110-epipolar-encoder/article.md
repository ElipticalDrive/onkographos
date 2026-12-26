# Epipolar Encoder


## Overview
The Epipolar Encoder is a two-view neural module that resolves scale ambiguity in 3D reconstruction by comparing features from a reference pixel with features sampled along the corresponding epipolar line in a second view, augmented with positionally-encoded depths [S1]. It builds on [Epipolar Sampling](3899-epipolar-sampling.md) to aggregate cross-view features [S1].

## How it works
The method operates on two reference views, $I$ and $\tilde{I}$, with known camera poses [S1]. The goal is to produce feature volumes $F$ and $\tilde{F}$ where each pixel feature encodes the scaled depth consistent with the scene's arbitrary scale factor $s_i$ [S1].

**Inputs:**
*   Two reference images $I$ and $\tilde{I}$ [S1].
*   Camera intrinsics and extrinsics for $I$ and $\tilde{I}$ [S1].

**Outputs:**
*   Feature volumes $F$ and $\tilde{F}$ of the same spatial dimensions as the input images [S1]. Each element $F[u]$ is a feature vector augmented with depth information [S1].

**Data Structures:**
*   $F, \tilde{F}$: 2D feature maps (volumes) with shape $(H, W, C)$, where $H, W$ are image dimensions and $C$ is the feature dimension [S1].
*   $\mathbf{Q}, \mathbf{K}, \mathbf{V}$: Linear embedding matrices (learnable parameters) mapping features to query, key, and value spaces [S1].
*   $\gamma(\cdot)$: Positional encoding function mapping scalar depth to a vector [S1].
*   $\oplus$: Vector concatenation [S1].

**Steps:**

1.  **Per-Image Feature Encoding:**
    Encode each view separately into initial feature volumes $F$ and $\tilde{F}$ using a per-image feature encoder [S1].

2.  **Epipolar Line Computation:**
    For each pixel $u$ in the reference view $I$, compute the epipolar line $\ell$ in the second view $\tilde{I}$ [S1]. The line $\ell$ is the projection of the camera ray from $I$'s origin through $u$ onto the image plane of $\tilde{I}$ [S1].

3.  **Epipolar Sampling:**
    Sample pixel coordinates $\{\tilde{u}_l\}$ along the epipolar line $\ell$ in $\tilde{I}$ [S1].

4.  **Triangulation and Depth Computation:**
    For each epipolar sample $\tilde{u}_l$, compute the distance $\tilde{d}_{\tilde{u}_l}$ from the sample to $I$'s camera origin by triangulating $u$ and $\tilde{u}_l$ using the known camera poses [S1]. This distance represents the depth in $I$'s coordinate frame and encodes the scene's scale $s_i$ [S1].

5.  **Feature Augmentation:**
    Compute the augmented feature vector $\mathbf{s}$ for each epipolar sample by concatenating the sampled feature from $\tilde{F}$ with the positional encoding of the triangulated depth:
    $$
    \mathbf{s} = \tilde{\mathbf{F}}[\tilde{\mathbf{u}}_l] \oplus \gamma(\tilde{d}_{\tilde{\mathbf{u}}_l}) \quad (1)
    $$
    where $\tilde{\mathbf{F}}[\tilde{\mathbf{u}}_l]$ is the feature vector at pixel $\tilde{u}_l$ in $\tilde{F}$ [S1].

6.  **Attention Projection:**
    Compute the query $\mathbf{q}$ from the reference feature $\mathbf{F}[u]$ and keys $\mathbf{k}_l$ and values $\mathbf{v}_l$ from the augmented epipolar features $\mathbf{s}$:
    $$
    \mathbf{q} = \mathbf{Q} \cdot \mathbf{F}[\mathbf{u}], \quad \mathbf{k}_l = \mathbf{K} \cdot \mathbf{s}, \quad \mathbf{v}_l = \mathbf{V} \cdot \mathbf{s} \quad (2)
    $$
    where $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ are the query, key, and value embedding matrices [S1].

7.  **Epipolar Cross-Attention:**
    Perform softmax attention between the query $\mathbf{q}$ and the set of keys $\{\mathbf{k}_l\}$ and values $\{\mathbf{v}_l\}$, and add the result to the original feature $\mathbf{F}[u]$ via a skip connection:
    $$
    \mathbf{F}[\mathbf{u}] += \text{Att}(\mathbf{q}, \{\mathbf{k}\}, \{\mathbf{v}_l\}) \quad (3)
    $$
    where $\text{Att}$ denotes softmax attention [S1]. The correct correspondence typically gains the largest weight, causing $\mathbf{F}[u]$ to encode the scaled depth consistent with $s_i$ [S1].

8.  **Per-Image Self-Attention:**
    Apply a per-image self-attention layer to all features to propagate scaled depth estimates to parts of the image that may not have epipolar correspondences in the opposite view:
    $$
    \mathbf{F} += \text{SelfAttention}(\mathbf{F}) \quad (4)
    $$
    This step in-paints depth information for pixels without correspondences [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math

def epipolar_encoder(I, I_tilde, cam_I, cam_I_tilde, feature_encoder, Q, K, V, gamma, self_attention):
    # Step 1: Encode views into feature volumes F and F_tilde of shape (H, W, C)
    F = feature_encoder(I)
    F_tilde = feature_encoder(I_tilde)
    H, W, C = F.shape
    F_out = np.copy(F)  # Initialize output buffer for skip connections

    for u_y in range(H):
        for u_x in range(W):
            u = np.array([u_x, u_y, 1.0])
            # Step 2: Compute epipolar line in I_tilde
            ray_origin = cam_I.origin
            ray_dir = unproject_pixel(u, cam_I.intrinsics)
            l = compute_epipolar_line(ray_origin, ray_dir, cam_I, cam_I_tilde)
            
            # Step 3: Sample along epipolar line
            samples_u_tilde = sample_along_line(l, H, W)
            
            keys = []
            values = []
            for u_tilde in samples_u_tilde:
                # Step 4: Triangulate u and u_tilde to get depth in I's frame
                d = triangulate_depth(u, u_tilde, cam_I.intrinsics, cam_I_tilde.intrinsics)
                # Step 5: Get feature from I_tilde and augment
                f_tilde = F_tilde[u_tilde[1], u_tilde[0]]  # Array indexing is [y, x]
                s = np.concatenate([f_tilde, gamma(d)], axis=-1)
                keys.append(s)
                values.append(s)
                
            if not keys:
                continue
                
            keys_mat = np.stack(keys, axis=0)
            values_mat = np.stack(values, axis=0)
            
            # Step 6: Project to Q, K, V spaces
            q = Q @ F[u_y, u_x]
            k_mat = K @ keys_mat.T
            v_mat = V @ values_mat.T
            
            # Step 7: Softmax attention and skip connection
            scores = softmax(q @ k_mat / math.sqrt(k_mat.shape[0]))
            att_out = scores @ v_mat
            F_out[u_y, u_x] = F[u_y, u_x] + att_out
            
    # Step 8: Per-image self-attention
    F_out = self_attention(F_out)
    return F_out

def unproject_pixel(u, K):
    # Standard pinhole camera unprojection to normalized ray direction
    uv1 = u / u[2]
    ray = np.linalg.inv(K) @ uv1
    return ray / np.linalg.norm(ray)

def project_to_2d(point_3d, K):
    # Project 3D point to 2D image plane
    uv = K @ point_3d
    return uv[:2] / uv[2]

def compute_epipolar_line(ray_origin, ray_dir, cam_src, cam_tgt):
    # Project two points on the ray to the target image plane to define the line
    p1 = project_to_2d(ray_origin, cam_tgt.intrinsics)
    p2 = project_to_2d(ray_origin + ray_dir, cam_tgt.intrinsics)
    return (p1, p2)

def sample_along_line(line, H, W):
    # Sample evenly spaced 2D points along the line segment within image bounds
    p1, p2 = line
    t_vals = np.linspace(0, 1, 16)
    points = []
    for t in t_vals:
        pt = p1 + t * (p2 - p1)
        if 0 <= pt[0] < W and 0 <= pt[1] < H:
            points.append(pt)
    return points

def triangulate_depth(u1, u2, K1, K2):
    # Compute distance from I's origin to the 3D point triangulated from u1 and u2
    r1 = unproject_pixel(u1, K1)
    r2 = unproject_pixel(u2, K2)
    # Standard linear triangulation: find midpoint of common perpendicular
    A = np.array([r1, -r2]).T
    params = np.linalg.lstsq(A, np.zeros(2), rcond=None)[0]
    p1 = r1 * params[0]
    p2 = r2 * params[1]
    p3d = (p1 + p2) / 2.0
    return np.linalg.norm(p3d)

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)

def attention(q, k, v):
    scores = softmax(q @ k / math.sqrt(k.shape[0]))
    return scores @ v
```

**Parameters:**
*   `num_samples` (N): Number of points sampled along the epipolar line. Not given in the sources. [G] Typical values range from 16 to 32.
*   `gamma`: Positional encoding function. Typically sinusoidal or learned [S1].
*   `Q, K, V`: Linear projection matrices. Dimensions depend on feature size [S1].

**Edge Cases and Pitfalls:**
*   **Missing Correspondences:** Pixels without correspondences in the opposite image have missing depth information; this is handled by the per-image self-attention layer which propagates scaled depth estimates to these parts of the image [S1].
*   **Scale Ambiguity:** Without the positional encoding of triangulated depth, the encoder cannot resolve the arbitrary scale factor $s_i$ of the camera poses [S1].

## Subtopics

### [Multi-View Epipolar Encoder](6448-multi-view-epipolar-encoder.md)
The Multi-View Epipolar Encoder extends the standard epipolar encoder from pairs of images to an arbitrary number of reference views. It solves the problem of limited geometric context in two-view reconstruction by aggregating epipolar samples from multiple input images. It differs from its parent, the [Epipolar Encoder](6426-epipolar-encoder.md), by replacing the single epipolar line's samples with the union of samples from $N$ views and introducing view-specific embeddings to disambiguate the source of each sample.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Strengths:** Explicitly resolves scale ambiguity, which is critical for metric 3D reconstruction from uncalibrated or arbitrarily scaled poses [S1]. Enables cross-view feature aggregation [S1].
*   **Limitations:** Requires known camera poses for triangulation [S1].
*   **When to Use:** When reconstructing 3D scenes from multiple views with arbitrary scale factors, especially in Gaussian Splatting frameworks [S1].
*   **When Not to Use:** Not given in the sources. [S1]

## Background
The Epipolar Encoder was introduced in "PixelSplat: 3D Gaussian Splats from Image Pairs for Scalable Generalizable 3D Reconstruction" [S1]. It addresses the challenge of rendering correct views when camera poses are scaled by an arbitrary scale factor $s_i$ that differs for each scene [S1]. The method builds on epipolar attention [S1] and is designed to work with 3D Gaussian Splatting parameterizations [S1]. The encoder produces scale-aware feature maps that are subsequently used to predict Gaussian primitive parameters [S1].

## Sources
[S1] PixelSplat: 3D Gaussian Splats from Image Pairs for Scalable Generalizable 3D Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01840, fetched 2026-10-26
