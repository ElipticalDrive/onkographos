# GSplat Skinning Data Loading

Also called: GsplatSkinMatrix, Skinning via StructuredBuffers, Skinning via Textures

## Overview
GSplat Skinning Data Loading computes the final transformation matrix for a Gaussian splat by blending up to four bone matrices weighted by skin weights, then applying a reference inverse transform [S1, unofficial]. It solves the problem of efficiently retrieving and assembling per-splat deformation data on the GPU, supporting two storage backends: Texture2D arrays for portability or StructuredBuffers for direct access [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `sourceId` (unique splat identifier), `modelCenter` (position in canonical space), `covariance` (3x3 covariance matrix stored as `covA`, `covB`), `modelNormal` (optional surface normal), `_GsplatSkinningEnabled` (boolean flag) [S1, unofficial].
*   **Outputs:** Transformed `modelCenter`, transformed `covariance`, transformed `modelNormal` [S1, unofficial].

**Data Structures:**
The method supports two backends [S1, unofficial].
1.  **Texture2D Backend:**
    *   `_GsplatSkinIndexTexture`: `Texture2D<float4>`. Stores bone indices. Width stored in `_GsplatSkinIndexTextureWidth` [S1, unofficial].
    *   `_GsplatSkinWeightTexture`: `Texture2D<float4>`. Stores bone weights. Width stored in `_GsplatSkinWeightTextureWidth` [S1, unofficial].
    *   `_GsplatSkinBoneTexture`: `Texture2D<float4>`. Stores bone matrix rows. Width stored in `_GsplatSkinBoneTextureWidth` [S1, unofficial].
    *   `_GsplatSkinReferenceTexture`: `Texture2D<float4>`. Stores reference inverse matrix rows. Width stored in `_GsplatSkinReferenceTextureWidth` [S1, unofficial].
    *   Coordinate mapping: `int2 GsplatSkinTextureCoord(uint index, int width) { uint unsignedWidth = (uint)width; return int2(index % unsignedWidth, index / unsignedWidth); }` [S1, unofficial].
2.  **StructuredBuffer Backend:**
    *   `_GsplatSkinWeights`: `StructuredBuffer<GsplatSkinWeight>` [S1, unofficial].
    *   `_GsplatSkinReferenceRows`: `StructuredBuffer<float4>` [S1, unofficial].
    *   `_GsplatSkinBoneRows`: `StructuredBuffer<float4>` [S1, unofficial].
    *   `GsplatSkinWeight` struct: `{ uint4 boneIndices; float4 boneWeights; }` [S1, unofficial].

**Numbered Steps:**
1.  **Load Skin Weight Data:** Calculate `indexOffset = sourceId * 4u`. Load four texels from `_GsplatSkinIndexTexture` at `indexOffset` through `indexOffset+3`. Decode each texel's uint value using `GsplatDecodeTextureUInt` to form `skin.boneIndices` (`uint4`). Load one texel from `_GsplatSkinWeightTexture` at `sourceId` to form `skin.boneWeights` (`float4`) [S1, unofficial].
2.  **Load Bone Matrix:** For a specific `boneIndex`, calculate `matrixOffset = boneIndex * 4u`. Load four texels from `_GsplatSkinBoneTexture` at `matrixOffset` through `matrixOffset+3`. Construct `float4x4` from these four rows [S1, unofficial].
3.  **Load Reference Inverse Matrix:** Calculate `matrixOffset = sourceId * 3u`. Load three texels from `_GsplatSkinReferenceTexture` at `matrixOffset` through `matrixOffset+2`. Construct `float4x4` with these as the first three rows, and the fourth row as `float4(0.0, 0.0, 0.0, 1.0)` [S1, unofficial].
4.  **Compute Final Skin Matrix:** Initialize `currentMatrix` as zero. For each of the four bones (x, y, z, w), load its bone matrix and multiply by the corresponding bone weight. Sum these four weighted matrices. Multiply the result by the reference inverse matrix [S1, unofficial].
5.  **Apply Skinning to Position:** If `_GsplatSkinningEnabled` is 0, return. Otherwise, load the skin matrix for `sourceId`. Transform `modelCenter` by multiplying skin matrix with `float4(modelCenter, 1.0)` and taking the xyz component [S1, unofficial].
6.  **Apply Skinning to Covariance:** If `_GsplatSkinningEnabled` is 0, return. Load skin matrix. Extract deformation matrix (`float3x3`) from the first three rows of the skin matrix (`skin[0].xyz`, `skin[1].xyz`, `skin[2].xyz`). Transform covariance using `deformed = transform * source * transpose(transform)`, where `source` is the 3x3 covariance matrix reconstructed from `covA` and `covB` components. Result `covA` is `deformed[0][0..2]`, `covB` is `deformed[1][1..2]` and `deformed[2][2]` [S1, unofficial].
7.  **Apply Skinning to Surface Normal (Optional):** If `_GsplatSkinningEnabled` is 0, return. Load skin matrix. Transform `modelCenter` and `covariance` as above. Transform `modelNormal` by multiplying deformation matrix with `modelNormal`, then normalize the result. This avoids per-vertex matrix inverse [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gsplat_skinning_data_loading(sourceId, modelCenter, covariance, modelNormal, skinningEnabled):
    if not skinningEnabled:
        return modelCenter, covariance, modelNormal

    # 1. Load Skin Weight Data
    indexOffset = sourceId * 4
    boneIndices = [
        decode_uint(_GsplatSkinIndexTexture[indexOffset]),
        decode_uint(_GsplatSkinIndexTexture[indexOffset + 1]),
        decode_uint(_GsplatSkinIndexTexture[indexOffset + 2]),
        decode_uint(_GsplatSkinIndexTexture[indexOffset + 3])
    ]
    boneWeights = _GsplatSkinWeightTexture[sourceId]

    # 2. Compute Final Skin Matrix
    currentMatrix = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        boneIdx = boneIndices[i]
        matrixOffset = boneIdx * 4
        boneMatrix = [
            _GsplatSkinBoneTexture[matrixOffset],
            _GsplatSkinBoneTexture[matrixOffset + 1],
            _GsplatSkinBoneTexture[matrixOffset + 2],
            _GsplatSkinBoneTexture[matrixOffset + 3]
        ]
        for r in range(4):
            for c in range(4):
                currentMatrix[r][c] += boneMatrix[r][c] * boneWeights[i]

    # 3. Load Reference Inverse Matrix
    refOffset = sourceId * 3
    refMatrix = [
        _GsplatSkinReferenceTexture[refOffset],
        _GsplatSkinReferenceTexture[refOffset + 1],
        _GsplatSkinReferenceTexture[refOffset + 2],
        [0.0, 0.0, 0.0, 1.0]
    ]
    skinMatrix = mat_mul(currentMatrix, refMatrix)

    # 4. Apply Skinning to Position
    transformedCenter = mat_vec_mul(skinMatrix, [modelCenter[0], modelCenter[1], modelCenter[2], 1.0])[:3]

    # 5. Apply Skinning to Covariance
    deformation = [skinMatrix[0][:3], skinMatrix[1][:3], skinMatrix[2][:3]]
    sourceCov = reconstruct_3x3_covariance(covariance) # [G]
    deformedCov = mat_mul(mat_mul(deformation, sourceCov), transpose(deformation))
    transformedCovariance = pack_3x3_covariance(deformedCov) # [G]

    # 6. Apply Skinning to Normal (Optional)
    transformedNormal = normalize(mat3_vec_mul(deformation, modelNormal))

    return transformedCenter, transformedCovariance, transformedNormal

# Helper definitions
def decode_uint(texel):
    # Standard decoding of packed uint from float4 texel [G]
    return int(texel[0] * 255.0)

def mat_mul(A, B):
    return [[sum(A[r][k] * B[k][c] for k in range(4)) for c in range(4)] for r in range(4)]

def mat_vec_mul(M, v):
    return [sum(M[r][c] * v[c] for c in range(4)) for r in range(4)]

def mat3_vec_mul(M, v):
    return [sum(M[r][c] * v[c] for c in range(3)) for r in range(3)]

def transpose(M):
    return [[M[c][r] for c in range(len(M))] for r in range(len(M[0]))]

def reconstruct_3x3_covariance(cov):
    # Standard reconstruction from covA/covB packing [G]
    return [[cov['covA'][0], cov['covA'][1], cov['covA'][2]],
            [cov['covA'][1], cov['covB'][0], cov['covB'][1]],
            [cov['covA'][2], cov['covB'][1], cov['covB'][2]]]

def pack_3x3_covariance(m):
    # Standard packing to covA/covB [G]
    return {'covA': [m[0][0], m[0][1], m[0][2]],
            'covB': [m[1][1], m[1][2], m[2][2]]}
```

**Parameters:**
*   `_GsplatSkinningEnabled`: Boolean flag. If 0, all skinning functions return immediately without modifying inputs [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Skinning Disabled:** When `_GsplatSkinningEnabled == 0`, all skinning functions return immediately without modifying inputs, ensuring no-op behavior [S1, unofficial].
*   **Precision:** Matrix multiplication order matters. The reference inverse is applied after the weighted sum of bone matrices [S1, unofficial].
*   **Covariance Reconstruction:** The 3x3 covariance must be correctly reconstructed from `covA` and `covB` components before transformation and repacked afterward [S1, unofficial].

## Subtopics

### [Inverse LBS Motion Field](17540-inverse-lbs-motion-field.md)
Inverse LBS Motion Field is a module that transforms a query point from posed space to unposed (canonical) space using inverse Linear Blend Skinning (LBS), serving as the base for residual deformation in neural volumetric representations of dynamic humans. It differs from forward skinning methods by explicitly computing the inverse of the weighted bone transformation matrices to map points back to a canonical reference frame, which is then used to condition occupancy networks or predict residuals.

### Body Pose Encoding
Body Pose Encoding is a method to compute a local pose vector for each Gaussian primitive to prevent overfitting and spurious correlations by restricting input to nearby joint orientations [S2]. It uses an attention-weighting scheme which uses the skinning weights $w$ and an explicit attention map $W$ based on the kinematic tree to define the local pose vector $\theta^l_t = (W \cdot w) \odot \theta_t$ [S2].

### Nearest Neighbor Skinning Motion Field
Nearest Neighbor Skinning Motion Field is a deformation technique that diffuses skinning weights from template mesh vertices to arbitrary 3D points using nearest neighbor interpolation and inverse distance weighting, stabilizing training of separated radiance fields [S3, unofficial]. For a point $x_t$ in target pose $\theta_t$, it determines its Top-K nearest SMPL mesh vertices $\{v_i\}$ and interpolates LBS weights using $w_i = \frac{1/\|x_t - v_i\|_2^2}{\sum_{j=1}^K 1/\|x_t - v_j\|_2^2}$ [S3, unofficial]. Points beyond a distance threshold are classified as static background [S3, unofficial].

### Residual Transformation Application
Residual Transformation Application applies MLP-predicted residuals to LBS-deformed Gaussians to obtain final observation space parameters, ensuring generalization by defining translation in canonical space [S2]. It computes $\mathbf {p}_{\text {obs}} = \mathbf {p}_{\text {lbs}} + (\mathbf {R}_{t}\mathbf {t}_{\text {mlp}})$ and $\mathbf {q}_{\text {obs}} = \mathbf {q}_{\text {mlp}} \circ \mathbf {q}_{\text {lbs}}$ [S2]. The translation residual must be rotated by LBS orientation because it is defined in canonical space [S2].

### Dynamic Skinning Weights Encoder
Dynamic Skinning Weights Encoder is an encoder that dynamically computes skinning weights conditioned on a pose sequence to capture pose-related deformations (e.g., clothing wrinkles) that static weights miss [S4]. It encodes global motion dynamics via temporal attention and local motion dynamics via spatial attention on joint differences, then uses cross-attention to refine features before computing weights $W_{\Theta_t}$ via MLPs [S4].

## Operating characteristics
*   **Time Complexity:** O(1) per splat for data loading and matrix assembly, assuming constant number of bones (4) and fixed texture/buffer access times [G].
*   **Memory Complexity:** O(N) where N is the number of splats for index/weight textures, and O(B) where B is the number of bones for bone matrices [G].
*   **Performance:** Texture2D backend requires coordinate conversion (`GsplatSkinTextureCoord`) and may have higher latency due to texture sampling overhead compared to StructuredBuffers, which allow direct indexing [S1, unofficial]. StructuredBuffers may have different memory layout requirements and potentially better performance for direct access patterns [S1, unofficial].
*   **Strengths:** Supports two backends for flexibility; efficient blending of up to four bones; handles covariance and normal transformation explicitly [G].
*   **Limitations:** Limited to 4 bones per splat in the base implementation; requires pre-computed skin weights and bone matrices; reference inverse matrix must be correctly aligned with the source pose [G].
*   **When to use:** When dynamic human avatars are rendered using Gaussian Splatting and efficient GPU-based skinning is required [G].
*   **When not to use:** For static scenes or scenes with non-skeletal deformation where LBS is inappropriate [G].

## Background
The method is implemented in the UnitySplats project [S1, unofficial]. It builds on the principles of Linear Blend Skinning (LBS) commonly used in computer graphics [S2][S3, unofficial]. Variants like Body Pose Encoding [S2] and Nearest Neighbor Skinning Motion Field [S3, unofficial] extend the basic LBS approach to handle neural volumetric representations and stabilize training.

## Sources
[S1] arloopa/UnitySplats, https://github.com/arloopa/UnitySplats, fetched 2026-10-27 (unofficial)
[S2] Human Gaussian Splatting: Real-Time Rendering of Animatable Avatars, https://doi.org/10.1109/cvpr52733.2024.00081, fetched 2026-10-26
[S3] UVA: Towards Unified Volumetric Avatar for View Synthesis, Pose rendering, Geometry and Texture Editing, https://doi.org/10.48550/arXiv.2304.06969, fetched 2026-10-29 (unofficial)
[S4] Relightable and Dynamic Gaussian Avatar Reconstruction from Monocular Video, https://doi.org/10.1145/3746027.3754851, fetched 2026-11-06
