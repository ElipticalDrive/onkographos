# 3D Texture Population for Gradient and Intensity

Also called: CVolume::UpdateVolumeTexture, Gradient and Intensity Texture Population, Volume Texture Update, Voxel Gradient and Intensity Encoding

## Overview
This method encodes voxel gradients and normalized intensities into a 3D RGBA texture for GPU raycasting [S1, S2, unofficial]. It updates a volume texture by iterating over all voxels, calculating a linear index, and storing gradient components and intensity values into texture channels [S1, S2, unofficial]. The two referenced implementations diverge on channel packing: Source [S1, unofficial] stores gradients in RGB and intensity in Alpha, while Source [S2, unofficial] stores the raw voxel value in Alpha and gradients in RGB [S1, S2, unofficial].

## How it works
**Inputs:**
- Raw voxel intensity array `m_pVoxelArray` of size $W \times H \times D$ [S2, unofficial].
- Raw gradient array `m_pGradients` (optional), containing 3-component vectors per voxel [S2, unofficial].
- Resolution structure `res` with fields `x`, `y`, `z` (width, height, depth) [S1, unofficial].
- Normalization parameters: `minInt`, `maxInt` (for linear), or histogram counters `accCounter` and `sum` (for equalized) [S1, unofficial].
- Boolean flag `equalized`: if true, use histogram equalization; otherwise, use linear normalization [S1, unofficial].
- Data type size: `maxGra` is 255 for 8-bit (`UNSIGNED_CHAR`) or 65535 for 16-bit (`UNSIGNED_SHORT`) gradients [S1, unofficial].

**Outputs:**
- A 3D texture `tex3D` of size $W \times H \times D \times 4$ (RGBA), stored as a contiguous float array or platform-specific volume texture [S1, S2, unofficial].

**Data Structures:**
- `RawData_t`: Contains `intensity` array and `gradient` array [S1, unofficial].
- `Counter_t`: Contains `accCounter` array for histogram bins and `sum` total count [S1, unofficial].
- `RawInf_t`: Contains resolution `x`, `y`, `z` [S1, unofficial].

**Steps:**
1. **Iterate over all voxels** using indices $k$ (depth/z), $j$ (height/y), $i$ (width/x) [S1, S2, unofficial].
2. **Calculate linear index** in the output texture:
   $$ index = i + j \cdot res.x + k \cdot res.x \cdot res.y $$
   [S1, unofficial]
3. **Process Gradient Channels (R, G, B):**
   - If `m_pGradients` exists:
     - Retrieve gradient vector $\vec{v} = (v_x, v_y, v_z)$ at voxel $(i, j, k)$ [S2, unofficial].
     - Normalize components to $[0, 1]$ range:
       $$ R = \frac{v_x}{maxGra}, \quad G = \frac{v_y}{maxGra}, \quad B = \frac{v_z}{maxGra} $$
       [S1, unofficial]
     - Note: In the Direct3D implementation, these are cast to `BYTE` (8-bit) after scaling by 255 before packing [S2, unofficial].
   - If `m_pGradients` does not exist:
     - Source [S2, unofficial] sets $R=G=B=A=$ normalized intensity [S2, unofficial]. Source [S1, unofficial] implies gradient channels are only populated when gradients exist [S1, unofficial].
4. **Process Intensity Channel (A):**
   - Let $I$ be the raw intensity value at the current voxel [S1, unofficial].
   - If `equalized` is true:
     - Calculate histogram-mapped value:
       $$ xpos = \frac{accCounter[I] \cdot 255.0}{sum} $$
       [S1, unofficial]
     - Normalize to $[0, 1]$:
       $$ A = \frac{xpos + 1.0}{257.0} $$
       [S1, unofficial]
   - If `equalized` is false:
     - Calculate linearly normalized value:
       $$ xpos = \frac{(I - minInt) \cdot 255.0}{maxInt - minInt} $$
       [S1, unofficial]
     - Normalize to $[0, 1]$:
       $$ A = \frac{xpos + 1.0}{257.0} $$
       [S1, unofficial]
5. **Store to Texture:**
   - For CPU-side array `tex3D`:
     $$ tex3D[index \cdot 4 + 0] = R, \quad tex3D[index \cdot 4 + 1] = G, \quad tex3D[index \cdot 4 + 2] = B, \quad tex3D[index \cdot 4 + 3] = A $$
     [S1, unofficial]
   - For Direct3D 9 Volume Texture:
     - Lock the texture box with `D3DLOCK_DISCARD` [S2, unofficial].
     - Iterate $z$ from $0$ to $m\_iDepth$, $y$ from $0$ to $m\_iHeight$, $x$ from $0$ to $m\_iWidth$ [S2, unofficial].
     - Calculate memory offsets:
       $$ plane = lb.pBits + z \cdot lb.SlicePitch $$
       $$ scanline = plane + y \cdot lb.RowPitch $$
       [S2, unofficial]
     - Calculate voxel index in source arrays:
       $$ \_I(x, y, z) = z \cdot m\_iWidth \cdot m\_iHeight + y \cdot m\_iWidth + x $$
       [S2, unofficial]
     - If gradients exist:
       $$ \text{scanline}[x] = \text{D3DCOLOR\_ARGB}(m\_pVoxelArray[\_I], (BYTE)(v\_x \cdot 255), (BYTE)(v\_y \cdot 255), (BYTE)(v\_z \cdot 255)) $$
       [S2, unofficial]
     - If gradients do not exist:
       $$ \text{scanline}[x] = \text{D3DCOLOR\_ARGB}(m\_pVoxelArray[\_I], m\_pVoxelArray[\_I], m\_pVoxelArray[\_I], m\_pVoxelArray[\_I]) $$
       [S2, unofficial]
     - Unlock texture [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def populate_volume_texture(voxel_array, gradient_array, resolution, equalized, min_int, max_int, acc_counter, sum_count, max_gra):
    """
    Populates a 3D RGBA texture with intensity and gradient data.
    Follows Source [S1, unofficial] float-array layout. Source [S2, unofficial] uses D3DCOLOR_ARGB packing.
    """
    W, H, D = resolution
    tex3D = [0.0] * (W * H * D * 4)
    
    for k in range(D):
        for j in range(H):
            for i in range(W):
                index = i + j * W + k * W * H
                
                # 1. Gradient Channels (R, G, B)
                if gradient_array is not None:
                    gx = gradient_array[index * 3 + 0]
                    gy = gradient_array[index * 3 + 1]
                    gz = gradient_array[index * 3 + 2]
                    tex3D[index * 4 + 0] = gx / max_gra
                    tex3D[index * 4 + 1] = gy / max_gra
                    tex3D[index * 4 + 2] = gz / max_gra
                else:
                    # Source [S2, unofficial] sets RGB to intensity when gradients are missing.
                    # Source [S1, unofficial] implies RGB is only populated when gradients exist.
                    # [G] Default to 0.0 for float texture when gradients are absent.
                    tex3D[index * 4 + 0] = 0.0
                    tex3D[index * 4 + 1] = 0.0
                    tex3D[index * 4 + 2] = 0.0
                
                # 2. Intensity Channel (A)
                intensity_val = voxel_array[index]
                
                if equalized:
                    if 0 <= intensity_val < len(acc_counter):
                        xpos = (acc_counter[intensity_val] * 255.0) / sum_count
                    else:
                        xpos = 0.0
                    tex3D[index * 4 + 3] = (xpos + 1.0) / 257.0
                else:
                    if max_int != min_int:
                        xpos = ((intensity_val - min_int) * 255.0) / (max_int - min_int)
                    else:
                        xpos = 0.0
                    # [G] Clamp to [0, 255] to prevent out-of-range values before final normalization.
                    xpos = max(0.0, min(255.0, xpos))
                    tex3D[index * 4 + 3] = (xpos + 1.0) / 257.0

    return tex3D
```

**Edge Cases and Pitfalls:**
- **Gradient Data Type:** `maxGra` must match the bit-depth of the gradient data (255 for 8-bit, 65535 for 16-bit) [S1, unofficial]. Using the wrong value will scale gradients incorrectly [S1, unofficial].
- **Histogram Bounds:** If `equalized` is true, the intensity value $I$ must be a valid index into `accCounter` [S1, unofficial].
- **Division by Zero:** In linear normalization, if `maxInt == minInt`, the denominator is zero [G].
- **Texture Locking:** When using Direct3D, `D3DLOCK_DISCARD` is used to allow the driver to optimize memory reuse [S2, unofficial].
- **Alpha Channel Precision:** The formula $(xpos + 1.0) / 257.0$ maps $[0, 255]$ to $[1/257, 256/257] \approx [0.0039, 0.9961]$ [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method is derived from implementations in scientific visualization and volume rendering libraries, specifically those using Direct3D and OpenGL for GPU-accelerated raycasting [S1, S2, unofficial]. The specific normalization formula using 257.0 appears in the referenced GitHub repositories [S1, unofficial].

## Sources
[S1] extrovert7986/Scientific-visualization-Slicing-volume-rendering, https://github.com/extrovert7986/Scientific-visualization-Slicing-volume-rendering, fetched 2026-10-26 (unofficial)
[S2] mihaipopescu/DigitalVolumeLibrary, https://github.com/mihaipopescu/DigitalVolumeLibrary, fetched 2026-10-27 (unofficial)
