# Power-of-2 Ceiling Padding

Also called: Power-of-two volume padding, padOut, pow2Celing

## Overview
Power-of-2 Ceiling Padding expands a volume dataset's dimensions to the next power of two if they are not already powers of two, typically required for texture hardware constraints or specific rendering algorithms [S1, unofficial].

## How it works
**Inputs:**
- Original volume dimensions: $sx, sy, sz$ (integers) [S1, unofficial].
- Original physical spacings: $xfSize, yfSize, zfSize$ (floats) [S1, unofficial].
- Original data buffer: `currentData` of size $sx \times sy \times sz \times nelts$ [S1, unofficial].
- Original gradient buffer: `currentGrad` of size $sx \times sy \times sz \times 3$ [S1, unofficial].
- Original dimension tracking variables: $xiSize, yiSize, ziSize$ (integers, initially equal to $sx, sy, sz$) [S1, unofficial].
- `nelts`: Number of elements per voxel (e.g., 1 for scalar, 3 for gradient) [S1, unofficial].

**Outputs:**
- New dimensions: $nx, ny, nz$ (powers of two) [S1, unofficial].
- New data buffer: `newdata0` of size $nx \times ny \times nz \times nelts$ [S1, unofficial].
- New gradient buffer: `newgrad` of size $nx \times ny \times nz \times 3$ [S1, unofficial].
- Updated physical spacings: $xfSize, yfSize, zfSize$ [S1, unofficial].
- Updated dimension tracking variables: $xiSize, yiSize, ziSize$ [S1, unofficial].

**Data Structures:**
- Buffers are contiguous linear arrays allocated as `nx * ny * nz * nelts` and `nx * ny * nz * 3` [S1, unofficial]. Both are initialized to zero before copying [S1, unofficial]. The source implies a linear index calculation mapping original indices to padded indices while preserving the spatial origin [S1, unofficial].

**Steps:**
1. **Check Power-of-Two:** Determine if $sx, sy, sz$ are powers of two [S1, unofficial].
2. **Compute Ceiling:** If any dimension is not a power of two, compute the next power of two for each: $nx = \text{nextPow2}(sx)$, $ny = \text{nextPow2}(sy)$, $nz = \text{nextPow2}(sz)$ [S1, unofficial].
3. **Allocate Buffers:** Allocate `newdata0` of size $nx \times ny \times nz \times nelts$ and `newgrad` of size $nx \times ny \times nz \times 3$ [S1, unofficial]. Initialize all elements to zero [S1, unofficial].
4. **Copy Data:** Copy the original data `d0` (from `currentData`) into `newdata0` at the corresponding indices [S1, unofficial].
5. **Update Dimensions:** Set $sx = nx$, $sy = ny$, $sz = nz$ [S1, unofficial].
6. **Scale Physical Spacings:** Adjust the physical size parameters using the formula: $xfSize \times= nx / xiSize$, $yfSize \times= ny / yiSize$, $zfSize \times= nz / ziSize$ [S1, unofficial].
7. **Update Tracking & Assignment:** Set $xiSize = sx$, $yiSize = sy$, $ziSize = sz$ [S1, unofficial]. Assign `volumes[i].currentData = volumes[i].dbData[i] = newdata0` and `volumes[i].currentGrad = volumes[i].dbGrad[i] = newgrad` [S1, unofficial].

**Parameters:**
- `nelts`: Number of elements per voxel (e.g., 1 for scalar, 3 for gradient) [S1, unofficial].

**Edge Cases and Pitfalls:**
- The source implementation's `isPow2` function uses floating-point division (`tmp = sz/2.0`) and loops until `tmp <= 1.0`, checking `tmp != 1.0` [S1, unofficial]. This is numerically fragile for large integers but works for typical volume sizes [S1, unofficial].
- The source code contains a bug where it checks `!isPow2(sx)` three times instead of checking $sx$, $sy$, and $sz$ [S1, unofficial]. This means non-power-of-two Y or Z dimensions will not trigger padding [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def next_pow2(n):
    """Returns the smallest power of 2 >= n."""
    if n <= 0:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p

def power_of_2_ceiling_padding(current_data, current_grad, sx, sy, sz, nelts, xf_size, yf_size, zf_size, xi_size, yi_size, zi_size):
    """
    Pads volume data to next power of 2 dimensions per [S1, unofficial].
    
    Args:
        current_data: 1D array of size sx * sy * sz * nelts
        current_grad: 1D array of size sx * sy * sz * 3
        sx, sy, sz: Original dimensions
        nelts: Elements per voxel
        xf_size, yf_size, zf_size: Physical size parameters
        xi_size, yi_size, zi_size: Original dimension tracking variables
        
    Returns:
        new_data, new_grad, new_sx, new_sy, new_sz, new_xf_size, new_yf_size, new_zf_size, new_xi_size, new_yi_size, new_zi_size
    """
    # Step 1 & 2: Check and compute new dimensions
    nx = next_pow2(sx)
    ny = next_pow2(sy)
    nz = next_pow2(sz)
    
    # If already power of 2, dimensions remain unchanged
    if nx == sx and ny == sy and nz == sz:
        return current_data, current_grad, sx, sy, sz, xf_size, yf_size, zf_size, xi_size, yi_size, zi_size

    # Step 3: Allocate and initialize buffers to zero
    new_data_size = nx * ny * nz * nelts
    new_grad_size = nx * ny * nz * 3
    new_data = [0.0] * new_data_size
    new_grad = [0.0] * new_grad_size
    
    # Step 4: Copy original data to new buffer at corresponding indices
    for z in range(sz):
        for y in range(sy):
            for x in range(sx):
                old_data_idx = ((z * sy + y) * sx + x) * nelts
                new_data_idx = ((z * ny + y) * nx + x) * nelts
                for c in range(nelts):
                    new_data[new_data_idx + c] = current_data[old_data_idx + c]
                
                old_grad_idx = ((z * sy + y) * sx + x) * 3
                new_grad_idx = ((z * ny + y) * nx + x) * 3
                for g in range(3):
                    new_grad[new_grad_idx + g] = current_grad[old_grad_idx + g]

    # Step 5: Update dimensions
    new_sx, new_sy, new_sz = nx, ny, nz
    
    # Step 6: Scale physical spacings: xfSize *= sx/xiSize
    new_xf_size = xf_size * (new_sx / xi_size)
    new_yf_size = yf_size * (new_sy / yi_size)
    new_zf_size = zf_size * (new_sz / zi_size)
    
    # Step 7: Update tracking variables
    new_xi_size, new_yi_size, new_zi_size = new_sx, new_sy, new_sz
    
    return new_data, new_grad, new_sx, new_sy, new_sz, new_xf_size, new_yf_size, new_zf_size, new_xi_size, new_yi_size, new_zi_size
```

## Operating characteristics
- **Time Complexity:** $O(nx \cdot ny \cdot nz)$ for allocation and zero-initialization, plus $O(sx \cdot sy \cdot sz)$ for copying [S1, unofficial].
- **Memory Complexity:** Increases by a factor of $\frac{nx \cdot ny \cdot nz}{sx \cdot sy \cdot sz}$ [S1, unofficial]. For dimensions just above a power of two, this can be up to $8\times$ the original memory usage (e.g., $129 \to 256$) [S1, unofficial].
- **Strengths:** Ensures compatibility with hardware requiring power-of-two textures [S1, unofficial]. Simple to implement [S1, unofficial].
- **Limitations:** Significant memory overhead for non-power-of-two volumes [S1, unofficial]. The source implementation's floating-point `isPow2` check is numerically fragile for large integers [S1, unofficial]. The bug in checking only $sx$ is a critical pitfall in the reference implementation [S1, unofficial].

## Background
This method is part of the preprocessing pipeline in the Simian Spacemonkey volume rendering system [S1, unofficial]. It addresses texture hardware constraints or specific rendering algorithms that mandate power-of-two dimensions [S1, unofficial].

## Sources
[S1] ouyting/simian-spacemonkey, https://github.com/ouyting/simian-spacemonkey, fetched 2026-10-27 (unofficial)
