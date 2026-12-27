# Occupancy Voxel Creation
## Overview
Occupancy Voxel Creation converts a continuous density matrix into a discrete boolean occupancy mask and identifies fully occupied 2x2x2 blocks via 3D convolution [S1, unofficial]. It reduces the reconstruction domain to significant voxels by filtering out sparse or low-density regions [S1, unofficial].
## How it works
**Inputs:**
- `density_mat`: A 3D array of shape $(H, W, D)$ containing density values [S1, unofficial].
**Outputs:**
- `mask`: A boolean 3D array of shape $(H, W, D)$ indicating the top-left corner of each fully occupied 2x2x2 block [S1, unofficial].
**Data Structures:**
- `occupancy_mat`: Boolean array of shape $(H, W, D)$ where values $>0$ are $1$ and others are $0$ [S1, unofficial].
- `data`: Tensor for convolution, shape $(1, H, W, D, 1)$ [S1, unofficial].
- `kernel`: 3D kernel of ones, shape $(2, 2, 2, 1, 1)$ [S1, unofficial].
**Steps:**
1. **Binary Conversion:** Convert `density_mat` to `occupancy_mat` where any value greater than 0 is set to 1 [S1, unofficial].
   $$ \text{occupancy\_mat}[i,j,k] = \begin{cases} 1 & \text{if } \text{density\_mat}[i,j,k] > 0 \\ 0 & \text{otherwise} \end{cases} $$
2. **Reshape for Convolution:** Add batch and channel dimensions to `occupancy_mat` to form `data` [S1, unofficial].
   $$ \text{data} = \text{occupancy\_mat}[None, :, :, :, None] $$
3. **Define Kernel:** Create a 2x2x2 kernel of ones [S1, unofficial].
   $$ \text{kernel} = \mathbf{1}_{2 \times 2 \times 2} $$
4. **Convolution:** Perform a 3D convolution with stride 1 and 'SAME' padding [S1, unofficial].
   $$ \text{out} = \text{data} * \text{kernel} $$
   The output shape is $(1, H, W, D, 1)$ [S1, unofficial].
5. **Mask Extraction:** Create a boolean mask where the convolution output equals 8, indicating all 8 voxels in the 2x2x2 block are occupied [S1, unofficial].
   $$ \text{mask}[i,j,k] = (\text{out}[0,i,j,k,0] == 8) $$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import jax.numpy as jnp
from jax.lax import conv_general_dilated

def create_occupancy_voxels(density_mat):
    """
    Converts a density matrix to an occupancy mask of fully occupied 2x2x2 blocks.
    
    Args:
        density_mat: np.ndarray of shape (H, W, D) with density values.
        
    Returns:
        mask: np.ndarray of boolean, shape (H, W, D), True where 2x2x2 block is fully occupied.
    """
    # Step 1: Convert density to binary occupancy
    occupancy_mat = (density_mat > 0).astype(np.float32)
    
    # Step 2: Reshape for JAX convolution
    data = occupancy_mat[None, :, :, :, None]
    
    # Step 3: Define 2x2x2 kernel of ones
    kernel = jnp.ones([2, 2, 2])[:, :, :, jnp.newaxis, jnp.newaxis]
    
    # Step 4: Perform convolution
    out = conv_general_dilated(
        data, 
        kernel, 
        window_strides=(1, 1, 1), 
        padding='SAME', 
        lhs_dilation=(1, 1, 1), 
        rhs_dilation=(1, 1, 1), 
        dimension_numbers=('NHWC', 'HWIO', 'NHWC')
    )
    
    # Step 5: Extract mask where sum is 8 (all 8 voxels occupied)
    mask = np.array(out.squeeze() == 8)
    
    return mask
```
**Parameters:**
- `density_mat`: Input density field [S1, unofficial].
**Edge Cases:**
- **Zero Density:** If all densities are 0, the mask is all False [S1, unofficial].
- **Boundary Conditions:** 'SAME' padding extends the grid with zeros, so a 2x2x2 block at the edge will contain fewer than 8 occupied voxels and will not be marked [S1, unofficial].
- **Precision:** Floating point comparisons `> 0` are used; very small positive densities are treated as occupied [S1, unofficial].
## Subtopics

### [Mark Invisible Cells](4648-mark-invisible-cells.md)
Filters non-zero voxels using multi-view pixel intensity products. It sets apart from additive or algebraic initialization methods by using the product of pixel intensities across multiple views to determine voxel significance. Choose it when isolating non-zero voxels in sparse volume reconstruction via calibration mapping.

### [Occupancy Grid Filling](6913-occupancy-grid-filling.md)
Fills interior regions of the occupancy grid by identifying the "outside" label and setting background labels to occupied. It sets apart from other filling methods by preserving original non-zero data attached to occupied voxels. Choose it when enclosed voids must be treated as solid while retaining attached attributes.

## Operating characteristics
Time and memory complexity are Not given in the sources [S1, unofficial]. Measured performance, scaling, strengths, limitations, and usage conditions are Not given in the sources [S1, unofficial].
## Background
Origin and development history are Not given in the sources [S1, unofficial].
## Sources
[S1] szat/Jax-Volumetric-Renderer, https://github.com/szat/Jax-Volumetric-Renderer, fetched 2026-10-27 (unofficial)
