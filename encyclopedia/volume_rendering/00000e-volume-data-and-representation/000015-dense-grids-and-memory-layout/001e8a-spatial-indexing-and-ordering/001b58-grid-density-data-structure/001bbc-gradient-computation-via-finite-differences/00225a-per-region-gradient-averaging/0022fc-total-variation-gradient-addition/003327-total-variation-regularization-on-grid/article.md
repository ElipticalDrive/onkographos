# Total Variation Regularization on Grid

Also called: DVGO Density Total Variation, TV Regularization, TV Regularizer

## Overview
Total Variation (TV) regularization on a grid adds a gradient-based penalty to density or feature grids during optimization to encourage piecewise constant solutions and reduce noise [S1, unofficial][S3]. The method computes the gradient of the TV loss with respect to the grid embeddings and accumulates it into the parameter buffer [S2, unofficial]. Source [S3] defines the TV loss as the sum of L2 norms of the gradient vectors across SDF and DDF feature grids, rather than an L1 norm [S3].

## How it works
**Inputs and Outputs:**
- **Input:** Hash or dense grid embeddings, a scalar weight for the TV loss, grid resolution, world size dimensions, and a batch of input coordinates [S2, unofficial].
- **Output:** Updated gradient buffer for the grid embeddings [S2, unofficial].

**Data Structures:**
- **Grid Embeddings:** A 1D array or tensor of size $N \times C$, where $N$ is the number of grid cells (or hash entries) and $C$ is the channel dimension (embedding size) [S2, unofficial].
- **Hash Map:** A mapping from 3D coordinates to grid indices, used for sparse grids [S2, unofficial].
- **Gradient Buffer:** A 1D array of size $N \times C$, initialized to zero, accumulating gradients [S2, unofficial].

**Parameters:**
- **weight:** Scalar weight for the total variation loss [S2, unofficial].
- **resolution:** The side length of the grid or derived from the world size [S1, unofficial][S2, unofficial].
- **N_THREAD:** Number of threads per block for the CUDA kernel launch. Default is 512 [S2, unofficial].
- **align_corners:** Boolean flag determining coordinate alignment. If true, coordinates are centered on pixels; if false, they are centered on boundaries [S2, unofficial].
- **epsilon:** Small constant for numerical stability in normalization. Value is $10^{-9}$ [S2, unofficial].

**Steps:**
1. **Weight Scaling:** Scale the input weight by the maximum dimension of the world size divided by 128 [S1, unofficial]. Let this scaled weight be $W_{scaled}$.
2. **Kernel Launch:** Launch kernel `kernel_grad_tv` with $N_{THREAD} = 512$ threads per block [S2, unofficial]. The block dimensions are calculated as $blocks.x = \lceil B / N_{THREAD} \rceil$ and $blocks.y = L$, where $B$ is the batch size or number of samples, and $L$ is the number of grid levels or dimensions [S2, unofficial].
3. **Coordinate Calculation:** For each sample and dimension $d \in \{0, 1, 2\}$: Calculate continuous position $pos[d] = inputs[d] \times scale + (align\_corners ? 0.0f : 0.5f)$ [S2, unofficial]. Calculate integer grid position $pos\_grid[d] = \lfloor pos[d] \rfloor$ [S2, unofficial].
4. **Hash Index Calculation:** Compute the base hash index for the current grid cell using `get_grid_index<D, C>(gridtype, align_corners, 0, hashmap_size, resolution, pos_grid)` [S2, unofficial].
5. **Gradient Accumulation Loop:** For each dimension $d$: Initialize accumulators $results[ch] = 0$ and $idelta[ch] = 0$ for all channels $ch$ [G]. Right Neighbor: If $cur\_d < resolution$, increment $pos\_grid[d]$ by 1, calculate $index\_right$ using the updated position, and for each channel $ch$ accumulate $grad\_val = grid[index + ch] - grid[index\_right + ch]$ into $results[ch]$ and $idelta[ch]$ [S2, unofficial]. Decrement $pos\_grid[d]$ by 1 to restore position [G]. Left Neighbor: If $cur\_d > 0$, decrement $pos\_grid[d]$ by 1, calculate $index\_left$ using the updated position, and for each channel $ch$ accumulate $grad\_val = grid[index + ch] - grid[index\_left + ch]$ into $results[ch]$ and $idelta[ch]$ [S2, unofficial]. Increment $pos\_grid[d]$ by 1 to restore position [G].
6. **Weight Calculation:** Compute the per-dimension weight $w = \frac{weight}{2 \times D}$, where $D$ is the number of dimensions (typically 3) [S2, unofficial].
7. **Atomic Write:** For each channel $ch$, update the global gradient buffer using $grad[index + ch] \leftarrow grad[index + ch] + w \cdot results[ch] \cdot \frac{1}{\sqrt{idelta[ch] + 10^{-9}}}$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_tv_gradient(grid, inputs, resolution, world_size, weight, align_corners=True, epsilon=1e-9):
    """
    Computes and accumulates Total Variation regularization gradients into the grid.
    
    Args:
        grid: 1D array of shape (N, C) containing grid embeddings.
        inputs: 1D array of shape (B, 3) containing input coordinates.
        resolution: int, side length of the grid.
        world_size: tuple of 3 ints, dimensions of the world.
        weight: float, scalar weight for TV loss.
        align_corners: bool, coordinate alignment flag.
        epsilon: float, numerical stability constant.
        
    Returns:
        grad: 1D array of shape (N, C) with accumulated gradients.
    """
    B, _ = inputs.shape
    N, C = grid.shape
    grad = [0.0] * (N * C)
    
    # Step 1: Scale weight
    max_dim = max(world_size)
    scaled_weight = weight * (max_dim / 128.0) [S1, unofficial]
    
    D = 3
    w = scaled_weight / (2 * D) [S2, unofficial]
    
    # Standard hash grid index calculation [G]
    def compute_hash_index(pos, hashmap_size):
        h = pos[0] * 73856093 ^ pos[1] * 19349663 ^ pos[2] * 83492791
        return h % hashmap_size

    for b in range(B):
        inputs_b = inputs[b]
        
        # Step 3: Coordinate Calculation
        pos = [0.0, 0.0, 0.0]
        pos_grid = [0, 0, 0]
        for d in range(3):
            pos[d] = inputs_b[d] * (max_dim / 128.0) + (0.0 if align_corners else 0.5) [S2, unofficial]
            pos_grid[d] = int(pos[d]) if pos[d] >= 0 else int(pos[d]) - 1 # floorf equivalent [G]
            
        # Step 4: Hash Index Calculation
        index = compute_hash_index(pos_grid, N) [G]
        
        # Step 5: Gradient Accumulation Loop
        for d in range(3):
            results = [0.0] * C
            idelta = [0.0] * C
            
            # Right Neighbor
            if pos_grid[d] < resolution: [S2, unofficial]
                pos_grid[d] += 1
                index_right = compute_hash_index(pos_grid, N) [G]
                for ch in range(C):
                    grad_val = grid[index * C + ch] - grid[index_right * C + ch]
                    results[ch] += grad_val
                    idelta[ch] += grad_val ** 2
                pos_grid[d] -= 1 # Restore position [G]
                
            # Left Neighbor
            if pos_grid[d] > 0: [S2, unofficial]
                pos_grid[d] -= 1
                index_left = compute_hash_index(pos_grid, N) [G]
                for ch in range(C):
                    grad_val = grid[index * C + ch] - grid[index_left * C + ch]
                    results[ch] += grad_val
                    idelta[ch] += grad_val ** 2
                pos_grid[d] += 1 # Restore position [G]
                
            # Step 7: Atomic Write
            for ch in range(C):
                norm_factor = 1.0 / (idelta[ch] + epsilon) ** 0.5
                grad[index * C + ch] += w * results[ch] * norm_factor [S2, unofficial]
                
    return grad
```

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** The algorithm checks `cur_d < resolution` and `cur_d > 0` to avoid out-of-bounds access for neighbors [S2, unofficial].
- **Zero Gradient:** If `idelta[ch]` is zero (no difference with neighbors), the normalization factor becomes $1/\sqrt{\epsilon}$, preventing division by zero [S2, unofficial].
- **Precision:** Using `float32` for grid embeddings may lead to precision issues in gradient accumulation for large scenes; `float64` is recommended for the gradient buffer if memory permits [G].

## Subtopics

### Tikhonov Regularization on Grid
A variant that applies a first-order smoothness regularizer (L2 norm of gradients) to the learned density grid [S4, unofficial]. It minimizes the squared differences along each axis (longitude, latitude, radius) rather than the absolute differences [S4, unofficial]. Parameters: directional weights $\lambda_{lon}=\lambda_{lat}=\lambda_{r}=1$, and total loss coefficient $\lambda_{smooth}=10.0$ [S4, unofficial]. Formula: $L_R = \lambda_{lon} \langle (\Delta_{lon} g)^2 \rangle + \lambda_{lat} \langle (\Delta_{lat} g)^2 \rangle + \lambda_{r} \langle (\Delta_{r} g)^2 \rangle$ [S4, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Encourages piecewise constant solutions, reducing noise and artifacts in learned shapes [S3]. Effective for SDF and DDF feature grids [S3].
- **Limitations:** May oversmooth fine details if the weight is too high.
- **When to Use:** When noise reduction and sharp edges are desired in the density or feature grid [S3].
- **When Not to Use:** Not given in the sources.

## Background
Total Variation regularization is applied to SDF and DDF feature grids in neural volume rendering to enforce small gradients and reduce noise in learned shapes [S3]. It is used in methods like DVGO and Track-SDF [S1, unofficial][S3].

## Sources
[S1] sjtuytc/UnboundedNeRFPytorch, https://github.com/sjtuytc/UnboundedNeRFPytorch, fetched 2026-10-26 (unofficial)
[S2] Fictionarry/DNGaussian, https://github.com/Fictionarry/DNGaussian, fetched 2026-10-27 (unofficial)
[S3] FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions, https://www.youtube.com/watch?v=Qj0ymDlRYZs, fetched 2026-10-30
[S4] Image Fidelity is Not Field Fidelity: Joint Thermodynamic Reconstruction and Error Localization in Neural Tomography, https://doi.org/10.48550/arxiv.2609.28868, fetched 2026-10-26 (unofficial)
