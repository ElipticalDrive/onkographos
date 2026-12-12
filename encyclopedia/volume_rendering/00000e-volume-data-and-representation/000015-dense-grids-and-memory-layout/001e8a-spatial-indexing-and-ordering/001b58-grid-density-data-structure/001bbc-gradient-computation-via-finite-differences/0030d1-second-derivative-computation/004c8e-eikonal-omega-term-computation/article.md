# Eikonal Omega Term Computation

Also called: Double backprop for Eikonal term, Second-order dOmega

## Overview
Computes the gradient of the Eikonal constraint term with respect to the hash grid encoding features, supporting two backpropagation implementations: double backprop and second-order dOmega [S1, unofficial]. It operates on a sparse hash grid feature table within a tetrahedral interpolation framework, differing from dense-grid second-derivative methods by using coordinate hashing and tetrahedral decomposition [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   $x_{pre}$: Input coordinates tensor [S1, unofficial].
*   $feature\_table$: Hash grid feature tensor [S1, unofficial].
*   $resolutions$: Array of grid resolutions for each level [S1, unofficial].
*   $cube\_vertices$: Array of cube vertex indices [S1, unofficial].
*   $tetrahedra\_index$: Array mapping a selected tetrahedron index to its 4 vertex indices [S1, unofficial].
*   $prime\_factors$: Array of three prime numbers used for hashing [S1, unofficial].
*   $g\_de$: Gradient tensor related to the encoding output, carrying the upstream gradient [S1, unofficial].
*   $alpha\_dn$: Scaling factor tensor for the Eikonal term [S1, unofficial].
*   $z\_dalpha\_dx\_de$: Optional tensor for second-order derivative information [S1, unofficial].

**Outputs:**
*   $grad\_feature\_table$: Gradient tensor with respect to $feature\_table$ [S1, unofficial].
*   All other gradients (coordinates, resolutions, etc.) are returned as None [S1, unofficial].

### Data Structures
*   **Hash Grid Feature Table**: 2D tensor storing features; its shape is preserved for gradient accumulation [S1, unofficial].
*   **Tetrahedral Decomposition**: Each voxel is decomposed into 6 tetrahedra; the `tetrahedra_index` array maps a selected tetrahedron index to its 4 vertex indices [S1, unofficial].
*   **Hashing**: Coordinates are hashed into the feature table using prime factors. The hash function is $h = (x \cdot p_0) \oplus (y \cdot p_1) \oplus (z \cdot p_2)$, where $p_0, p_1, p_2$ are prime factors and $\oplus$ is bitwise XOR [S1, unofficial]. The bucket index is $h \mod table\_size$ (or bitwise AND if $table\_size$ is a power of 2) [S1, unofficial].

### Steps
1.  **Forward Pass**: Save all input tensors ($x_{pre}, feature\_table, resolutions, cube\_vertices, tetrahedra\_index, prime\_factors, g\_de, alpha\_dn, z\_dalpha\_dx\_de$) to the autograd context [S1, unofficial]. Return a scalar zero tensor of the same device and dtype as $x_{pre}$ [S1, unofficial].
2.  **Backward Pass**: Retrieve saved tensors from context [S1, unofficial]. Compute the scalar gradient scale: $scale = grad\_out.item()$ [S1, unofficial]. Extract dimensions $N, L, F, table\_size$ [S1, unofficial]. Initialize $g\_feature\_table$ as a zero tensor of the same shape as $feature\_table$ [S1, unofficial].
3.  **Branch 1 (Double Backprop)**: If `_tetra_db_double` is available, check if $z\_dalpha\_dx\_de$ is empty; if so, set $z = \text{zeros}(N, L \times F)$, else $z = (z\_dalpha\_dx\_de \times scale).contiguous().float()$ [S1, unofficial]. Call `_tetra_db_double` with the prepared tensors and parameters [S1, unofficial].
4.  **Branch 2 (Second-Order dOmega)**: If `_tetra_db_double` is unavailable but `_tetra_db_second` is available, call `_tetra_db_second` with the prepared tensors and parameters [S1, unofficial].
5.  **Error Handling**: If neither implementation is available, raise a `RuntimeError` [S1, unofficial].
6.  **Return Gradients**: Return $grad\_x\_pre=None, grad\_feature\_table=g\_feature\_table$, and all other gradients as None [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def eikonal_omega_term_backward(grad_out, saved_tensors):
    # Unpack saved tensors from forward pass
    x_pre, feature_table, resolutions, cube_vertices, tetrahedra_index, prime_factors, g_de, alpha_dn, z_dalpha_dx_de = saved_tensors

    # Compute scalar gradient scale
    scale = float(grad_out.item())

    # Extract dimensions from saved tensors
    N = x_pre.shape[0]
    L = resolutions.shape[0]
    F = feature_table.shape[1] // L
    table_size = feature_table.shape[0]

    # Initialize gradient tensor with same shape as feature_table
    g_feature_table = zeros_like(feature_table)

    # Branch 1: Double backprop implementation
    if _tetra_db_double is not None:
        if z_dalpha_dx_de.numel() == 0:
            z = zeros((N, L * F), dtype=float32)
        else:
            z = (z_dalpha_dx_de * scale).contiguous().float()

        # External CUDA kernel: accumulates tetrahedral gradients into g_feature_table [S1, unofficial]
        _tetra_db_double(
            x_pre.contiguous().float(),
            feature_table.contiguous().float(),
            z,
            g_de.contiguous().float(),
            (alpha_dn * scale).contiguous().float(),
            resolutions.contiguous(),
            g_feature_table,
            N, L, F, table_size,
            cube_vertices.contiguous(),
            tetrahedra_index.contiguous(),
            prime_factors.contiguous()
        )
    # Branch 2: Second-order dOmega implementation
    elif _tetra_db_second is not None:
        # External CUDA kernel: computes second-order dOmega gradients [S1, unofficial]
        _tetra_db_second(
            x_pre.contiguous().float(),
            g_de.contiguous().float(),
            (alpha_dn * scale).contiguous().float(),
            resolutions.contiguous(),
            g_feature_table,
            N, L, F, table_size,
            cube_vertices.contiguous(),
            tetrahedra_index.contiguous(),
            prime_factors.contiguous()
        )
    else:
        raise RuntimeError("No Eikonal Omega Term implementation available")

    # Return gradients for autograd engine
    return None, g_feature_table, None, None, None, None, None, None, None, None, None

# Implementation of _tetra_db_double is in external CUDA kernels not provided in the sources.
# Implementation of _tetra_db_second is in external CUDA kernels not provided in the sources.
```

### Parameters
*   $x_{pre}$: Input coordinates tensor [S1, unofficial].
*   $g\_de$: Upstream gradient tensor [S1, unofficial].
*   $alpha\_dn$: Eikonal scaling factor tensor [S1, unofficial].
*   $z\_dalpha\_dx\_de$: Optional second-order derivative tensor [S1, unofficial].

### Edge Cases and Pitfalls
*   **Empty $z\_dalpha\_dx\_de$**: If the tensor is empty or has zero elements, it must be explicitly handled by initializing $z$ to zeros to avoid shape mismatches in the double backprop kernel [S1, unofficial].
*   **Boundary Handling**: The `pos_fract_resm1` function clamps grid coordinates to $[0, res-1]$, effectively using clamping at boundaries [S1, unofficial]. This may introduce artifacts at volume edges [G].
*   **Precision**: All tensor operations are cast to `float32` for kernel execution [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Performance**: Not given in the sources [S1, unofficial].
*   **Strengths**: Supports both first-order and second-order gradient computations [S1, unofficial].
*   **Limitations**: Not given in the sources [S1, unofficial].
*   **When to Use**: When training SDFs or neural radiance fields with Eikonal regularization using hash grid encodings [S1, unofficial].
*   **When Not to Use**: Not given in the sources [S1, unofficial].

## Background
The Eikonal Omega Term Computation is part of the TetraSDF framework, which uses tetrahedral decomposition for efficient and accurate SDF rendering [S1, unofficial]. The method was developed to support differentiable rendering with second-order derivatives, enabling more stable training of neural implicit representations [S1, unofficial].

## Sources
[S1] naver-ai/TetraSDF, https://github.com/naver-ai/TetraSDF, fetched 2026-10-27 (unofficial)
