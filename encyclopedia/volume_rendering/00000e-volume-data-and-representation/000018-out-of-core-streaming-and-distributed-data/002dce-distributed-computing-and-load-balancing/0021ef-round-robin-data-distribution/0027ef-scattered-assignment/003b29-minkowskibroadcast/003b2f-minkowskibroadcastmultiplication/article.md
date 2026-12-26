# MinkowskiBroadcastMultiplication

Also called: BroadcastMultiplication, MinkowskiBroadcastBase with BroadcastMode.ELEMENTWISE_MULTIPLICATION

## Overview
MinkowskiBroadcastMultiplication broadcasts a reduced global feature vector to all active coordinates of a sparse tensor by multiplying it element-wise with the input features [S1, unofficial]. It solves the problem of applying global context (e.g., from global pooling) to local sparse features without altering the coordinate structure [S1, unofficial]. It builds on [MinkowskiBroadcast](8927-minkowskibroadcast.md) and differs from [MinkowskiBroadcastAddition](8928-minkowskibroadcastaddition.md) (which adds the global vector) and [MinkowskiBroadcastConcatenation](8933-minkowskibroadcastconcatenation.md) (which concatenates the global vector) by performing element-wise multiplication [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A `SparseTensor` with features $\mathbf{x}_1$ and a coordinate map key [S1, unofficial].
- **Input Glob:** A `SparseTensor` with features $\mathbf{x}_2$ reduced to the origin [S1, unofficial].
- **Output:** A `SparseTensor` with the same coordinate map key as the input, containing the multiplied features [S1, unofficial].

**Data Structures:**
- `SparseTensor`: Contains a feature tensor and a `coordinate_map_key` [S1, unofficial].
- `CoordinateManager`: Provides batch indices and row offsets via `origin_map` [S1, unofficial].
- `BroadcastMode`: Enum constant `ELEMENTWISE_MULTIPLICATION` selects the operation [S1, unofficial].

**Numbered Steps:**
1. Initialize the operation with `BroadcastMode.ELEMENTWISE_MULTIPLICATION` [S1, unofficial].
2. Retrieve the batch indices and row offsets for the input coordinates from the `coordinate_manager` using `origin_map(input.coordinate_map_key)` [S1, unofficial].
3. Allocate an output feature tensor of shape `[len(input), input_glob.size()[1]]` [S1, unofficial].
4. For each batch index $b$ and corresponding row offsets `rows`: extract the global feature vector $\mathbf{x}_2$ from `input_glob.F[b]`, assign it to the output positions, then multiply element-wise with the input features $\mathbf{x}_1$ at those positions [S1, unofficial].
5. Return a new `SparseTensor` with the computed features and the input's `coordinate_map_key` [S1, unofficial].

**Formula:**
$$ \mathbf{y}_\mathbf{u} = \mathbf{x}_{1, \mathbf{u}} \times \mathbf{x}_2 \quad \text{for} \quad \mathbf{u} \in \mathcal{C}^\text{in} $$
Where:
- $\mathbf{y}_\mathbf{u}$ is the output feature vector at coordinate $\mathbf{u}$ [S1, unofficial].
- $\mathbf{x}_{1, \mathbf{u}}$ is the input feature vector at coordinate $\mathbf{u}$ [S1, unofficial].
- $\mathbf{x}_2$ is the global feature vector reduced to the origin [S1, unofficial].
- $\times$ denotes element-wise multiplication [S1, unofficial].
- $\mathcal{C}^\text{in}$ is the set of input coordinates [S1, unofficial].

**Parameters:**
- `operation_type`: Set to `BroadcastMode.ELEMENTWISE_MULTIPLICATION` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def minkowski_broadcast_multiplication(input_features, input_glob_features, batch_indices, batch_rows, coordinate_map_key):
    """
    Broadcasts reduced global features to all input coordinates by multiplying them element-wise.
    
    Args:
        input_features: Array of shape [N, C] containing x1.
        input_glob_features: Array of shape [B, C] containing x2 reduced to origin.
        batch_indices: List of batch IDs.
        batch_rows: List of arrays, each containing row indices for the corresponding batch.
        coordinate_map_key: Key for the output coordinate map.
        
    Returns:
        Tuple of (output_features, coordinate_map_key).
    """
    # Allocate output feature tensor of the same size as input features [G]
    output_features = input_features.copy()
    
    # Iterate over batches
    for b, rows in zip(batch_indices, batch_rows):
        # Extract the global feature vector x2 for batch b [S1, unofficial]
        global_feat = input_glob_features[b]
        
        # Multiply input features x1 at rows element-wise with global feat x2 [S1, unofficial]
        output_features[rows] = input_features[rows] * global_feat
        
    # Return output features and input coordinate map key [S1, unofficial]
    return output_features, coordinate_map_key
```

**Edge Cases and Pitfalls:**
- **Dimension Mismatch:** The number of channels in `input_glob_features` must match the number of channels in `input_features` [G].
- **Empty Input:** If the input sparse tensor has no active coordinates, the output should also be empty [G].
- **Batch Indexing:** Ensure that `batch_indices` and `batch_rows` correctly map to the global features, which are typically reduced to the origin per batch [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N \cdot C)$, where $N$ is the number of active coordinates and $C$ is the number of channels [G].
- **Memory Complexity:** $O(N \cdot C)$ for the output features [G].
- **Strengths:** Efficiently applies global context to sparse data without increasing the dimensionality or changing the coordinate structure [S1, unofficial].
- **Limitations:** Requires the global features to be pre-computed and reduced to the origin [S1, unofficial].
- **When to Use:** When global context needs to modulate local features multiplicatively [S1, unofficial].

## Background
The operation is documented in the VolSplat repository [S1, unofficial]. It is typically used in conjunction with global pooling layers to incorporate global scene information into local sparse feature representations [S1, unofficial].

## Sources
[S1] VolSplat, https://github.com/ziplab/VolSplat, fetched 2026-10-27 (unofficial)
[S2] VoLoDSplat, https://github.com/pulangk97/VoLoDSplat, fetched 2026-10-27 (unofficial)
