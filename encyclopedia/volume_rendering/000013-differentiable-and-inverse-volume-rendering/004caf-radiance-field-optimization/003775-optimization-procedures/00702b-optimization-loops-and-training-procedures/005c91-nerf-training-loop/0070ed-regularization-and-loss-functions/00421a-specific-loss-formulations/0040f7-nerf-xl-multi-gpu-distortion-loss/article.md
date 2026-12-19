# NeRF-XL Multi-GPU Distortion Loss

Also called: Distributed Distortion Loss, Multi-GPU Distortion Aggregation

## Overview
The NeRF-XL Multi-GPU Distortion Loss is a distributed algorithm for computing the distortion regularization term in neural radiance field optimization across multiple GPUs [S1]. It aggregates local geometric moments from all GPUs into a global loss value, ensuring mathematical equivalence to a centralized implementation for scalable training on large-scale captures [S1].

## How it works
The distortion loss $\mathcal{L}_{dist}$ penalizes the variance of the depth distribution along a ray, encouraging the network to represent geometry as sharp surfaces rather than thick volumes [S1]. In a distributed setting, a ray is segmented into chunks, each processed by a specific GPU $k$ [S1]. The algorithm aggregates local contributions from all GPUs $i \in \{1, \dots, N\}$ into a global loss value computed on the $k$-th GPU [S1].

### Inputs and Outputs
**Inputs:**
*   $T_{k \to k+1}$: Local transmittance from the start of the segment on GPU $k$ to its end [S1].
*   $C_{k \to k+1}$: Local accumulated color contribution, gathered alongside distortion statistics for rendering context [S1].
*   $A_{k \to k+1}$: Local auxiliary term for the segment on GPU $k$ [S1].
*   $D_{k \to k+1}$: Local depth moment for the segment on GPU $k$ [S1].
*   $L_{k \to k+1}$: Local distortion loss contribution for the segment on GPU $k$ [S1].
*   $I = \{i_1, i_2, \dots, i_N\}$: A permutation of GPU indices representing the processing order of ray segments [S1].

**Outputs:**
*   $L_{1 \to N+1}$: The global distortion loss for the entire ray [S1].

### Data Structures
The algorithm maintains four global scalar accumulators per ray, initialized on the $k$-th GPU:
1.  $T_{1 \to i}$: Global transmittance up to segment $i$ [S1].
2.  $A_{1 \to i}$: Global auxiliary depth moment up to segment $i$ [S1].
3.  $D_{1 \to i}$: Global second-order depth moment up to segment $i$ [S1].
4.  $L_{1 \to N+1}$: Global accumulated distortion loss [S1].

### Steps
1.  **Initialization**: On GPU $k$, initialize $T_{1 \to i} \leftarrow 1$, $A_{1 \to i} \leftarrow 0$, $D_{1 \to i} \leftarrow 0$, and $L_{1 \to N+1} \leftarrow 0$ [S1].
2.  **Iteration**: Loop through segment indices $s$ from $1$ to $N$, setting $i \leftarrow I[s]$ [S1].
3.  **Data Gathering**: If $i \neq k$, gather $T_{i \to i+1}$ and $C_{i \to i+1}$ from GPU $i$ with automatic differentiation disabled, and gather $A_{i \to i+1}$, $D_{i \to i+1}$, and $L_{i \to i+1}$ using a specialized communication routine [S1]. *(Note: The source notation $A_{i \to k+1}$ is a typo for $A_{i \to i+1}$, representing the local segment's auxiliary value)* [S1].
4.  **Cross-Term Calculation**: Compute the intermediate cross-term $S_{1 \to i}$ accounting for interactions between the current segment and previous segments: $S_{1 \to i} \leftarrow D_{i \to i+1} \cdot A_{1 \to i} - A_{i \to i+1} \cdot D_{1 \to i}$ [S1]. *(Note: The source uses subscript $k$ in $D_{k \to k+1}$ and $A_{k \to k+1}$, but it refers to the current segment's local values on GPU $i$)* [S1].
5.  **Loss Update**: Update the global loss: $L_{1 \to N+1} \leftarrow L_{1 \to N+1} + T_{1 \to i} \cdot L_{i \to i+1} + T_{1 \to i} \cdot S_{1 \to i}$ [S1].
6.  **Accumulator Update**: Update global moments: $A_{1 \to i} \leftarrow A_{1 \to i} + T_{1 \to i} \cdot A_{i \to i+1}$ and $D_{1 \to i} \leftarrow D_{1 \to i} + T_{1 \to i} \cdot D_{i \to i+1}$ [S1].
7.  **Transmittance Update**: Update global transmittance: $T_{1 \to i} \leftarrow T_{1 \to i} \cdot T_{i \to i+1}$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gather_from_gpu(target_gpu_id):
    """Simulates inter-GPU communication to fetch segment statistics."""
    # In practice, this uses NCCL or similar collective communication.
    pass

def compute_distortion_loss(gpu_id, local_T, local_A, local_D, local_L, segment_order):
    """
    Computes the global distortion loss for a ray distributed across multiple GPUs.
    Matches Algorithm 2 from the source, with corrected notation (k -> i) for current segment.
    """
    T_global = 1.0
    A_global = 0.0
    D_global = 0.0
    L_global = 0.0

    for i in segment_order:
        if i != gpu_id:
            seg_T, seg_A, seg_D, seg_L = gather_from_gpu(i)
        else:
            seg_T, seg_A, seg_D, seg_L = local_T, local_A, local_D, local_L

        # Cross-term between current segment and accumulated history
        S = seg_D * A_global - seg_A * D_global

        # Update global loss
        L_global += T_global * (seg_L + S)

        # Update global accumulators
        A_global += T_global * seg_A
        D_global += T_global * seg_D
        T_global *= seg_T

    return L_global
```

### Parameters and Edge Cases
*   **Precision**: The accumulation of $A$ and $D$ can suffer from precision loss if the ray spans a large depth range; using double precision for accumulators is recommended [G].
*   **Boundaries**: The algorithm assumes the ray segments are contiguous and cover the entire integration range; gaps or overlaps in the segmentation will lead to incorrect transmittance propagation [G].
*   **Degenerate Input**: If $T_{i \to i+1} = 0$ (fully opaque segment), the subsequent segments' contributions are zeroed out by the transmittance update, which is correct behavior [G].

## Operating characteristics
*   **Time Complexity**: $O(N)$ per ray, where $N$ is the number of GPUs, requiring constant arithmetic and one communication step per segment [S1].
*   **Memory Complexity**: $O(1)$ per ray for the four scalar accumulators, plus local segment storage on each GPU [G].
*   **Performance**: Scales linearly with GPU count; validated on captures up to 25km² using 64 GPUs, processing billions of pixels [S1].
*   **Strengths**: Enables training on scenes exceeding single-GPU memory, maintaining mathematical equivalence to centralized distortion loss [S1].
*   **Limitations**: Requires per-ray synchronization across GPUs; communication overhead increases with GPU count or low bandwidth [S1].

## Background
The NeRF-XL Multi-GPU Distortion Loss was introduced in "NeRF-XL: Scaling NeRFs with Multiple GPUs" [S1]. It addresses scalability for city-scale captures by distributing ray processing, with the distortion loss regularization being essential for producing sharp surfaces in the density field [S1].

## Sources
[S1] NeRF-XL: Scaling NeRFs with Multiple GPUs, https://doi.org/10.1007/978-3-031-73195-2_6, fetched 2026-10-26
