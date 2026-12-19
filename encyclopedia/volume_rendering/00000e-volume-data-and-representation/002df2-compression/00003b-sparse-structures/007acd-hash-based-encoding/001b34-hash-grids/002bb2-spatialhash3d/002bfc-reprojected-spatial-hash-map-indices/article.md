# Reprojected Spatial Hash Map Indices

Also called: Temporal Reprojection of Hash Indices

## Overview
Reprojected Spatial Hash Map Indices is a temporal optimization for sparse volume rendering that reduces the latency and memory bandwidth costs of spatial hash lookups by reusing indices from the previous frame [S1, unofficial]. It solves the problem of high MMU activity and atomic operation overhead inherent in dynamic hash map updates by splitting the rendering pipeline into an index reprojection pass and a fullscreen shading pass [S1, unofficial]. Unlike [Perfect Spatial Hashing](8448-perfect-spatial-hashing.md), which relies on static perfect hashing, or [Hash Map-based Sparse Data Structure](18556-hash-map-based-sparse-data-structure.md), which may perform full lookups every frame, this method leverages temporal coherence to skip expensive atomic reads and writes when the scene state is stable [S1, unofficial].

## How it works
The method splits the rendering pipeline into an index reprojection pass and a fullscreen shading pass, reusing indices from the previous frame when history and checksums are valid [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** Current frame index (`uniforms.frame_index`), previous frame’s hash index texture, previous frame’s checksum texture, current g-buffer data, and the spatial hash function [S1, unofficial].
*   **Output:** A fullscreen hash index texture containing the valid hash indices for the current frame, ready for the subsequent RTAO pass [S1, unofficial].

**Data Structures:**
1.  **Hash Index Texture:** Stores the integer hash index for each pixel or cell [S1, unofficial].
2.  **Checksum Texture:** Stores a checksum to validate the integrity of the reprojected index [S1, unofficial].
3.  **Frame Counter Array:** An atomic array indexed by hash entry, storing the last frame index in which the entry was accessed or updated [S1, unofficial].
4.  **Touch Mask:** A constant bitmask used to distribute atomic updates over time [S1, unofficial].

**Parameters:**
*   **Touch Mask ($T$):** Derived from a period constant $P$ as $T = P - 1$ [S1, unofficial].
*   **Validity Check:** Requires both a valid history (non-zero index) and a matching checksum [S1, unofficial].

**Steps:**
1.  **Reproject:** For each pixel, retrieve the previous frame’s hash index and its checksum from the history textures [S1, unofficial].
2.  **Validate:** Compute the current hash index and its checksum [S1, unofficial]. Compare the previous checksum with the current checksum [S1, unofficial].
    *   If the previous checksum matches the current checksum and the previous index is valid, use the reprojected index [S1, unofficial].
    *   Otherwise, compute and use the new hash index [S1, unofficial].
3.  **Write:** Write the selected hash index to the current frame’s hash index texture [S1, unofficial].
4.  **Update Frame Counter (Conditional):** To reduce atomic traffic, update the frame counter only periodically based on the touch mask [S1, unofficial].
    *   Let $F_{curr}$ be the current global frame index.
    *   If $(F_{curr} \ \& \ T) == (h_{out} \ \& \ T)$, perform an atomic update on the frame counter for index $h_{out}$ [S1, unofficial].
    *   The update sets the frame counter to $F_{curr}$ using an atomic exchange operation [S1, unofficial].
5.  **Render:** Perform a fullscreen RTAO pass using the g-buffer and the hashmap index texture [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def atomic_exchange(array, index, new_value):
    """Standard GPU atomic operation: returns old value at array[index] and sets it to new_value."""
    old_value = array[index]
    array[index] = new_value
    return old_value

def reproject_hash_indices(frame_index, touch_mask, prev_hash_texture, prev_checksum_texture, current_coords, hash_function, frame_counters, output_texture):
    """
    Reprojects spatial hash map indices for a single pixel/cell.
    
    Args:
        frame_index (int): Current global frame counter.
        touch_mask (int): Bitmask for periodic atomic updates.
        prev_hash_texture (list): Hash indices from the previous frame.
        prev_checksum_texture (list): Checksums from the previous frame.
        current_coords (tuple): 2D/3D coordinates or pixel position to hash.
        hash_function (callable): Function returning (hash_index, checksum) from coords.
        frame_counters (list): Atomic array tracking last access frame per hash entry.
        output_texture (list): Texture to write the current frame's indices to.
        
    Returns:
        int: The valid hash index for the current frame.
    """
    # 1. Retrieve previous frame data
    h_prev = prev_hash_texture[current_coords]
    c_prev = prev_checksum_texture[current_coords]
    
    # 2. Compute current hash data
    h_curr, c_curr = hash_function(current_coords)
    
    # 3. Validate and select index
    if h_prev != 0 and c_prev == c_curr:
        h_out = h_prev
    else:
        h_out = h_curr
        
    # 4. Write to current frame texture
    output_texture[current_coords] = h_out
    
    # 5. Conditional atomic frame counter update
    # Scramble update phase using hash to spread updates
    if (frame_index & touch_mask) == (h_out & touch_mask):
        atomic_exchange(frame_counters, h_out, frame_index)
        
    return h_out
```

**Edge Cases and Pitfalls:**
*   **Invalid History:** If the previous frame’s index is invalid due to camera movement or scene change, the method falls back to computing the new hash index, incurring the full atomic cost for that pixel [S1, unofficial].
*   **Checksum Mismatch:** If the checksum does not match, the reprojected index is discarded, ensuring correctness at the cost of performance [S1, unofficial].
*   **Atomic Contention:** Although the touch mask reduces frequency, concurrent updates to the same hash entry can still cause contention, though less than per-frame updates [S1, unofficial].
*   **Precision:** The touch mask logic relies on bitwise operations; ensure the hash function produces indices with sufficient entropy to distribute updates evenly [S1, unofficial].

## Subtopics

### Vertex Reuse and Feature Caching
This variant, applied in contexts like CC-4DGS, separates spatial and temporal feature computation to avoid redundant hash lookups across frames [S2]. It identifies and merges duplicated spatial vertices into a unique set, computing spatial hash features once and caching them [S2]. For subsequent frames ($t > 0$), it reuses cached spatial features and evaluates only the time-dependent branch [S2]. This reduces the grid path rendering time to approximately 0.8 ms in steady state, compared to 1.8 ms for Swift4D’s hash-table lookup [S2]. However, end-to-end FPS may still lag behind highly optimized CUDA implementations (e.g., tiny-cuda-nn) due to reliance on standard PyTorch operations rather than architectural limitations [S2].

## Operating characteristics
*   **Time Complexity:** The reprojection step is $O(1)$ per pixel, avoiding the full hash map traversal or atomic update if the history is valid [S1, unofficial].
*   **Memory Complexity:** Requires storing additional textures for the previous frame’s hash indices and checksums, plus the atomic frame counter array [S1, unofficial].
*   **Performance:** On a Macbook Air (M2), the index pass duration was reduced from over 6 milliseconds to 2 milliseconds [S1, unofficial].
    *   **monu2.vox:** Average GPU walltime reduced from 6.46 ms to 5.88 ms (-9.01%) [S1, unofficial].
    *   **sponza-1024.vox:** Average GPU walltime reduced from 26.17 ms to 24.95 ms (-4.68%), with FPS increasing from 64.81 to 67.72 (+4.49%) [S1, unofficial].
*   **Memory Bandwidth:** Device Atomic Bytes Read dropped from 309.19 MiB to 4 KiB, and Device Atomic Bytes Written dropped from 617.13 MiB to 19.16 MiB [S1, unofficial].
*   **Strengths:** Significantly reduces MMU activity and atomic operation latency, which are major bottlenecks in dynamic hash map updates [S1, unofficial].
*   **Limitations:** The performance gain is modest in very heavy scenes (e.g., Sponza) and relies on temporal coherence; rapid scene changes or camera movements invalidate the history, forcing full recomputation [S1, unofficial].

## Background
The method was introduced in the context of voxel raytracing development, specifically in the "MinimalAtmosphere" project ported to "vxray" [S1, unofficial]. It addresses the high latency of atomic memory operations in spatial hash lookups, which were observed to take over 6 milliseconds on an M2 Macbook Air [S1, unofficial]. The technique was documented in a devlog entry dated 2026-09-01, commit c41b366 [S1, unofficial].

## Sources
[S1] Voxel Raytracer Devlog // My thought repository, https://nelari.us/post/voxel-ray-tracing/, fetched 2026-10-24 (unofficial)
[S2] CC-4DGS: Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3721136, fetched 2026-10-27
