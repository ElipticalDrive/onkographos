# Encoder Caching

Also called: Latent Vector Pre-computation, Encoder Discarding

## Overview
Encoder Caching is an acceleration strategy for Dynamic MLP Maps where the spatial encoder network is discarded after training, and latent vectors are pre-computed and stored for each frame [S1]. This eliminates the inference time of the encoder during rendering, making the approach significantly faster than methods like DyNeRF that evaluate the encoder at runtime [S1]. It sets itself apart from siblings like [Dynamic MLP Maps with Hash Encoding](7378-dynamic-mlp-maps-with-hash-encoding.md) by relying on pre-computed dense latent codes rather than on-the-fly hash-based feature extraction [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained spatial encoder network and a sequence of video frames or their corresponding 3D positions [S1].
*   **Output:** A set of pre-computed latent vectors, one per frame, stored in memory [S1].

**Data Structures:**
*   **Latent Vectors:** An array of vectors, one for each frame in the volumetric video [S1]. The size depends on the encoder's output dimension [S2, unofficial]. For a 300-frame video, the storage cost for these latent vectors is 300 KB [S1].

**Steps:**
1.  **Training Phase:** Train the spatial encoder network to map 3D positions to latent features for each frame [S1].
2.  **Pre-computation:** After training, use the trained encoder to compute the latent vector for each video frame [S1].
3.  **Storage:** Store the resulting latent vectors in memory [S1].
4.  **Discarding:** Discard the encoder network from memory [S1].
5.  **Rendering:** During rendering, retrieve the pre-computed latent vector for the current frame and pass it to the decoder (e.g., the MLP maps decoder) [S1].

**Parameters:**
*   Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Memory vs. Speed Trade-off:** Storing latent vectors increases memory usage but reduces rendering time [S1]. The sources note that for 300 frames, the latent vector storage is 300 KB, which is negligible compared to other components like MLP maps (103 MB), multi-level hash tables (131 MB), and occupancy volumes (8 MB) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def precompute_latent_vectors(encoder, positions_list):
    """
    Pre-compute latent vectors for a sequence of frames.
    
    Args:
        encoder (callable): Trained spatial encoder function mapping positions to latent vectors.
        positions_list (list of np.ndarray): List of 3D position arrays, one per frame.
        
    Returns:
        list of np.ndarray: Pre-computed latent vectors.
    """
    latent_vectors = []
    for positions in positions_list:
        # Compute latent vector for the current frame's positions
        latent = encoder(positions)
        # Convert to standard numpy array for storage
        latent_vectors.append(np.asarray(latent))
    return latent_vectors

def render_with_cached_encoder(encoder_cache, frame_index):
    """
    Retrieve a cached latent vector for rendering.
    
    Args:
        encoder_cache (list of np.ndarray): Pre-computed latent vectors.
        frame_index (int): Index of the current frame.
        
    Returns:
        np.ndarray: Cached latent vector for the frame.
    """
    return encoder_cache[frame_index]
```

## Subtopics

### LocalMap Decoder Architecture
The LocalMap Decoder Architecture is a variant where the decoder MLP is constructed based on the encoder output dimension [S2, unofficial]. The decoder consists of an input linear layer mapping the encoder output dimension to a hidden dimension, followed by ReLU [S2, unofficial]. Then, a loop adds a specified number of hidden layers, each with a linear layer and ReLU [S2, unofficial]. The structural dimension constant is set to 2, and the decoder implementation switch (value 0) selects this standard MLP configuration [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Rendering time is reduced because the encoder inference is skipped [S1]. The sources state that the approach is "much faster than DyNeRF" [S1].
*   **Memory:** Storage cost for latent vectors is low (300 KB for 300 frames) [S1]. The encoder network is not stored, saving memory [S1].

**Measured Performance:**
*   Not given in the sources.

**Scaling:**
*   Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Significantly faster rendering speed compared to methods that evaluate the encoder at runtime [S1]. Low storage overhead for latent vectors [S1].
*   **Limitations:** Requires pre-computation step after training [S1]. Memory usage increases with the number of frames, although it is relatively small [S1].

**When to Use:**
*   Use when rendering speed is critical and the encoder inference time is a bottleneck [S1].

**When Not to Use:**
*   Use when memory is extremely constrained and pre-computation is not feasible [S1].

## Background
Encoder Caching was introduced in the paper "Representing Volumetric Videos as Dynamic MLP Maps" [S1]. It is part of the Dynamic MLP Maps framework, which models each frame's radiance field as a set of shallow MLP networks [S1]. The method aims to improve rendering speed by reducing the number of network queries and discarding the encoder after training [S1].

## Sources
[S1] Representing Volumetric Videos as Dynamic MLP Maps, https://arxiv.org/abs/2304.06717, fetched 2026-10-29
[S2] hku-mars/GS-SDF, https://github.com/hku-mars/GS-SDF, fetched 2026-10-27 (unofficial)
