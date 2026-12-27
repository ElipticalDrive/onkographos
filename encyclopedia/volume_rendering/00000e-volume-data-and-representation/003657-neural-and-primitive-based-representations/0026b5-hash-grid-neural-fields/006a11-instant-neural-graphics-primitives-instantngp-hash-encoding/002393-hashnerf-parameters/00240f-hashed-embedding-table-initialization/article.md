# Hashed Embedding Table Initialization
## Overview
This method initializes the learnable feature tables and optimizer settings for hash-based spatial embeddings in neural radiance fields [S1, unofficial][S2]. It maps continuous coordinates to high-dimensional feature vectors via sparse hash lookups with trilinear interpolation, distinguishing it from dense voxel grids or standard positional encoding [S1, unofficial].

## How it works
**Inputs:**
- Configuration arguments (`args`), specifically `args.i_embed` (embedding type selector) and `embedding_params` (hyperparameter container) [S1, unofficial].
- For the HashGrid variant, level counts, resolutions, and maximum feature vector counts are required [S2].

**Outputs:**
- Initialized embedding module containing learnable feature tensors [S1, unofficial].
- Optimizer instance configured with specific learning rates and epsilon values for the embedding parameters [S1, unofficial][S2].

**Data Structures:**
1. **Embedding Module:**
    - Contains a list of learnable embedding layers, one per resolution level [S1, unofficial].
    - Each layer stores feature vectors of dimension $F$ [S2].
    - The hash map size is controlled by `log2_hashmap_size` [S1, unofficial].
2. **Optimizer State:**
    - Manages the embedding parameters with configured learning rate and epsilon [S1, unofficial][S2].

**Steps:**
1. **Check Embedding Type:** If `args.i_embed == 1`, proceed with Hashed Embedding initialization [S1, unofficial].
2. **Initialize Embedding Levels:** Determine the number of levels $N$ and base resolution $B$ [S2]. For each level $i \in [0, N-1]$, calculate resolution $R_i = \lfloor B \cdot b^i \rfloor$ [S1, unofficial]. Initialize an embedding layer with size equal to the maximum feature vectors for that dimension ($2^{19}$ for 3D, $2^{17}$ for 2D) and feature dimension $F$ [S2].
3. **Configure Optimizer:** Select the optimizer (RAdam for HashNeRF [S1, unofficial], Adam for CNC [S2]). Set epsilon for embedding parameters to $\epsilon = 10^{-15}$ [S1, unofficial]. Set initial learning rate to $lr = 0.01$ [S2].
4. **Link to Rendering MLP:** Concatenate features from all levels and feed into the rendering MLP [S1, unofficial]. For HashNeRF, use `NeRFSmall` with `hidden_dim=64` and `geo_feat_dim=15` [S1, unofficial]. For CNC, use an MLP width of 160 [S2].

**Formulas:**
- Resolution at level $i$:
    $$ R_i = \lfloor B \cdot b^i \rfloor $$
    Where $B$ is the base resolution and $b$ is the growth factor [S1, unofficial].
- Total feature dimension:
    $$ D_{total} = N \times F $$
    Where $N$ is the number of levels and $F$ is the feature dimension per level [S1, unofficial][S2].

**Parameters:**
- `args.i_embed`: Integer flag. 1 for Hashed Embedding [S1, unofficial].
- `base_resolution` ($B$): Not given in the sources for HashNeRF [G].
- `growth_rate` ($b$): Not given in the sources for HashNeRF [G].
- `log2_hashmap_size`: Not given in the sources for HashNeRF [G].
- `feature_dim` ($F$): 8 for CNC [S2]. For HashNeRF, the embedding dimension is not explicitly stated in the provided notes [G].

**Edge Cases and Pitfalls:**
- **Hash Collisions:** Multiple coordinates may hash to the same index [G].
- **Precision:** The use of $\epsilon = 10^{-15}$ for the optimizer suggests sensitivity to numerical precision in the embedding gradients [S1, unofficial].
- **Boundary Conditions:** The `get_voxel_vertices` function handles points outside the bounding box, returning a `keep_mask` to filter out invalid samples [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

def initialize_hashed_embedding(args, embedding_params):
    """
    Initializes the Hashed Embedding table and optimizer based on configuration.
    """
    # Step 1: Check if hashed embedding is selected
    if args.i_embed != 1:
        raise ValueError("Hashed embedding initialization only applies when args.i_embed == 1")

    # Step 2: Initialize Embedding Levels
    n_levels = embedding_params.n_levels
    base_resolution = embedding_params.base_resolution
    growth_rate = embedding_params.growth_rate
    log2_hashmap_size = embedding_params.log2_hashmap_size
    feature_dim = embedding_params.feature_dim

    embeddings = nn.ModuleList()
    for i in range(n_levels):
        # Calculate resolution for this level
        resolution = int(torch.floor(base_resolution * (growth_rate ** i)))
        
        # Calculate hash table size from log2 parameter
        hash_size = 2 ** log2_hashmap_size
        
        # Initialize embedding layer with random weights
        # [G] Standard initialization is not specified in sources; using default nn.Embedding init
        embed_layer = nn.Embedding(hash_size, feature_dim)
        embeddings.append(embed_layer)

    hash_embed_module = nn.Module()
    hash_embed_module.embeddings = embeddings
    hash_embed_module.n_levels = n_levels
    hash_embed_module.base_resolution = base_resolution
    hash_embed_module.growth_rate = growth_rate
    hash_embed_module.log2_hashmap_size = log2_hashmap_size
    
    # Step 3: Configure Optimizer for Embedding Parameters
    optimizer_name = embedding_params.optimizer_name
    
    if optimizer_name == 'RAdam':
        # [S1, unofficial] HashNeRF uses RAdam with eps=1e-15
        optimizer = optim.RAdam(
            hash_embed_module.parameters(),
            lr=embedding_params.learning_rate,
            eps=1e-15
        )
    elif optimizer_name == 'Adam':
        # [S2] CNC uses Adam with lr=0.01
        optimizer = optim.Adam(
            hash_embed_module.parameters(),
            lr=0.01
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    return hash_embed_module, optimizer
```

## Subtopics

### HashGrid Hyperparameter Configuration
This variant refers to the specific hyperparameter settings used in the CNC framework, which extends Instant-NGP [S2]. It differs from the base HashNeRF configuration by using 12 levels for 3D embeddings (resolutions 16 to 512) and 4 levels for 2D embeddings (resolutions 128 to 1024) [S2]. It uses a maximum of $2^{19}$ feature vectors per level for 3D and $2^{17}$ for 2D [S2]. The occupancy grid resolution is set to 128, and the rendering MLP width is 160 [S2]. Training uses the Adam optimizer with an initial learning rate of 0.01 for 20,000 iterations on a single NVIDIA RTX 3090 GPU [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.

## Background
The method originates from an unofficial PyTorch repository for hash-based neural fields [S1, unofficial]. It is further analyzed and adapted in the CNC framework for NeRF compression [S2].

## Sources
[S1] yashbhalgat/HashNeRF-pytorch, https://github.com/yashbhalgat/HashNeRF-pytorch, fetched 2026-10-26 (unofficial)
[S2] How Far can we Compress Instant-NGP-Based NeRF?, https://doi.org/10.1109/cvpr52733.2024.01921, fetched 2026-10-26
