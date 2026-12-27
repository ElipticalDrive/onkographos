# iNGP Hierarchy Configuration

Also called: Instant Neural Graphics Primitives Hierarchy Configuration

## Overview
The iNGP Hierarchy Configuration defines the structural parameters for the multi-resolution hash grid used in Instant Neural Graphics Primitives (iNGP) and its variants [S1, S3]. It solves the problem of efficiently mapping 3D spatial coordinates to high-dimensional feature embeddings for neural rendering by organizing data into a hierarchy of grids with exponentially increasing resolutions [S1, S3]. It sets itself apart from standard multiresolution approaches by using a fixed number of channels per level and specific spacing between grid resolutions, which has been shown to offer a balance between rendering speed and reconstruction quality [S1].

## How it works
**Inputs and Outputs**
*   **Input:** 3D coordinate $p \in \mathbb{R}^3$ and optionally view direction $d$ [S3].
*   **Output:** Concatenated feature vector $v \in \mathbb{R}^{C \times L}$, where $C$ is channels per level and $L$ is the number of levels [S3].

**Data Structures**
The core data structure is a multi-resolution hash table [S1, S3].
*   **Levels ($L$):** The number of resolution scales [S1, S3].
*   **Hash Map Size ($M$):** The number of entries in the hash table for each level [S3].
*   **Channels ($C$):** The dimensionality of the embedding vector stored in each hash entry [S1, S3].
*   **Resolution ($N_l$):** The grid resolution at level $l$ [S1, S3].
*   **Parameterization:** For grid sizes $n_l > 128$, the grid is parameterized using a hash of size $128^3$ [S1].

**Standard iNGP Configuration (Zip-NeRF variant)** [S1].
*   **Number of Levels:** 10 [S1].
*   **Spacing:** Powers of 2. Resolutions range from 16 to 8192 [S1].
*   **Channels per Level:** 4 [S1].
*   **Hash Size:** Not given in the sources.

**WebGL-Optimized Configuration (MixRT variant)** [S3].
*   **Number of Levels:** 4 [S3].
*   **Hash Map Size:** $2^{21}$ entries per level [S3].
*   **Channels per Level:** 4 [S3].
*   **Resolution Range:** Minimum level resolution 256, maximum 4096 [S3].
*   **Layout:** The hash table is reshaped from 1D to 2D image format for WebGL texture mapping compatibility [S3].

**Hierarchical Neural Network Configuration (NeuralVDB variant)** [S2].
This variant uses a tree structure with mask classifiers and value regressors instead of a flat hash grid for all levels [S2].
*   **Level 0:** Binary mask classifier. Input: voxel coordinates. Output: Binary prediction of whether coordinates map to active or inactive voxels [S2].
*   **Level 1:** Ternary mask classifier and Tile Value Regressor.
    *   **Classifier Input:** Level 1 child node coordinates [S2].
    *   **Classifier Output:** Ternary label indicating 1) a leaf child node, 2) an active tile value, or 3) an inactive tile value [S2].
    *   **Regressor:** MLP-based value regressor used to encode tile values for nodes at level 1 classified as active tiles [S2].

**Algorithm: Feature Retrieval**
1.  **Coordinate Calibration (Optional):** If using view-dependent displacement (e.g., MixRT), calibrate the coordinate $p$ using texture coordinates $p_t$ and view direction $d$: [S3]
    $$ p_{cali} = p + S(m_{SH}(p_t), d) \times m_s(p_t) $$
    where $S$ denotes spherical harmonic functions, $m_{SH}$ is the SH feature map, and $m_s$ is the scale map [S3].
2.  **Level Iteration:** Loop over each level $l$ from $0$ to $L-1$ [S3].
3.  **Grid Sampling:** For hash grids (Standard/MixRT), compute the hash index for coordinate $p$ at resolution $N_l$, retrieve the embedding vector $e_l$, and perform trilinear interpolation between the 8 surrounding grid points [S3]. For the NeuralVDB tree, query the Level 0 mask classifier with $p$; if inactive, return zero; if active, traverse to Level 1, query the Level 1 mask classifier, and if classified as an active tile, query the Tile Value Regressor with $p$ to get the embedding [S2].
4.  **Concatenation:** Concatenate the embeddings from all levels: $v = [e_0, e_1, \dots, e_{L-1}]$ [S3].
5.  **MLP Processing:** Pass $v$ to the subsequent MLP for density/color prediction [S3].

**Parameters and Typical Values**
*   **Zip-NeRF:** 10 levels, resolutions $16 \times 2^k$ for $k=0..9$ (max 8192), 4 channels [S1].
*   **MixRT:** 4 levels, resolutions 256 to 4096, $2^{21}$ hash entries, 4 channels [S3].
*   **NeuralVDB:** Level 0 and 1 classifiers/regressors with shallow depth (e.g., 2-4 layers) [S2].

**Edge Cases and Pitfalls**
*   **Hash Collisions:** In hash-based grids, collisions are handled by overwriting or averaging (implementation dependent) [S3]. Large hash sizes reduce collisions [S3].
*   **WebGL Compatibility:** Standard 1D hash tables are not directly compatible with WebGL texture units; reshaping to 2D is required for browser-based rendering [S3].
*   **Vanishing Gradients:** In NeuralVDB, the level-0 mask network acts as an occupancy network [S2]. Using vanilla BCE loss is sufficient because the children nodes are allocated only around actual values, addressing class imbalance and preventing vanishing gradients [S2].
*   **Runtime Bottlenecks:** Profiling indicates that the number of levels is the primary runtime bottleneck, while hash table size and MLP complexity are secondary [S3].

## Subtopics

### [Occupancy Clustering](15612-occupancy-clustering.md)
Occupancy Clustering is a post-processing technique for Neural Radiance Fields (NeRFs) that removes floating artifacts by identifying and pruning volumetric regions in the Instant-NGP multiscale occupancy grid that are structurally severed from the canonical scene geometry. It assumes that the relevant scene consists of one coherent volume of density and that artifacts do not share neighboring cells with this core geometry. Unlike methods like Nerfbusters which may remove sparsely visible geometry causing holes or floating objects, Occupancy Clustering avoids this by clustering only coherent regions, preserving sparse but connected geometry.

### Tile Value Regressor
An MLP-based value regressor used to encode tile values for nodes at level 1 that have tile values (m1=0) [S2]. It is similar to the voxel value regressor [S2]. During reconstruction: If the level-1 mask classifier classifies a query point as an active tile, the corresponding tile value is predicted and returned using this regressor [S2].

### Instant-NGP Hash Table Optimization
An optimized configuration of Instant-NGP's multi-resolution hash table, reshaped from 1D to 2D for WebGL compatibility, with reduced levels and increased size to improve rendering speed [S3]. Loop over the hash table's number of levels (4 levels) to get trilinear interpolated embeddings from each level [S3]. Concatenate the interpolated embeddings from different levels to form the input for the MLP [S3]. The hash table consists of 4 levels [S3]. Each level has a hash map size of $2^{21}$ entries [S3]. Each entry holds a 4-dimensional vector [S3]. The minimum level resolution is 256 and the maximum is 4096 [S3]. The table is reshaped from 1D to 2D image format [S3]. On Unbounded-360 indoor scenes (1280x720, MacBook M1 Pro), using 4 levels and $2^{21}$ hash size yields 35 FPS and 26.63 Avg PSNR, compared to 0.4 FPS with 16 levels and 542 MB storage for the high-quality mesh baseline [S3]. Compared to the original Instant-NGP, this method shrinks the number of levels and enlarges the hash table size [S3]. Profiling shows that the number of levels is the runtime bottleneck, while hash table size and MLP are not [S3].

## Operating characteristics
*   **Time Complexity:** Dominated by the number of levels $L$ and the hash lookup/interpolation cost [S3]. Profiling shows the number of levels is the runtime bottleneck [S3].
*   **Memory Complexity:** Proportional to $L \times M \times C$, where $M$ is hash size and $C$ is channels [S3]. MixRT uses 4 levels with $2^{21}$ entries and 4 channels, resulting in ~74 MB storage [S3]. Original high-quality baseline with 16 levels uses 542 MB [S3].
*   **Performance:**
    *   **MixRT (Optimized):** 35 FPS, 26.63 PSNR on Unbounded-360 (1280x720, M1 Pro) [S3].
    *   **Original iNGP (16 levels):** 0.4 FPS, 27.06 PSNR [S3].
    *   **Zip-NeRF Config:** Found to work slightly better and faster than the original iNGP config (2 channels, $\sqrt{2}$ spacing) [S1].
*   **Strengths:** High rendering speeds due to shallow hierarchies (in optimized variants) and efficient hash-based lookup [S3]. Good balance of quality and speed [S1, S3].
*   **Limitations:** Hash collisions can occur if map size is insufficient [S3]. WebGL requires 2D reshaping [S3]. Deep hierarchies (many levels) significantly reduce FPS [S3].

## Background
The iNGP hierarchy configuration originates from the Instant Neural Graphics Primitives (iNGP) paper, which introduced hash-based encoding for fast neural rendering [S1, S3]. Subsequent works like Zip-NeRF refined the configuration (10 levels, powers of 2, 4 channels) to improve anti-aliasing and speed [S1]. MixRT further optimized the configuration for real-time WebGL rendering by reducing levels and reshaping the hash table [S3]. NeuralVDB adapted the hierarchical concept into a tree structure with mask classifiers and value regressors for high-resolution sparse volume representation [S2].

## Sources
[S1] Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01804, fetched 2026-10-26
[S2] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks, https://www.emergentmind.com/papers/2208.04448, fetched 2026-10-27
[S3] MixRT: Mixed Neural Representations For Real-Time NeRF Rendering, https://doi.org/10.1109/3dv62453.2024.00087, fetched 2026-10-27
