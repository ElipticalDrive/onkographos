# Dynamic MLP Maps

Also called: MLP maps, Orthogonal MLP maps

## Overview
Dynamic MLP Maps is a neural representation for volumetric videos that models the radiance field of each frame as a set of shallow Multi-Layer Perceptrons (MLPs) [S1]. The parameters of these MLPs are stored in 2D grids, called MLP maps, and are dynamically predicted by a shared 2D CNN decoder using a per-frame latent code [S1]. Unlike methods that store explicit MLP parameters for every static scene or use deep networks for dynamic scenes, this approach leverages 2D CNNs to predict parameters on the fly, compressing storage along the temporal domain and enabling real-time rendering speeds [S1]. It differs from tri-plane methods by predicting MLP maps instead of feature maps and from previous spatial decomposition methods by using a shared decoder rather than explicit storage [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A multi-view video (sequence of calibrated camera views) [S1].
*   **Output:** A volumetric video representation allowing real-time novel view synthesis [S1].

**Data Structures:**
1.  **Latent Code ($z$):** A vector $z \in \mathbb{R}^D$ encoding the scene state for a specific frame [S1].
2.  **MLP Maps:** 2D grids where each pixel stores a parameter vector for a small MLP network [S1].
    *   **Density MLP Map:** Resolution $256 \times 256$ [S1]. Each pixel stores a vector of 32 parameters [S1].
    *   **Color MLP Map:** Resolution $16 \times 16$ [S1]. Each pixel stores a vector of 2624 parameters [S1].
3.  **Multi-level Hash Tables:** Three hash tables ($h_{xy}, h_{xz}, h_{yz}$) for spatial feature embedding [S1].
    *   Parameters: $L=19$ levels, $T=16$ table size, $F=2$ feature dimension [S1].
4.  **Small NeRF Network:** A shallow network consisting of a one-layer density head and a three-layer color head. The weights for these heads are retrieved from the MLP maps [S1].

**Numbered Steps:**

1.  **Latent Code Extraction:**
    For a given video frame, select a subset of input camera views [S1]. Feed these views into a 2D CNN encoder to obtain a latent code $z$ [S1].
    *   *Note:* The encoder is trained once and discarded during rendering; latent codes are pre-computed and stored [S1].

2.  **MLP Map Generation (Decoding):**
    Regress the MLP maps from the latent code $z$ using a shared 2D CNN decoder [S1].
    a. Map $z$ to a 4096-dimensional feature vector using a fully-connected network [S1].
    b. Reshape the vector into a $4 \times 4$ feature map with 256 channels [S1].
    c. Upsample the $4 \times 4$ map to a higher resolution $D \times D$ feature map using deconvolutional layers [S1].
    d. Use subsequent convolutional networks to predict the density and color MLP maps from the upsampled feature map [S1].

3.  **Spatial Feature Embedding:**
    For a 3D query point $\mathbf{p}$, compute its spatial feature vector $\gamma_{\mathbf{p}}(\mathbf{p})$ by combining hash table features and tri-plane features [S1]:
    $$ \gamma_{\mathbf{p}}(\mathbf{p}) = \gamma_{ph}(\mathbf{p}) + \gamma_{pt}(\mathbf{p}) $$
    where $\gamma_{ph}(\mathbf{p})$ is the feature from the multi-level hash tables and $\gamma_{pt}(\mathbf{p})$ is the feature from the tri-plane feature maps predicted by the 2D CNN decoder following EG3D [S1].
    *   To compute $\gamma_{ph}(\mathbf{p})$: Project $\mathbf{p}$ onto three axis-aligned orthogonal planes ($XY, XZ, YZ$) [S1]. Transform the projected points to feature vectors using the respective hash tables and aggregate via summation [S1].

4.  **View Direction Encoding:**
    Encode the viewing direction $\mathbf{d}$ using a positional encoding function $\gamma_d(\mathbf{d})$ [S1].

5.  **MLP Parameter Retrieval:**
    Project the query point $\mathbf{p}$ onto the 2D planes defined by the MLP maps (e.g., YZ plane) [S1]. Retrieve the parameter vectors from the corresponding pixels in the Density and Color MLP maps [S1].
    *   *Orthogonal Aggregation:* If using orthogonal MLP maps, project $\mathbf{p}$ onto three orthogonal planes [S1]. Retrieve parameters from all three maps. Construct three small MLP networks $M_1, M_2, M_3$ and predict densities and colors $\{(\sigma_i, \mathbf{c}_i) | i = 1, 2, 3\}$ [S1]. Aggregate the results via summation [S1].

6.  **Density and Color Prediction:**
    Construct the small NeRF network $M$ using the retrieved parameters [S1]. Predict the density $\sigma$ and color $\mathbf{c}$ for the query point:
    $$ (\sigma, \mathbf{c}) = M(\gamma_{\mathbf{p}}(\mathbf{p}), \gamma_d(\mathbf{d})) $$
    where $M$ represents the small MLP network defined by the retrieved weights [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

# Constants from [S1]
L_HASH = 19
T_HASH = 16
F_HASH = 2
DENSITY_MAP_RES = 256
COLOR_MAP_RES = 16
DENSITY_PARAMS_PER_PIXEL = 32
COLOR_PARAMS_PER_PIXEL = 2624
VIEW_DIR_DIM = 15

class DynamicMLPMaps:
    def __init__(self, latent_codes, decoder_weights, hash_tables, occupancy_volume):
        """
        Initialize the representation.
        latent_codes: List of latent vectors z for each frame.
        decoder_weights: Weights for the 2D CNN decoder (FC, deconv, conv heads, tri-plane maps).
        hash_tables: Dictionary with keys 'xy', 'xz', 'yz' containing hash table data.
        occupancy_volume: Sparse volume for Empty Space Skipping.
        """
        self.latent_codes = latent_codes
        self.decoder_weights = decoder_weights
        self.hash_tables = hash_tables
        self.occupancy_volume = occupancy_volume

    def get_mlp_maps(self, frame_idx):
        """
        Generate MLP maps for a specific frame using the pre-computed latent code.
        """
        z = self.latent_codes[frame_idx]
        # 1. FC: D -> 4096
        feat_4096 = np.dot(z, self.decoder_weights['fc_W']) + self.decoder_weights['fc_b']
        # 2. Reshape: 4096 -> (4, 4, 256)
        feat_4x4 = feat_4096.reshape(4, 4, 256)
        # 3. Deconv: upsample to DxD
        scale = int(DENSITY_MAP_RES / feat_4x4.shape[0])
        feat_up = np.repeat(np.repeat(feat_4x4, scale, axis=0), scale, axis=1)
        # 4. Conv heads
        density_map = conv2d(feat_up, self.decoder_weights['conv_d_W'], self.decoder_weights['conv_d_b'])
        color_map = conv2d(feat_up, self.decoder_weights['conv_c_W'], self.decoder_weights['conv_c_b'])
        return density_map, color_map

    def get_spatial_feature(self, point_p):
        """
        Compute spatial feature vector gamma_p(p) using hash tables and tri-plane features.
        """
        gamma_ph = np.zeros(F_HASH)
        for plane in ['xy', 'xz', 'yz']:
            coords = project_onto_plane(point_p, plane)
            idx = hash_quantize(coords, plane, T_HASH)
            gamma_ph += self.hash_tables[plane][idx]
        
        gamma_pt = sample_tri_plane(point_p, self.decoder_weights['tri_plane_maps'])
        return gamma_ph + gamma_pt

    def query_point(self, point_p, view_dir_d, frame_idx):
        """
        Query density and color for a 3D point.
        """
        # Empty Space Skipping
        if not self.occupancy_volume.contains(point_p):
            return 0.0, np.zeros(3)

        # Get MLP maps for the frame
        density_map, color_map = self.get_mlp_maps(frame_idx)

        # Get spatial features
        gamma_p = self.get_spatial_feature(point_p)
        
        # Encode view direction
        gamma_d = positional_encoding(view_dir_d)

        # Orthogonal Aggregation
        total_sigma = 0.0
        total_color = np.zeros(3)

        for plane in ['xy', 'xz', 'yz']:
            coords_2d = project_onto_plane(point_p, plane)
            
            # Retrieve parameters
            d_params = density_map[coords_2d]
            c_params = color_map[coords_2d]
            
            # Query small MLP
            sigma_i, color_i = query_small_neff(d_params, c_params, gamma_p, gamma_d)
            
            total_sigma += sigma_i
            total_color += color_i

        return total_sigma, total_color

def conv2d(x, W, b):
    # Standard 2D convolution operation
    return np.convolve(x.flatten(), W.flatten(), mode='valid').reshape(W.shape[2:]) + b

def project_onto_plane(p, plane):
    if plane == 'xy': return (p[0], p[1])
    if plane == 'xz': return (p[0], p[2])
    if plane == 'yz': return (p[1], p[2])

def hash_quantize(coords, plane, T):
    # Standard hash quantization mapping coordinates to table indices
    return hash(coords) % (T ** 3)

def sample_tri_plane(p, tri_maps):
    coords = project_onto_plane(p, 'xy')
    return tri_maps['xy'][coords]

def positional_encoding(v):
    # Returns a 15-dimensional vector as per [S1]
    return np.concatenate([np.sin(v * np.array([2**i for i in range(7)])), np.cos(v * np.array([2**i for i in range(7)])), v[:1]])

def query_small_neff(d_params, c_params, gamma_p, gamma_d):
    # Density head: 1 layer, 32 params (32x1)
    W_d = d_params[:32].reshape(1, 32)
    sigma = float(np.dot(gamma_p, W_d.T)[0])
    
    # Color head: 3 layers, 2624 params (weights only, as per [S1])
    # Structure: 32x32 + (32+15)x32 + 32x3
    # Layer 1: 47 -> 32
    W1 = c_params[:1504].reshape(32, 47)
    h1 = np.maximum(0, np.dot(np.concatenate([gamma_p[:32], gamma_d]), W1.T))
    
    # Layer 2: 32 -> 32
    W2 = c_params[1504:2528].reshape(32, 32)
    h2 = np.maximum(0, np.dot(h1, W2.T))
    
    # Layer 3: 32 -> 3
    W3 = c_params[2528:].reshape(3, 32)
    color = np.dot(h2, W3.T)
    
    return sigma, color
```

**Parameters:**
*   **Hash Tables:** $L=19$ levels, $T=16$ table size, $F=2$ feature dimension [S1].
*   **Density MLP Map:** Resolution $256 \times 256$, 32 parameters per pixel [S1].
*   **Color MLP Map:** Resolution $16 \times 16$, 2624 parameters per pixel [S1].
*   **Rendering Resolution:** $512 \times 512$ images [S1].

**Edge Cases and Pitfalls:**
*   **Resolution Trade-off:** Decreasing MLP map resolution undermines rendering performance and increases storage cost because more convolutional layers are needed for downsampling [S1]. Increasing resolution does not necessarily improve quality due to more parameters to optimize and smaller batch sizes forced by memory limits [S1].
*   **Orthogonality:** Using a single dynamic MLP map defined on the XY plane, or using three maps all defined on the XY plane without orthogonal signals, significantly degrades rendering quality [S1].
*   **Training Difficulty:** High-resolution density MLP maps are easier to train than color maps because scene geometry generally has lower frequency than appearance, and the parameter counts are balanced ($256 \times 256$ density map $\approx 28 \times 28$ color map) [S1].
*   **Video Length:** The method handles only 100 to 300 frame videos [S1]. Storage cost increases with video length due to multi-level hash tables [S1].
*   **Camera Views:** Requires dense camera views for training [S1].

## Subtopics

### [Dynamic MLP Maps with Hash Encoding](7378-dynamic-mlp-maps-with-hash-encoding.md)
Combines axis-aligned orthogonal MLP maps predicted by a 2D CNN decoder with multi-level hash encoding for spatial features, allowing real-time rendering of dynamic scenes.

### [Encoder Caching](8062-encoder-caching.md)
Accelerates Dynamic MLP Maps by discarding the spatial encoder network after training and storing pre-computed latent vectors for each frame, eliminating inference time of the encoder during rendering.

## Operating characteristics
*   **Time Complexity:** Rendering speed is largely unaffected by MLP map resolution because the number of MLP evaluations is not related to the map resolution [S1].
*   **Memory Complexity:** Storage cost is low [S1]. For a 300-frame video: 300 KB latent vectors, 103 MB MLP maps decoders, 131 MB multi-level hash tables, 8 MB occupancy volumes [S1].
*   **Measured Performance:**
    *   Rendering speed: 41.7 fps on an RTX 3090 GPU for $512 \times 512$ images [S1].
    *   Rendering time: 24 ms for the complete model, 144 ms without Empty Space Skipping (ESS) [S1].
    *   ESS improves rendering speed by 6 times while adding only 5 MB to storage cost [S1].
    *   Inference time breakdown: MLP maps decoder ~4ms, querying multi-level hash tables ~7ms, color and density MLP maps total 12ms [S1]. A single shared MLP with ESS takes >80ms [S1].
    *   The approach is over 100 times faster than DyNeRF [S1].
*   **Strengths:** Real-time rendering, low storage cost, state-of-the-art quality on NHR and ZJU-MoCap datasets [S1].
*   **Limitations:** Limited to short videos (100-300 frames), requires dense camera views, storage cost increases with video length [S1].

## Background
Dynamic MLP Maps was proposed to address the slow rendering speed and high storage cost of extending neural radiance fields to dynamic scenes [S1]. It builds on the idea of representing 3D scenes with shallow MLPs, which improves rendering speed, but differs from previous spatial decomposition methods (e.g., KiloNeRF, Block-NeRF) by predicting MLP parameters on the fly via a shared 2D CNN encoder/decoder rather than storing them explicitly for each static scene [S1]. It also differs from Neural Volumes by using 2D CNNs instead of 3D CNNs, leveraging faster inference speed and lower memory requirements [S1]. The method was evaluated on the NHR and ZJU-MoCap datasets [S1].

## Sources
[S1] Representing Volumetric Videos as Dynamic MLP Maps, https://arxiv.org/abs/2304.06717, fetched 2026-10-29
