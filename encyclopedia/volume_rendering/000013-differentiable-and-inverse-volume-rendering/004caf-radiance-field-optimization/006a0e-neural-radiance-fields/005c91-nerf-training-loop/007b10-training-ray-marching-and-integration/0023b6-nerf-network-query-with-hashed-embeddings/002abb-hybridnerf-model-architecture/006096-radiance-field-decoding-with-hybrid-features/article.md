# Radiance Field Decoding with Hybrid Features

Also called: D(x

## Overview
This method defines the radiance field decoder $D$ that predicts volume density $\sigma$ and color $c$ for a 3D location $x$ and viewing direction $d$, conditioned on global triplane features $f_{tp}$ and residual local features $f_r$ [S1]. It differs from standard NeRF decoders by replacing raw positional encoding with structured global features (triplanes) and local residuals, enabling effective 360° view synthesis from minimal input views [S1].

## How it works
**Inputs:**
- 3D query point $x = (x, y, z)$ [S1].
- Viewing direction $d$ [S1].
- Triplane set $S = \{S_{xy}, S_{xz}, S_{yz}\}$, where each $S$ is a 2D feature map [S1].
- Residual local features $f_r$ associated with the query point or neighborhood [S1].

**Outputs:**
- Volume density $\sigma$ [S1].
- View-dependent color $c$ [S1].

**Data Structures:**
- **Triplanes ($S$):** Three 2D tensors representing orthogonal projections of the scene. Dimensions are not given in the sources [S1].
- **Residual Features ($f_r$):** Local feature vectors [S1]. In the variant [S2], these are enhanced by aggregating image features $g_i$ via an MLP: $r_i = r'_i + \text{MLP}(r'_i, g_i)$ [S2].

**Steps:**
1. **Coordinate System Establishment:** Establish the coordinate system using the view space of the input image to standardize scene scales [S1].
2. **Triplane Sampling:** Orthogonally project point $x$ into each plane in $S$ and perform bilinear sampling to obtain vectors from the $xy$, $xz$, and $yz$ planes [S1]. Concatenate the three sampled vectors into $f_{tp} = [S_{xy}(i, j), S_{xz}(j, k), S_{yz}(i, k)]$, where $(i, j, k)$ are the projected coordinates [S1].
3. **Feature Conditioning:** Concatenate the sampled triplane features $f_{tp}$ with the residual local features $f_r$ and the viewing direction $d$ [S1].
4. **Decoding:** Pass the conditioned features through a modular rendering MLP $D$ to predict $\sigma$ and $c$: $\sigma, c = D(x, d, f_{tp}, f_r)$ [S1].
5. **Near/Far Split (Optional):** If implementing the NeRF++-style split [S1], calculate the sum of squared coordinates $x^2 + y^2 + z^2$ [S1]. If the sum is less than 1, use foreground MLP $D_{fg}$; if greater than 1, use background MLP $D_{bg}$ [S1]. Apply a coordinate remapping function $M$ to contract points outside the unit sphere [S1].
6. **Multi-view Integration (Optional):** To integrate multi-view observations, pool features along the view dimension in the rendering MLPs [S1].

**Pseudocode:**
```python
def relu(x):
    return [max(0.0, xi) for xi in x] if isinstance(x, list) else max(0.0, x)

def sigmoid(x):
    return 1.0 / (1.0 + exp(-x))

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def concatenate(vectors):
    if not vectors:
        return []
    length = len(vectors[0])
    result = [0.0] * (length * len(vectors))
    for i, v in enumerate(vectors):
        for j in range(length):
            result[i * length + j] = v[j]
    return result

def bilinear_sample(feature_map, u, v):
    u0, v0 = floor(u), floor(v)
    u1, v1 = u0 + 1, v0 + 1
    w00 = feature_map[u0][v0]
    w01 = feature_map[u0][v1]
    w10 = feature_map[u1][v0]
    w11 = feature_map[u1][v1]
    du, dv = u - u0, v - v0
    top = w00 * (1.0 - du) + w01 * du
    bottom = w10 * (1.0 - du) + w11 * du
    return top * (1.0 - dv) + bottom * dv

def remap_coordinate(x):
    norm = sqrt(dot(x, x))
    if norm > 1.0:
        return [xi * (2.0 - 1.0 / norm) for xi in x]
    return x

def decode_radiance_field(x, d, triplanes, residual_features, use_near_far_split=True):
    # Step 2: Triplane Sampling [S1]
    f_xy = bilinear_sample(triplanes['xy'], x[0], x[1])
    f_xz = bilinear_sample(triplanes['xz'], x[0], x[2])
    f_yz = bilinear_sample(triplanes['yz'], x[1], x[2])
    f_tp = concatenate([f_xy, f_xz, f_yz])
    
    # Step 3: Feature Conditioning [S1]
    input_features = concatenate([f_tp, residual_features, d])
    
    # Step 4 & 5: Decoding with optional Near/Far split [S1]
    if use_near_far_split:
        sum_sq = dot(x, x)
        if sum_sq < 1.0:
            sigma, c = forward_mlp_fg(input_features)
        else:
            x_mapped = remap_coordinate(x)
            input_features_mapped = concatenate([f_tp, residual_features, d])
            sigma, c = forward_mlp_bg(input_features_mapped)
    else:
        sigma, c = forward_mlp_fg(input_features)
        
    return sigma, c

def forward_mlp_fg(features):
    # Modular implementation as proposed in [74] (NeRF++) [S1]
    # Exact layer configuration refers to supplementary material [S1].
    h = relu(linear(features, W_fg, b_fg))
    sigma = exp(linear(h, W_sigma, b_sigma))
    c = sigmoid(linear(h, W_color, b_color))
    return sigma, c

def forward_mlp_bg(features):
    # Modular implementation as proposed in [74] (NeRF++) [S1]
    # Exact layer configuration refers to supplementary material [S1].
    h = relu(linear(features, W_bg, b_bg))
    sigma = exp(linear(h, W_sigma_bg, b_sigma_bg))
    c = sigmoid(linear(h, W_color_bg, b_color_bg))
    return sigma, c

def linear(x, W, b):
    return [dot(x, W[:, i]) + b[i] for i in range(len(b))]
```

**Parameters:**
- **Triplane Resolution:** Not given in the sources [S1].
- **MLP Architecture:** Modular implementation as proposed in [74] (NeRF++) [S1]. Details refer to supplementary material [S1].

**Edge Cases and Pitfalls:**
- **Coordinate Scaling:** Using the view space of the input image is critical for standardizing scales across different data sources [S1].
- **Single View Generalization:** The method gives reasonable results from single-view observation and can seamlessly integrate multi-view observations by pooling along the view dimension in the rendering MLPs [S1].

## Subtopics

### Hybrid Neural Feature Aggregation
Predicts volume density $\delta_i$ for a query point using $k$ nearby geometric-consistent point descriptors, leveraging the view-independent nature of 3D geometry [S2]. Estimates radiance values $c_i$ through hybrid neural features $r_i$ which contain rich details [S2]. The hybrid feature $r_i$ is enhanced by aggregating image features $g_i$: $r_i = r'_i + \text{MLP}(r'_i, g_i)$ [S2]. Rendering uses standard volume rendering: $c = \sum_{i=1}^M \tau_i(1 - \exp(-\delta_i\Delta_i))c_i$, where $\tau_i = \exp(-\sum_{t=1}^{i-1} \delta_t\Delta_t)$ [S2]. $M$ is the number of query points, $\Delta_i$ is the distance between adjacent points [S2]. Random drop strategies (ray-based and query-point-based) are used to ensure both modalities of features are well-optimized [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, S2].
- **Memory Complexity:** Depends on the size of the triplanes and residual features. Not given in the sources [S1, S2].
- **Strengths:** Combines local and global feature representations effectively, resulting in accurate 360° view synthesis from as minimal as a single view of an unbounded scene [S1]. Standardizes scales of scenes from various data sources [S1].
- **Limitations:** Requires careful coordinate system establishment [S1].
- **When to use:** Sparse view synthesis, especially outdoor scenes or unbounded scenes [S1].
- **When not to use:** Not given in the sources [S1, S2].

## Background
Originated in NeO 360 for neural fields in sparse view synthesis of outdoor scenes [S1]. Builds on NeRF++ [74] for the modular MLP structure [S1].

## Sources
[S1] NeO 360: Neural Fields for Sparse View Synthesis of Outdoor Scenes, https://doi.org/10.1109/iccv51070.2023.00843, fetched 2026-10-26
[S2] Hybrid Neural Rendering for Large-Scale Scenes with Motion Blur, http://arxiv.org/abs/2304.12652v1, fetched 2026-10-27
