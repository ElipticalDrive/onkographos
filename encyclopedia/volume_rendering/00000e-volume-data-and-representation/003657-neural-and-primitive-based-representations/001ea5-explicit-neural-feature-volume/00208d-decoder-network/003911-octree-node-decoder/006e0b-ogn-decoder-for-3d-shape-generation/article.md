# OGN Decoder for 3D Shape Generation

Also called: OGN-Decoder, Octree Generating Network (OGN), Shapenet/FAUST/BlendSwap Decoder

## Overview
The Octree Generating Network (OGN) is a deep convolutional decoder architecture that generates volumetric 3D outputs in a compute- and memory-efficient manner by using an octree representation [S1]. It learns to predict both the structure of the octree (which cells to subdivide) and the occupancy values of individual cells [S1]. Unlike standard decoders acting on regular voxel grids which have cubic complexity, the OGN does not have cubic complexity, allowing representing much higher resolution outputs with a limited memory budget [S1]. It maps a latent vector to a hierarchical octree representation of a 3D shape, supporting multiple output resolutions ($64^3$, $128^3$, $256^3$, $512^3$) [S1].

## How it works
**Inputs and Outputs:** The decoder takes a latent vector (produced by a 3-layer fully connected encoder) and a target resolution level as input, and outputs a hierarchical octree containing occupancy states and signal values for each cell [S1].

**Data Structures:** The network operates on two representations: dense feature maps on regular 3D grids, and sparse hash tables mapping spatial coordinates to feature vectors [S1]. The dense block produces a feature map of size $d_1 \times d_2 \times d_3 \times c$ [S1]. This is converted to index-value pairs stored in a hash table for octree processing [S1].

**Numbered Steps:**
1. **Encoder:** Pass the latent vector through three fully connected layers [S1]. The output size of the last encoder layer is set identical to the input size of the corresponding decoder [S1].
2. **Dense Block:** Apply a series of conventional 3D convolutional and up-convolutional layers to produce the initial dense feature map [S1].
3. **Hash Conversion:** Convert the regular-grid-based feature map to a set of index-value pairs stored as a hash table [S1].
4. **Octree Block Loop ($l = 1$ to $L$):**
   a. Input to the block is a sparse hash-table-based feature map $F_{l-1}$ of resolution $(d_1 \cdot 2^{l-1}, d_2 \cdot 2^{l-1}, d_3 \cdot 2^{l-1})$ [S1].
   b. Process the input with a series of custom convolutional layers and one up-convolutional layer with stride 2, all followed by non-linearities [S1].
   c. This yields a new dense feature map $\bar{F}_l$ of resolution $(d_1 \cdot 2^l, d_2 \cdot 2^l, d_3 \cdot 2^l)$ [S1].
   d. Classify each cell in $\bar{F}_l$ into one of three states: 'empty', 'filled', or 'mixed' using a convolutional layer with $C/3$ filters (where $C$ is the input channel count) followed by a three-way softmax [S1].
   e. If the output resolution has not been reached, extract features from $\bar{F}_l$ corresponding to 'mixed' cells and propagate them to the next layer as the input feature map $F_l$ [S1].
5. **Output Assembly:** Store the predicted states and signal values for each level to form the final octree [S1].

**Formulas:**
- Resolution at level $l$: $R_l = (d_1 \cdot 2^l, d_2 \cdot 2^l, d_3 \cdot 2^l)$ [S1].
- Cell state classification: $s \in \{\text{empty}, \text{filled}, \text{mixed}\}$ [S1].
- Occupancy values: $v \in \{0, 1\}$ [S1].

**Parameters:**
- Training batch sizes scale inversely with resolution: $64^3$ and $128^3$ use batch size 16; $256^3$ uses batch size 4; $512^3$ uses batch size 1 [S1].
- Typical channel counts decrease from 112 to 32 across levels for a $256^3$ output [S1].

**Edge Cases and Pitfalls:**
- For FAUST and BlendSwap datasets, $256^3$ output octrees use four levels instead of five [S1]. The dense block compensates by adding an extra deconvolution-convolution layer pair instead of one octree block [S1].
- For $512^3$ output on BlendSwap, the decoder requires one extra octree block with 32 output channels appended to the standard architecture [S1].
- The classifier is trained in a supervised manner with targets provided by the ground truth octree, requiring accurate structural labels during training [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear(x, out_dim):
    # Fully connected layer: y = xW + b
    return x @ W + b

def relu(x):
    return max(0.0, x)

def upsample_3d(x, stride=2):
    # Trilinear upsampling to scale spatial dimensions by stride
    return interpolate_3d(x, scale_factor=stride)

def conv3d(x, filters, kernel=3):
    # 3D convolution with given kernel size and channel mapping
    return apply_3d_conv(x, filters, kernel_size=kernel)

def upconv3d(x, stride=2):
    # Upsampling followed by convolution
    return conv3d(upsample_3d(x, stride=stride), filters=x.channels)

def softmax(x, axis=1):
    exp_x = exp(x - max(x, axis=axis))
    return exp_x / sum(exp_x, axis=axis)

def argmax(x, axis=1):
    return index_of_max(x, axis=axis)

def dense_to_hash(tensor):
    # Convert dense tensor to sparse hash table {coord: feature_vector}
    return {coord: tensor[coord] for coord in tensor.nonzero_coordinates()}

def hash_to_dense(hash_table, resolution):
    # Convert hash table back to dense tensor of given resolution
    dense = zeros(resolution)
    for coord, vec in hash_table.items():
        dense[coord] = vec
    return dense

def ogn_conv_block(hash_feat):
    # Process sparse features with conv layers and one up-convolutional layer with stride 2
    dense_feat = hash_to_dense(hash_feat, hash_feat.resolution)
    dense_feat = conv3d(dense_feat, filters=dense_feat.channels)
    dense_feat = relu(dense_feat)
    dense_feat = upconv3d(dense_feat, stride=2)
    dense_feat = relu(dense_feat)
    return dense_feat

def extract_mixed(tensor, states):
    # Return features where state == 'mixed' (index 2)
    return tensor[states == 2]

def decode_ogn(latent, target_level, initial_channels=80):
    # Encoder: 3 FC layers
    x = linear(latent, 1024)
    x = relu(x)
    x = linear(x, 1024)
    x = relu(x)
    x = linear(x, 4**3 * initial_channels)
    x = relu(x)

    # Dense block: upconv + conv
    x = upconv3d(x, stride=2)
    x = relu(x)
    x = conv3d(x, filters=64, kernel=3)
    x = relu(x)

    current_hash = dense_to_hash(x)
    octree = []

    for l in range(1, target_level + 1):
        F_bar_l = ogn_conv_block(current_hash)
        # Classifier: 1/3 of input channels as per source [S1]
        logits = conv3d(F_bar_l, filters=F_bar_l.channels // 3, kernel=1)
        probs = softmax(logits, axis=1)
        states = argmax(probs, axis=1)
        mixed_features = extract_mixed(F_bar_l, states)
        current_hash = dense_to_hash(mixed_features)
        octree.append({'level': l, 'states': states, 'features': mixed_features})

    return octree
```

## Subtopics

### OGN Autoencoder Architecture
A convolutional autoencoder using Octree Generating Network (OGN) layers to encode and decode 3D shapes into hierarchical octree representations [S1]. Training batch size is 16 for all networks [S1]. The layer sequence is: Input -> Conv(2^3) -> Conv(4^3) -> InvConv -> Conv(3) -> Conv(3) -> Conv(3) -> FC[1024] -> FC[1024] -> FC[4^3×80] -> Deconv(2) -> Conv(3)→l1 -> OGNProp -> OGNConv(2^3)→l2 -> OGNProp -> OGNConv(2^3)→l3 -> OGNProp -> OGNConv(2^3)→l2 -> OGNConv(4^3)→l2 -> OGNConv(2^3) -> OGNConv*(3^3)→l2 -> OGNProp -> OGNConv(2^3)→l3 -> OGNConv(4^3)→l3 -> OGNConv(2^3) -> OGNConv*(3^3)→l3 [S1]. Note: OGNConv denotes up-convolution, OGNConv* denotes convolution. '→ lk' indicates level k of an octree is predicted by a classifier attached to this layer [S1]. A dense baseline uses identical layer configuration but replaces OGN-Conv with standard convolutions and makes predictions only after the final network layer [S1].

## Operating characteristics
- **Complexity:** Unlike standard decoders acting on regular voxel grids which have cubic complexity, the OGN does not have cubic complexity, allowing representing much higher resolution outputs with a limited memory budget [S1].
- **Performance:** The implementation can generate volumes as large as $512^3$ voxels on a modern GPU in a single forward pass [S1].
- **Strengths:** Memory efficiency for high-resolution outputs; ability to generate hierarchical representations; supports arbitrary signal extension beyond binary occupancy [S1].
- **Limitations:** Requires custom hash-table-based convolutional layers; training requires ground truth octree targets for supervised classification; batch size must be reduced significantly for higher resolutions [S1].

## Background
The Octree Generating Network (OGN) was introduced by Maxim Tatarchenko, Alexey Dosovitskiy, and Thomas Brox from the University of Freiburg and Intel Labs [S1]. The method is used for 3D convolutional autoencoders, generation of objects and whole scenes from high-level representations, and shape from a single image [S1].

## Sources
[S1] Octree Generating Networks: Efficient Convolutional Architectures for High-resolution 3D Outputs, https://doi.org/10.1109/iccv.2017.230, fetched 2026-10-26
