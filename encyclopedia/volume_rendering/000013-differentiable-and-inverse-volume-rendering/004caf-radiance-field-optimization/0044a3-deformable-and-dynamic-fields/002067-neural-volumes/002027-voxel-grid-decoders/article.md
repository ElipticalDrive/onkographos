# Voxel Grid Decoders


## Overview
Voxel Grid Decoders model the volume function $V(\mathbf{x}; \mathbf{z})$ as a discrete 3D grid of voxels, producing an explicit 3D voxel grid as the output tensor of a neural network [S1]. This approach avoids the prohibitive computational and memory requirements of evaluating large Multi-Layer Perceptrons (MLPs) at every step along each ray in the ray-marching process, which is necessary for real-time applications [S1]. It serves as the explicit representation component within Neural Volumes, replacing the implicit coordinate-based MLP [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A latent code vector $\mathbf{z}$ (typically from an encoder network) [S1].
*   **Output:** A tensor $\mathbf{Y} \in \mathbb{R}^{C \times D \times D \times D}$ representing a $D \times D \times D$ grid of values with $C$ channels [S1]. In standard experiments, $C=4$ (representing RGB$\alpha$) [S1].

**Data Structures:**
*   **Voxel Grid Tensor:** A 4D tensor with dimensions $C \times D \times D \times D$ [S1].
*   **Interpolation Function $S$:** Samples from grid $\mathbf{Y}$ by scaling continuous values in the range $[-1, 1]$ to the grid indices $[1, D]$ along each dimension, followed by trilinear interpolation [S1].

**Parameters:**
*   $D$: Spatial resolution. Typical values are $32$ or $128$ [S1].
*   $W$: Side size of the 3D cube covered by the volume [S1].
*   $\mathbf{x}_0$: Center of the 3D cube [S1].
*   $\mathbf{z}$: Latent representation vector [S1].

**Formulas:**
The volume decoder function is defined as [S1]:
$$
\mathbf{V}(\mathbf{x}; \mathbf{z}) = S\left(\frac{\mathbf{x} - \mathbf{x}_0}{W/2}; \mathbf{g}(\mathbf{z})\right)
$$
where $\mathbf{g}(\mathbf{z})$ is the neural network that produces the tensor $\mathbf{Y}$ of size $4 \times D \times D \times D$ [S1]. The function $S$ performs the coordinate transformation and interpolation [S1].

**Implementation Variants:**
The function $\mathbf{g}(\mathbf{z})$ can be implemented using either a convolutional architecture or a bottleneck fully-connected architecture [S1].

1.  **Convolutional Decoder (Variant 1):**
    *   Apply a fully-connected layer and non-linearity to transform $\mathbf{z}$ into a 1024-dimensional representation [S1].
    *   Reinterpret the resulting vector as a $1 \times 1 \times 1$ cube with 1024 channels [S1].
    *   Apply 5 transposed convolutions to achieve a final size of $32^3$ [S1].
    *   Performance: Runs at 90Hz [S1].

2.  **Convolutional Decoder (Variant 2):**
    *   Same initialization as Variant 1 [S1].
    *   Apply 7 transposed convolutions to achieve a final size of $128^3$ [S1].
    *   Performance: Runs at 22Hz [S1].

3.  **Bottleneck Decoder:**
    *   Use 3 fully-connected layers with output sizes of 128, 4, and $128^3 \times 4$ respectively [S1].
    *   The last layer represents the decoded volume [S1].
    *   Performance: Runs at 90Hz [S1].

**Post-processing:**
After decoding the volume, apply a softplus function to the RGB$\alpha$ values to ensure they are non-negative [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fc(x, W, b):
    """Fully connected layer: y = x @ W + b"""
    return [sum(x[i] * W[i][j] for i in range(len(x))) + b[j] for j in range(len(W[0]))]

def relu(x):
    return [max(0.0, v) for v in x]

def softplus(x):
    # [G] Clamp exponent to prevent overflow
    return [math.log(1.0 + math.exp(max(-500.0, v))) for v in x]

def trilinear(grid, coord):
    """Trilinear interpolation for a C x D x D x D grid at coord in [-1, 1]^3."""
    C, D = len(grid), len(grid[0])
    # Map [-1, 1] to [0, D-1] (equivalent to source's [1, D] indexing)
    idx = [(coord[i] + 1.0) * (D - 1) / 2.0 for i in range(3)]
    # Clamp to valid range to prevent out-of-bounds access
    idx = [max(0.0, min(float(D - 1), v)) for v in idx]
    x0, y0, z0 = [int(math.floor(v)) for v in idx]
    x1, y1, z1 = [min(x0 + 1, D - 1) for _ in range(3)]
    dx, dy, dz = [idx[i] - [x0, y0, z0][i] for i in range(3)]

    out = []
    for c in range(C):
        v000 = grid[c][x0][y0][z0]
        v100 = grid[c][x1][y0][z0]
        v010 = grid[c][x0][y1][z0]
        v110 = grid[c][x1][y1][z0]
        v001 = grid[c][x0][y0][z1]
        v101 = grid[c][x1][y0][z1]
        v011 = grid[c][x0][y1][z1]
        v111 = grid[c][x1][y1][z1]
        v00 = v000 * (1.0 - dx) + v100 * dx
        v01 = v001 * (1.0 - dx) + v101 * dx
        v10 = v010 * (1.0 - dx) + v110 * dx
        v11 = v011 * (1.0 - dx) + v111 * dx
        v0 = v00 * (1.0 - dy) + v10 * dy
        v1 = v01 * (1.0 - dy) + v11 * dy
        out.append(v0 * (1.0 - dz) + v1 * dz)
    return out

class VoxelGridDecoder:
    def __init__(self, latent_dim, variant, resolution):
        self.variant = variant
        self.resolution = resolution
        self.channels = 4
        # [G] Weight matrices and biases are initialized per standard deep learning practice.
        # Transposed convolution kernel sizes and strides are not specified in the sources.

    def forward(self, z):
        if self.variant == "conv32":
            h = relu(fc(z, self.W1, self.b1))
            grid = [h]  # Conceptual reshape to 1x1x1x1024
            # [G] 5 transposed convolutions applied to upsample to 32x32x32x4
            grid = self._upsample_conv(grid, steps=5)
        elif self.variant == "conv128":
            h = relu(fc(z, self.W1, self.b1))
            grid = [h]
            # [G] 7 transposed convolutions applied to upsample to 128x128x128x4
            grid = self._upsample_conv(grid, steps=7)
        elif self.variant == "bottleneck":
            h1 = relu(fc(z, self.W1, self.b1))
            h2 = relu(fc(h1, self.W2, self.b2))
            h3 = fc(h2, self.W3, self.b3)
            grid = [h3]  # Reshape to 4x128x128x128

        # Post-processing: softplus on RGBa values
        grid = [[[softplus(v) for v in slice] for slice in plane] for plane in grid]
        return grid

    def _upsample_conv(self, grid, steps):
        # [G] Simulates transposed convolution upsampling by factor 2 per step using nearest-neighbor.
        for _ in range(steps):
            new_size = len(grid[0]) * 2
            new_grid = [[[0.0] * new_size for _ in range(new_size)] for _ in range(len(grid))]
            for c in range(len(grid)):
                for i in range(len(grid[0])):
                    for j in range(len(grid[0])):
                        for k in range(len(grid[0])):
                            val = grid[c][i][j][k]
                            ni, nj, nk = i * 2, j * 2, k * 2
                            new_grid[c][ni][nj][nk] = val
            grid = new_grid
        return grid

    def sample(self, grid, x, x0, W):
        # [G] Only evaluate inside the volume it covers by computing intersections with its bounding volume [S1]
        scaled = [(x[i] - x0[i]) / (W / 2.0) for i in range(3)]
        scaled = [max(-1.0, min(1.0, v)) for v in scaled]
        return trilinear(grid, scaled)
```

## Subtopics

### Semantic Volume Decoder
A decoder network that outputs a semantic volume $G_S$ from encoded features, used for 3D semantic labeling [S2]. It differs from the standard RGB$\alpha$ decoder by replacing the initial depth-1 connection $D_1$ with an additional skip connection incorporating the encoded output from the input grid ($G$) [S2]. It is followed by a final convolutional output block to generate the semantic volume [S2]. The output volume has spatial dimensions $W = H = D = 160$ [S2]. The channel count $C$ is 18 for the Front3D dataset and 20 for the Habitat-Matterport3D dataset [S2]. It is trained using a weighted masked cross-entropy loss, balanced by the inverse log propensity $p_c$ of each class, where propensity is defined as the frequency of each class in the training dataset [S2].

## Operating characteristics
*   **Performance:** The Convolutional 32³ variant runs at 90Hz [S1]. The Convolutional 128³ variant runs at 22Hz [S1]. The Bottleneck 128³ variant runs at 90Hz [S1].
*   **Memory:** The output tensor has dimensions $C \times D \times D \times D$ [S1].
*   **Limitations:** Voxel grids are limited to representing details as small as a single voxel and are computationally expensive to evaluate and store at high resolution [S1]. They are also wasteful in scenes with much empty space [S1].
*   **Strengths:** Avoids the prohibitive size requirements of MLPs for high-quality reconstructions [S1]. Enables real-time applications by reducing the complexity of per-ray evaluation [S1].

## Background
Voxel Grid Decoders were introduced in the "Neural Volumes" paper [S1]. The method was developed to address the computational bottleneck of evaluating MLPs at every step along each ray in the ray-marching process, which imposes a restrictive upper bound on MLP complexity for real-time applications [S1]. The approach assumes the volume function can be modeled as a discrete 3D grid of voxels, producing an explicit 3D voxel grid as the output tensor of a neural network [S1].

## Sources
[S1] Neural Volumes: Learning Dynamic Renderable Volumes from Images, https://arxiv.org/abs/1906.07751, fetched 2026-10-26
[S2] NeRF-MAE: Masked AutoEncoders for Self-Supervised 3D Representation Learning for Neural Radiance Fields, https://arxiv.org/abs/2404.01300v3, fetched 2026-10-26
