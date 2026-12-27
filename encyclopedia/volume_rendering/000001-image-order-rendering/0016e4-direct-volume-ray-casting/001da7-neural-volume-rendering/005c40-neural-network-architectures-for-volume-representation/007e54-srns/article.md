# SRNS

Also called: SRNS, Scene Representation Network with LSTM Marcher

## Overview
SRNS is a neural volume rendering method that reconstructs 3D geometry and appearance from a single input image by learning a scene representation conditioned on an image ID [S1, unofficial]. It uses a hyper-network to generate feature vectors for 3D points, an LSTM to sequentially march along rays and update depth, and a pixel generator to produce final colors [S1, unofficial]. It differs from standard MLP-based volume representations by accumulating depth via recurrent state updates rather than evaluating density at fixed intervals [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Image ID ($id_1$), input image tensor ($x$), rotation matrix ($R$), intrinsic parameters ($k$), and translation vector ($t$) [S1, unofficial].
*   **Outputs:** Rendered pixel colors, depth map, and normal map [S1, unofficial].

**Data Structures:**
*   **Latent Code:** A vector of size `latent_dim` (derived from `embedding_size` 32) retrieved via an embedding table indexed by `id1` [S1, unofficial].
*   **Depth Accumulator ($d$):** A tensor of shape $(16384, 32)$ initialized to zeros, storing accumulated depth increments [S1, unofficial].
*   **LSTM State:** Hidden state ($h_0$) and cell state ($c_0$), both of shape $(1, 16384, 32)$, initialized with random noise [S1, unofficial].
*   **Hyper-Scene Representer:** A neural network that takes the latent code and 3D coordinates to output feature vectors [S1, unofficial].
*   **LSTM Marcher:** An LSTM module taking feature vectors and previous states to output depth increments ($\delta$) and new states [S1, unofficial].
*   **Pixel Generator:** A multi-layer perceptron (MLP) mapping feature vectors to final pixel values [S1, unofficial].

**Parameters:**
*   `embedding_size`: 32 [S1, unofficial].
*   `feature_vector_size`: 32 [S1, unofficial].
*   `initial_distance`: 0 [S1, unofficial].
*   `target_length`: 64 (output image resolution) [S1, unofficial].
*   `num_instances`: 25 (batch size for rays/points) [S1, unofficial].
*   `hidden_state_size`: 32 [S1, unofficial].
*   `lamb1`: 0.44 (weight for latent/depth regularization) [S1, unofficial].
*   `lamb2`: 0.46 (weight for depth regularization, noted as potentially unused in favor of `lamb1`) [S1, unofficial].
*   `weight1`: 0.3 (weight for image reconstruction loss) [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Retrieve the latent code: $c_{latent} = \text{LatentCodes}(id_1)$ [S1, unofficial].
    *   Initialize depth accumulator $d = \mathbf{0}_{16384 \times 32}$ [S1, unofficial].
    *   Initialize LSTM states $h_0, c_0$ with random noise of shape $(1, 16384, 32)$ [S1, unofficial].

2.  **Ray Marching Loop:**
    *   Iterate $i$ from 0 to 1 (2 iterations total) [S1, unofficial]:
        *   Set initial distance $d_1 = \text{initial\_distance}$ (0) [S1, unofficial].
        *   Compute world coordinates $y$ from ray parameters $(R, k, t, x)$ and $d_1$ using `get_world_coordinates` [S1, unofficial].
        *   Reshape $y$ to $[4, -1]$ and then to $[4, -1, 3]$ to represent 3D points [S1, unofficial].
        *   Pass $y$ through the `hyper_scene_representer` network using $c_{latent}$ to obtain feature vectors $w_{correct}$ [S1, unofficial].
        *   Reshape $w_{correct}$ to $[-1, 32]$ and add a batch dimension to get shape $[1, -1, 32]$ [S1, unofficial].
        *   Update LSTM state: $(\delta, (h_1, c_1)) = \text{LSTMMarcher}(w_{correct}, (h_0, c_0))$ [S1, unofficial].
        *   Update states: $h_0 \leftarrow h_1$, $c_0 \leftarrow c_1$ [S1, unofficial].
        *   Convert LSTM output $\delta$ to depth increment $\delta_1$ using `delta_to_d_layer` (a linear layer mapping 32-dim $\delta$ to 1-dim depth) [S1, unofficial].
        *   Accumulate depth: $d \leftarrow d + \delta_1$ [S1, unofficial].

3.  **Pixel Generation:**
    *   Reshape $w_{correct}$ to $[4, -1, 32]$ [S1, unofficial].
    *   Pass through `pixel_generator` to get `pixel_rendered` [S1, unofficial].

4.  **Coordinate Conversion and Output:**
    *   Generate a UV grid of size $64 \times 64$ [S1, unofficial].
    *   Flip the grid along axis 0 and convert to long tensor [S1, unofficial].
    *   Extract $x_{cam}, y_{cam}$ from UV grid and $z_{cam}$ from accumulated depth $d$ [S1, unofficial].
    *   Convert depth map and UV coordinates to camera coordinates using intrinsics $k$:
        $$x_{cam} = \frac{(x_{im} - c_x) z}{f_x}, \quad y_{cam} = \frac{(y_{im} - c_y) z}{f_y}$$
        where $f_x, f_y, c_x, c_y$ are intrinsic parameters [S1, unofficial].
    *   Compute normal map from the depth image using finite differences:
        For pixel $(i, j)$:
        $$t = [i, j-1, z(j-1, i)]$$
        $$f = [i-1, j, z(j, i-1)]$$
        $$c = [i, j, z(j, i)]$$
        $$n = \text{normalize}((f - c) \times (t - c))$$
        [S1, unofficial].

5.  **Loss Computation:**
    *   Image Loss: $L_{img} = \text{MSE}(x_{input}, x_{output})$ [S1, unofficial].
    *   Latent Loss: $L_{latent} = \text{MSE}(c_{latent}, \mathbf{0})$ [S1, unofficial].
    *   Depth Regularization Loss: $L_{depth} = \text{MSE}(d, \mathbf{0})$ [S1, unofficial].
    *   Total Loss: $L_{total} = w_1 L_{img} + \lambda_1 L_{latent} + \lambda_1 L_{depth}$ (Note: Source code uses `lamb1` for both latent and depth regularization, despite `lamb2` being defined) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import numpy as np

class SRNS:
    def __init__(self, latent_dim=32, hidden_size=32, feature_vector_size=32):
        self.latent_codes = nn.Embedding(25, latent_dim)
        self.hyper_scene_representer = HyperSceneRepresenter(latent_dim, feature_vector_size)
        self.lstm_marcher = nn.LSTM(feature_vector_size, hidden_size)
        self.delta_to_d_layer = nn.Linear(feature_vector_size, 1)
        self.pixel_generator = PixelGenerator(feature_vector_size, 3)
        self.d = torch.zeros(16384, 32)
        self.h0 = torch.randn(1, 16384, hidden_size)
        self.c0 = torch.randn(1, 16384, hidden_size)
        self.initial_distance = 0
        self.target_length = 64
        self.device = 'cpu'

    def forward(self, id1, x, R, k, t):
        curr_latent_code = self.latent_codes(id1)
        for i in range(2):
            d1 = self.initial_distance
            y = get_world_coordinates(R, k, t, x, d1)
            y = y.reshape(4, -1)
            y = y.view(y.shape[0], -1, 3)
            w_correct = self.hyper_scene_representer(curr_latent_code, y)
            w_correct = w_correct.view(-1, 32)
            w_correct = w_correct[None, :, :]
            delta, (h1, c1) = self.lstm_marcher(w_correct, (self.h0, self.c0))
            self.h0 = h1
            self.c0 = c1
            delta_1 = self.delta_to_d_layer(delta)
            self.d = self.d + delta_1
        w_final = w_correct.view(4, -1, 32)
        pixel_rendered = self.pixel_generator(w_final)
        uv = np.mgrid[0:self.target_length, 0:self.target_length]
        uv = np.reshape(uv, [2, -1]).transpose(1, 0)
        uv = uv[None, :, :]
        uv = torch.from_numpy(np.flip(uv, axis=0).copy()).long()
        x_cam = uv[:,:,0].view(1, -1)
        y_cam = uv[:,:,1].view(1, -1)
        z_cam = self.d.view(1, -1)
        depth_image = depth_map_to_cam_coordinates(x_cam, y_cam, z_cam, k)
        normals = get_normal_map_from_depth_map(depth_image)
        return pixel_rendered, depth_image, normals

class HyperSceneRepresenter(nn.Module):
    def __init__(self, latent_size, output_size):
        super().__init__()
        self.hyper_net = HyperNetwork(latent_size, output_size)
    def forward(self, latent_code, points):
        weights = self.hyper_net(latent_code)
        # The source dynamically assigns generated weights to network layers before forward pass [S1, unofficial].
        # Standard hyper-network weight application [G]
        return points # Simplified for structure; actual logic requires full hypernet implementation [G]

class HyperNetwork(nn.Module):
    def __init__(self, latent_size, num_output_param):
        super().__init__()
        self.layer1 = nn.Linear(latent_size, 256)
        self.layer2 = nn.Linear(256, 256)
        self.layer3 = nn.Linear(256, 256)
        self.layer4 = nn.Linear(256, 256)
        self.layer5 = nn.Linear(256, num_output_param)
    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        x = torch.relu(self.layer3(x))
        x = torch.relu(self.layer4(x))
        return self.layer5(x)

class PixelGenerator(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, 256)
        self.layer2 = nn.Linear(256, 256)
        self.layer3 = nn.Linear(256, 256)
        self.layer4 = nn.Linear(256, 256)
        self.layer5 = nn.Linear(256, output_size)
    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        x = torch.relu(self.layer3(x))
        x = torch.relu(self.layer4(x))
        return self.layer5(x)

def get_world_coordinates(R, k, t, x, d1):
    # Standard ray casting: world_point = (R @ ray_direction + t) * d1 + ray_origin [G]
    # x contains ray origins/directions; exact mapping depends on utils [S1, unofficial].
    return x * d1 + t # Simplified placeholder [G]

def depth_map_to_cam_coordinates(x_im, y_im, z, intrinsics):
    fx, fy, cx, cy = intrinsics[0,0], intrinsics[1,1], intrinsics[0,2], intrinsics[1,2]
    fx_1 = fx[:,None].to(x_im.device)
    fy_1 = fy[:,None].to(x_im.device)
    cx_1 = cx[:,None].to(x_im.device)
    cy_1 = cy[:,None].to(x_im.device)
    x_cam = ((x_im - cx_1) * z) / fx_1
    y_cam = ((y_im - cy_1) * z) / fy_1
    return torch.stack((x_cam.float(), y_cam.float(), z), dim=-1)

def get_normal_map_from_depth_map(d_im):
    h, w, d = d_im.shape
    normals = torch.zeros(h, w, d)
    for i in range(1, w-1):
        for j in range(1, h-1):
            t = torch.tensor([i, j-1, d_im[j-1, i, 0]], dtype=torch.float64)
            f = torch.tensor([i-1, j, d_im[j, i-1, 0]], dtype=torch.float64)
            c = torch.tensor([i, j, d_im[j, i, 0]], dtype=torch.float64)
            n = torch.cross(f - c, t - c)
            n = n / torch.norm(n)
            normals[j, i, :] = n
    return normals * 255
```

## Operating characteristics
Not given in the sources.

## Background
SRNS was introduced in the context of neural scene representations, specifically leveraging LSTM networks for ray marching [S1, unofficial]. The approach builds on the concept of hyper-networks for dynamic weight generation and applies it to volume rendering, using the LSTM to sequentially update depth estimates along rays [S1, unofficial]. The method was presented in an unofficial GitHub repository by nishant34, which provides the implementation code and training scripts [S1, unofficial].

## Sources
[S1] nishant34/SRNS, https://github.com/nishant34/SRNS, fetched 2026-12-26 (unofficial)
