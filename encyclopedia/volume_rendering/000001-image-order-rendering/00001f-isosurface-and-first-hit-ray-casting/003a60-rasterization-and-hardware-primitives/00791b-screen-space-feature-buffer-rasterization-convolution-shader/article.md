# Screen-Space Feature Buffer Rasterization & Convolution Shader

Also called: Real-time neural shading pipeline, Shader-based CNN inference

## Overview
This method synthesizes view-dependent RGB frames in real-time by rasterizing mesh-attached features into screen-space buffers and applying learned convolution weights via fragment shaders [S1]. It differs from sibling methods by replacing explicit ray-marching or geometric intersection logic with a two-pass CNN inference pipeline that operates directly on rasterized feature textures, leveraging hardware rasterization for visibility and a shader-based CNN for shading [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A mesh with learnable features attached to vertices; pre-optimized 2-layer convolution weights [S1].
*   **Output:** Final RGB frames [S1].

**Data Structures**
*   **Screen-Space Feature Buffers:** 4 RGBA buffers are generated per mesh [S1].
    *   2 buffers store 8-channel features [S1].
    *   1 buffer stores ray-surface intersection positions [S1].
    *   1 buffer stores view directions [S1].
*   **Convolution Weight Textures:** 2 `GL_TEXTURE_2D` objects store the learned weights [S1].
    *   Shape: `out_channel × in_channel` [S1].
    *   Spatial kernel size: $2 \times 2$ [S1].

**Numbered Steps**
1.  **Rasterization:** Execute traditional hardware rasterization to generate the 4 screen-space feature buffers described above [S1]. Features are attached to mesh vertices and projected to screen space [S1].
2.  **Pass 1 (First Convolutional Layer):**
    *   Execute a fragment shader representing the first convolutional layer [S1].
    *   The shader queries local receptive field radiance information from the input feature buffers using `texelFetch` [S1].
    *   Compute sin/cos positional encoding for input features directly within this shader to minimize memory footprint [S1].
    *   Apply the first set of convolution weights (stored in the first weight texture) to the queried features [S1].
    *   Apply ReLU non-linearity [S1].
    *   Store the output in an intermediate buffer [S1].
3.  **Pass 2 (Second Convolutional Layer):**
    *   Execute a fragment shader representing the second convolutional layer [S1].
    *   Use the output of Pass 1 as input [S1].
    *   Query local receptive field information via `texelFetch` [S1].
    *   Apply the second set of convolution weights (stored in the second weight texture) [S1].
    *   Apply Sigmoid non-linearity to produce final RGB values [S1].

**Formulas**
The positional encoding for input features is computed as sin/cos functions within the shader [S1]. For the WebGL version, the dimension of the view direction encoding is set to 5, while other encodings are set to 0 [S1].

**Parameters**
*   **WebGL Architecture:**
    *   Layer 1: $2 \times 2$ kernel, stride $(1,1)$, channels $55 \rightarrow 32$, ReLU [S1].
    *   Layer 2: $2 \times 2$ kernel, stride $(1,1)$, channels $32 \rightarrow 3$, Sigmoid [S1].
*   **CUDA Architecture (contextual optimization):**
    *   Layer 1: $3 \times 3$ kernel, stride $(1,1)$, channels $256 \rightarrow 256$, ReLU [S1].
    *   Layer 2: $3 \times 3$ kernel, stride $(1,1)$, channels $256 \rightarrow 256$, ReLU [S1].
    *   Layer 3: $1 \times 1$ kernel, stride $(1,1)$, channels $256 \rightarrow 3$, Sigmoid [S1].
    *   Note: The CUDA version uses depthwise separable convolution for efficiency [S1].

**Edge Cases and Pitfalls**
*   **Single Shader Efficiency:** Combining all CNN layers into a single fragment shader results in poor efficiency [S1]. Layers must be kept separate across two passes [S1].
*   **Depthwise Separable Convolution:** Implementing depthwise separable convolution directly in the WebGL fragment shader does not yield effective speedup compared to standard convolution [S1].
*   **Web Frameworks:** Web-based deep learning frameworks (e.g., TF.js) do not efficiently support high-resolution synthesis compared to this shader-based approach [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def texel_fetch(buffer, coord):
    """Standard texture lookup returning a vector."""
    return buffer[coord]

def sin_cos_encoding(vec, dimensions):
    """Standard positional encoding using sin/cos."""
    out = []
    for i in range(dimensions):
        freq = 2.0 ** i
        out.append(sin(vec[i] * freq))
        out.append(cos(vec[i] * freq))
    return out

def apply_convolution(features, weights):
    """Standard 2D convolution over a 2x2 kernel."""
    # features: list of 4 vectors (top-left, top-right, bottom-left, bottom-right)
    # weights: 2x2 matrix of channel vectors
    result = zeros(weights.shape[1])
    for ky in range(2):
        for kx in range(2):
            result += dot(features[ky * 2 + kx], weights[ky][kx])
    return result

def sigmoid(x):
    """Standard sigmoid activation."""
    return 1.0 / (1.0 + exp(-x))

def pass1_fragment_shader(uv, resolution, feature_buffers, view_direction_buffer, weights_layer1):
    # 1. Query 2x2 local receptive field from feature buffers
    features = []
    for dy in range(2):
        for dx in range(2):
            coord = uv + vec2(dx, dy) / resolution
            features.append(texel_fetch(feature_buffers[0], coord))
            
    # 2. Compute sin/cos positional encoding for view direction (dim=5)
    view_dir = texel_fetch(view_direction_buffer, uv)
    pos_enc = sin_cos_encoding(view_dir, 5)
    
    # 3. Apply convolution weights (2x2 kernel, 55->32 channels)
    conv_output = apply_convolution(features + [pos_enc], weights_layer1)
    
    # 4. Apply ReLU
    return max(conv_output, 0.0)

def pass2_fragment_shader(uv, resolution, pass1_output_buffer, weights_layer2):
    # 1. Query 2x2 local receptive field from Pass 1 output
    features = []
    for dy in range(2):
        for dx in range(2):
            coord = uv + vec2(dx, dy) / resolution
            features.append(texel_fetch(pass1_output_buffer, coord))
            
    # 2. Apply convolution weights (2x2 kernel, 32->3 channels)
    conv_output = apply_convolution(features, weights_layer2)
    
    # 3. Apply Sigmoid to produce final RGB
    return sigmoid(conv_output)
```

## Operating characteristics
*   **Time Complexity:** Determined by the number of convolution passes (2 passes) and the kernel size ($2 \times 2$) [S1].
*   **Memory Complexity:** Requires 4 RGBA screen-space buffers per mesh and 2 RGBA weight textures [S1]. Positional encoding is computed in-shader to minimize memory footprint [S1].
*   **Performance:** Outperforms web-based deep learning frameworks like TF.js for high-resolution synthesis due to better efficiency [S1].
*   **Strengths:** Real-time view synthesis; leverages hardware rasterization for visibility; efficient memory usage via in-shader encoding [S1].
*   **Limitations:** Depthwise separable convolution does not provide speedup in WebGL fragment shaders [S1]. Combining layers into a single shader reduces efficiency [S1].
*   **When to Use:** Real-time neural shading in web browsers or environments where hardware rasterization is available [S1].
*   **When Not to Use:** When depthwise separable convolution is required for performance in WebGL (it is not effective) [S1].

## Subtopics

### CUDA Optimized Version
Uses depthwise separable convolution and a 3-layer architecture ($3 \times 3$, $3 \times 3$, $1 \times 1$ kernels) for higher efficiency on CUDA hardware [S1].

### WebGL Standard Version
Uses standard convolution with a 2-layer architecture ($2 \times 2$, $2 \times 2$ kernels) optimized for browser-based real-time synthesis [S1].

## Background
This method originates from the "Learning Neural Duplex Radiance Fields for Real-Time View Synthesis" paper [S1]. It was developed to enable real-time view synthesis by combining mesh-based rasterization with neural shading, specifically targeting WebGL efficiency for web-based applications [S1].

## Sources
[S1] Learning Neural Duplex Radiance Fields for Real-Time View Synthesis, https://doi.org/10.1109/cvpr52729.2023.00803, fetched 2026-10-26
