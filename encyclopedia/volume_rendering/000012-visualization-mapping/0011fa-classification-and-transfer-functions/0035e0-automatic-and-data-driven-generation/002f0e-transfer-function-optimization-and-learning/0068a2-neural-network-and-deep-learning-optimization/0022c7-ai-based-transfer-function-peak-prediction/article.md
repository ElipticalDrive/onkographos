# AI-Based Transfer Function Peak Prediction

Also called: AI-Assisted Transfer Function Selection, ONNX Transfer Function Picker, Peak Predictor, usePeakPredictor, usePeakPredictor hook

## Overview
This method automates the selection of the `peak` parameter for a volume rendering transfer function by analyzing rendered frames using a lightweight neural network [S1, unofficial]. It solves the tedious manual tuning required when browsing many volume/surface pairs by predicting the optimal peak value that maximizes feature visibility [S1, unofficial]. Unlike [Neural Network and Deep Learning Optimization](20170-neural-network-and-deep-learning-optimization.md), which generally optimizes parameters via loss minimization or reinforcement learning, this approach uses a pre-trained MobileNetV3-Small model to directly regress a single scalar parameter from visual evidence [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A WebGL rendering context, a volume rendering pipeline, and a React component state [S1, unofficial].
*   **Output:** A predicted `peak` value (integer 0–255) applied to the transfer function [S1, unofficial].

**Data Structures:**
*   **Transfer Function Texture:** A `THREE.DataTexture` with width 256, height 1, and format `THREE.RGBAFormat` [S1, unofficial]. Each 8-bit data value maps to a 4-byte RGBA pixel [S1, unofficial]. The alpha channel follows a "tent" shape: rising from `alpha0` at data value 0 to 255 at `peak`, then falling to `alpha1` at 255 [S1, unofficial]. The shape is controlled by `dataGamma` via $y^{(1.0 / \text{dataGamma})}$, where $y$ is the normalized data value [S1, unofficial].
*   **Input Tensor:** A 192x192 pixel image with 3 channels (two binary masks plus the red channel of the combined render) [S1, unofficial].
*   **ONNX Model:** MobileNetV3-Small, exported to ONNX format, running in WebAssembly via ONNX Runtime Web ^1.24.3 [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** The `usePeakPredictor` hook initializes the ONNX Runtime Web environment [S1, unofficial]. It fetches the WASM binary from a CDN; if the CDN fails to respond within 10 seconds, an exception is thrown [S1, unofficial].
2.  **Sampling:** The renderer cycles through a range of `peak` values from high to low [S1, unofficial]. For each candidate `peak`:
    a. Update the transfer function texture with the current `peak` [S1, unofficial].
    b. Render the volume.
    c. Capture the pixel buffer using `gl.readPixels` [S1, unofficial].
    d. Capture a surface-only frame to help the model locate the green surface [S1, unofficial].
3.  **Tensor Construction:** Build a multi-channel tensor from the captures [S1, unofficial]:
    a. Create two binary masks: one for the dilation of the green surface, and one for the crop region [S1, unofficial].
    b. Extract the red channel from the combined render frame [S1, unofficial].
    c. Combine these into a 3-channel tensor [S1, unofficial].
    d. Crop and resize the tensor to 192x192 pixels [S1, unofficial].
4.  **Verification (Watermark):** To ensure frame integrity, the fragment shader writes a one-byte watermark into the blue channel of the image center pixel [S1, unofficial]. The predictor reads this byte back and compares it against the expected value before accepting the frame [S1, unofficial].
5.  **Inference:** Feed the 192x192 tensor into the MobileNetV3-Small ONNX model [S1, unofficial]. The model outputs a predicted `peak` value [S1, unofficial].
6.  **Application:** Apply the predicted `peak` value to the transfer function [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dilate_binary_mask(mask, kernel_size=3):
    """Perform binary dilation using a max filter."""
    h, w = len(mask), len(mask[0])
    padded = [[0] * (w + 2) for _ in range(h + 2)]
    for i in range(h):
        for j in range(w):
            padded[i+1][j+1] = mask[i][j]
    result = [[0] * w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            result[i][j] = max(padded[i+k][j+l] for k in range(kernel_size) for l in range(kernel_size))
    return result

def create_crop_mask(crop_region, shape):
    """Create a binary mask for a rectangular crop region."""
    y0, y1, x0, x1 = crop_region
    h, w = shape
    mask = [[0] * w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            if y0 <= i < y1 and x0 <= j < x1:
                mask[i][j] = 1
    return mask

def stack_channels(channels):
    """Stack 2D arrays into a 3D array (H, W, C)."""
    h, w = len(channels[0]), len(channels[0][0])
    stacked = [[[0]*3 for _ in range(w)] for _ in range(h)]
    for c_idx, ch in enumerate(channels):
        for i in range(h):
            for j in range(w):
                stacked[i][j][c_idx] = ch[i][j]
    return stacked

def crop_image(image, crop_region):
    """Crop a 3D image array."""
    y0, y1, x0, x1 = crop_region
    return [row[x0:x1] for row in image[y0:y1]]

def resize_image(image, target_h, target_w):
    """Nearest-neighbor resize."""
    h, w = len(image), len(image[0])
    resized = [[image[int(i * h / target_h)][int(j * w / target_w)] for j in range(target_w)] for i in range(target_h)]
    return resized

def extract_green_surface(surface_frame):
    """Threshold a surface frame to find green pixels."""
    h, w = len(surface_frame), len(surface_frame[0])
    mask = [[0] * w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            r, g, b = surface_frame[i][j]
            if g > r and g > b and g > 100:
                mask[i][j] = 1
    return mask

def update_transfer_function(peak, alpha0, alpha1, data_gamma):
    """Generate tent-shaped alpha values for a 256-entry texture."""
    texture = [0] * 256
    for val in range(256):
        y = val / 255.0
        if val <= peak:
            alpha = alpha0 + (255 - alpha0) * (y ** (1.0 / data_gamma))
        else:
            alpha = 255 - (255 - alpha1) * ((1.0 - y) ** (1.0 / data_gamma))
        texture[val] = int(alpha)
    return texture

def use_peak_predictor(gl_context, width, height, expected_watermark):
    """React hook logic for peak prediction."""
    # [G] Standard ONNX Runtime Web initialization
    session = ort.InferenceSession.create('model.onnx', executionProviders=['wasm'])
    crop_region = (0, height, 0, width)

    for peak in range(255, 0, -1):
        # Update transfer function
        alpha_values = update_transfer_function(peak, 0, 255, 0.5)
        # [G] Apply alpha_values to THREE.DataTexture and render
        render_frame = gl_context.readPixels(0, 0, width, height)
        surface_frame = gl_context.readPixels(0, 0, width, height) # [G] Surface-only pass capture

        # Tensor construction
        green_mask = dilate_binary_mask(extract_green_surface(surface_frame))
        crop_mask = create_crop_mask(crop_region, (height, width))
        red_channel = [[row[0] for row in frame] for frame in render_frame]
        channels = [green_mask, crop_mask, red_channel]
        combined = stack_channels(channels)
        cropped = crop_image(combined, crop_region)
        tensor = resize_image(cropped, 192, 192)

        # Verification
        center_pixel = render_frame[height // 2][width // 2]
        actual_watermark = center_pixel[2] # Blue channel
        if actual_watermark != expected_watermark:
            continue # Skip frame if watermark mismatch

        # Inference
        input_tensor = normalize_tensor(tensor) # [G] Standard normalization to [0,1]
        outputs = session.run([output_name], {input_name: input_tensor})
        predicted_peak = outputs[0][0][0]

        # Application
        return predicted_peak

    return None
```

**Parameters:**
*   **Model:** MobileNetV3-Small [S1, unofficial].
*   **Input Tensor Size:** 192x192 pixels [S1, unofficial].
*   **ONNX Runtime Web Version:** ^1.24.3 [S1, unofficial].
*   **Transfer Function Parameters:** `alpha0=0`, `alpha1=255`, `dataGamma=0.5` (typical for fluorescence microscopy) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Dependency Failure:** If `onnxruntime-web` is not installed as a peer dependency, the build fails with a Webpack error: 'Module not found: Error: Can't resolve 'onnxruntime-web'...' [S1, unofficial].
*   **Network Timeout:** The WASM code is fetched from a CDN. If the CDN does not respond within 10 seconds, an exception is thrown, halting initialization [S1, unofficial].
*   **Frame Integrity:** Without the watermark verification, corrupted or stale frames could lead to incorrect peak predictions [S1, unofficial].

## Operating characteristics
*   **Strengths:** Eliminates manual tuning for common datasets; lightweight enough for browser execution [S1, unofficial].
*   **Limitations:** Requires specific rendering conditions (green surface visibility); dependent on CDN availability for WASM; limited to predicting a single scalar parameter (`peak`) rather than full transfer function optimization [S1, unofficial].
*   **When to use:** When browsing many similar volume/surface pairs where manual peak selection is tedious [S1, unofficial].
*   **When not to use:** When full transfer function optimization (color, width, multiple peaks) is required, or when network access is restricted [S1, unofficial].

## Background
This method originates from the Janelia FlyLight web volume viewer project, designed for visualizing 3D and 4D confocal microscopy data in neurobiology research [S1, unofficial]. It builds on the FluoRender transfer function design by Wan et al., which uses a tent-shaped alpha function optimized for fluorescence data [S1, unofficial]. The implementation leverages ONNX Runtime Web to bring neural network inference to the browser, enabling real-time assistance without server-side computation [S1, unofficial].

## Sources
[S1] JaneliaSciComp/web-vol-viewer, https://github.com/JaneliaSciComp/web-vol-viewer, fetched 2026-10-26 (unofficial)
