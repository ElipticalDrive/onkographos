# Transfer Function Serialization

Also called: JSON Volume Preset Configuration, Volume Transfer Function Preset, bone.json/muscle.json preset, loadTransferFunction, saveTransferFunction

## Overview
Transfer Function Serialization converts in-memory volume rendering classification parameters into a persistent format for storage or transmission, and reconstructs them at runtime [S2, unofficial]. It differs from [Transfer Function Texture Layout & I/O](52-transfer-function-serialization.md#transfer-function-texture-layout--io) by using structured text (JSON) rather than binary image data, allowing for human-readable editing and precise parameter control, whereas the texture variant packs multiple functions into a single PNG for efficient batch loading [S1, unofficial][S3, unofficial].

## How it works
### Inputs and Outputs
* **Input**: An in-memory representation of the transfer function, including color controls, opacity controls, Gaussian objects, and lighting properties [S1, unofficial][S2, unofficial].
* **Output**: A JSON string or file containing the serialized parameters [S1, unofficial][S2, unofficial].

### Data Structures
#### JSON Structure (S1)
The primary JSON structure for a single transfer function includes:
* `resolution`: Integer representing the scalar range resolution [S1, unofficial].
* `alphaArray`: An object with `encoding` set to `"BASE64"` and `data` as a base64-encoded string of the alpha array [S1, unofficial].
* `colorControls`: A list of objects, each containing `position` (float) and `color` (vec3f) [S1, unofficial].
* `opacityControl`: A list of objects, each containing `position` (vec2f) [S1, unofficial].
* `gaussianObjects`: A list of objects, each containing `mean` (float), `sigma` (float), and `heightFactor` (float) [S1, unofficial].

#### VTK Preset Structure (S2)
A secondary structure used in VTK-based renderers includes:
* `color_transfer`: List of 4-element float arrays `[scalar, r, g, b]` [S2, unofficial].
* `scalar_opacity`: List of 2-element float arrays `[scalar, alpha]` [S2, unofficial].
* `gradient_opacity`: Null or list [S2, unofficial].
* `specular`: Float [S2, unofficial].
* `specular_power`: Integer [S2, unofficial].
* `ambient`: Float [S2, unofficial].
* `diffuse`: Float [S2, unofficial].
* `shade`: Boolean [S2, unofficial].
* `interpolation`: Boolean [S2, unofficial].

### Steps
1. **Serialize Color Controls**: For each color control point with scalar value $s$ and color $(r, g, b)$, create an array `[s, r, g, b]`, append it to the `color_transfer` list, then append `[0.5, 0.0]` to each entry [S2, unofficial].
2. **Serialize Opacity Controls**: For each opacity control point with scalar value $s$ and alpha $\alpha$, create an array `[s, \alpha]`, append it to the `scalar_opacity` list, then append `[0.25, 0.0]` to each entry [S2, unofficial].
3. **Serialize Lighting and Properties**: Extract `specular`, `specular_power`, `ambient`, `diffuse`, `shade`, and `interpolation` values from the transfer function object and assign them to the corresponding keys in the JSON structure [S2, unofficial].
4. **Serialize Gaussian Objects**: For each Gaussian object with mean $\mu$, sigma $\sigma$, and height factor $h$, create an object `{"mean": \mu, "sigma": \sigma, "heightFactor": h}` and append it to the `gaussianObjects` list [S1, unofficial].
5. **Serialize Alpha Array**: Encode the raw alpha array data using Base64 and store it in the `alphaArray` object with `encoding: "BASE64"` [S1, unofficial].
6. **Finalize JSON**: Construct an `OrderedDict` (or equivalent structure) containing all keys and serialize to a JSON string with indentation for persistence [S2, unofficial].

### Formulas
During deserialization, linear interpolation is used to sample colors between control points [S1, unofficial]:
$$w = \frac{|pos - p_{left}|}{|p_{right} - p_{left}|}$$
$$C = \text{mix}(C_{left}, C_{right}, w)$$
where $pos$ is the query scalar, $p_{left}$ and $p_{right}$ are adjacent control positions, $C_{left}$ and $C_{right}$ are their colors, and $\text{mix}(a, b, w) = a + w(b - a)$ [G].

### Parameters
Typical values are not given in the sources.

### Pitfalls
* **Missing Keys**: If `position` or `color` is missing in `colorControls`, or `mean`, `sigma`, or `heightFactor` is missing in `gaussianObjects`, the control is silently skipped [S1, unofficial]. Implementers must validate key presence before processing [G].
* **Format Ambiguity**: The S2 format appends extra values (`[0.5, 0.0]` to color entries and `[0.25, 0.0]` to opacity entries) to control arrays [S2, unofficial]. Deserializers must handle both 4-element and 6-element arrays for color, and 2-element and 4-element arrays for opacity, depending on the source format [G].
* **Base64 Encoding**: The alpha array is base64-encoded [S1, unofficial]. Ensure the decoding step correctly handles the string-to-bytes conversion [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import base64
import json

def serialize_transfer_function_json(tf):
    """Serializes a transfer function object to JSON.
    Supports both the S1 structure (explicit controls) and S2 structure (VTK preset)."""
    data = {}
    
    # S1: Resolution and Alpha Array
    if hasattr(tf, 'resolution'):
        data['resolution'] = tf.resolution
    if hasattr(tf, 'alpha_array'):
        encoded_alpha = base64.b64encode(tf.alpha_array).decode('utf-8')
        data['alphaArray'] = {'encoding': 'BASE64', 'data': encoded_alpha}
        
    # S2: Color Transfer
    if hasattr(tf, 'color_controls'):
        color_transfer = []
        for control in tf.color_controls:
            entry = [control.scalar, control.r, control.g, control.b]
            entry.extend([0.5, 0.0])
            color_transfer.append(entry)
        data['color_transfer'] = color_transfer
        
    # S2: Scalar Opacity
    if hasattr(tf, 'opacity_controls'):
        scalar_opacity = []
        for control in tf.opacity_controls:
            entry = [control.scalar, control.alpha]
            entry.extend([0.25, 0.0])
            scalar_opacity.append(entry)
        data['scalar_opacity'] = scalar_opacity
        
    # S1: Gaussian Objects
    if hasattr(tf, 'gaussian_objects'):
        gaussian_objects = []
        for gauss in tf.gaussian_objects:
            gaussian_objects.append({
                'mean': gauss.mean,
                'sigma': gauss.sigma,
                'heightFactor': gauss.height_factor
            })
        data['gaussianObjects'] = gaussian_objects
        
    # S2: Lighting and Properties
    if hasattr(tf, 'specular'): data['specular'] = tf.specular
    if hasattr(tf, 'specular_power'): data['specular_power'] = tf.specular_power
    if hasattr(tf, 'ambient'): data['ambient'] = tf.ambient
    if hasattr(tf, 'diffuse'): data['diffuse'] = tf.diffuse
    if hasattr(tf, 'shade'): data['shade'] = tf.shade
    if hasattr(tf, 'interpolation'): data['interpolation'] = tf.interpolation
    data['gradient_opacity'] = None
    
    return json.dumps(data, indent=4)

def deserialize_transfer_function_json(json_str):
    """Deserializes a JSON string back into a transfer function object."""
    data = json.loads(json_str)
    tf = TransferFunction()
    
    if 'resolution' in data: tf.resolution = data['resolution']
    if 'alphaArray' in data:
        tf.alpha_array = base64.b64decode(data['alphaArray']['data'])
        
    if 'color_transfer' in data:
        for entry in data['color_transfer']:
            scalar, r, g, b = entry[0], entry[1], entry[2], entry[3]
            tf.add_color_control(scalar, r, g, b)
            
    if 'scalar_opacity' in data:
        for entry in data['scalar_opacity']:
            scalar, alpha = entry[0], entry[1]
            tf.add_opacity_control(scalar, alpha)
            
    if 'gaussianObjects' in data:
        for obj in data['gaussianObjects']:
            if 'mean' in obj and 'sigma' in obj and 'heightFactor' in obj:
                tf.add_gaussian_object(obj['mean'], obj['sigma'], obj['heightFactor'])
                
    if 'specular' in data: tf.specular = data['specular']
    if 'specular_power' in data: tf.specular_power = data['specular_power']
    if 'ambient' in data: tf.ambient = data['ambient']
    if 'diffuse' in data: tf.diffuse = data['diffuse']
    if 'shade' in data: tf.shade = data['shade']
    if 'interpolation' in data: tf.interpolation = data['interpolation']
        
    return tf
```

## Subtopics

### Transfer Function Texture Layout & I/O
Stores multiple transfer functions in a single PNG image for persistence and loading, with fixed width and variable height [S3, unofficial]. The width is fixed at 4096 pixels, and the height equals the number of transfer functions (`nrfunctions`) [S3, unofficial]. Each row corresponds to one transfer function [S3, unofficial]. The format is `QImage::Format_ARGB32_Premultiplied` [S3, unofficial]. On load, the image is converted to ARGB32_Premultiplied if needed, a buffer of size `4096 * 4 * image.height()` is allocated, and image bits are copied [S3, unofficial]. On save, a `QImage` is constructed from the buffer with width 4096 and height `nrfunctions`, then saved as PNG [S3, unofficial]. This method is chosen when batch loading multiple transfer functions is required, offering a compact binary representation compared to JSON [S3, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] wilsonCernWq/TransferFunctionModule, https://github.com/wilsonCernWq/TransferFunctionModule, fetched 2026-10-27 (unofficial)
[S2] Volume Renderer with VTK - yuta-hi, https://github.com/yuta-hi/volume-renderer, fetched 2026-10-29 (unofficial)
[S3] mversiotech/volume-rendering-demo, https://github.com/mversiotech/volume-rendering-demo, fetched 2026-10-26 (unofficial)
