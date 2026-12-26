# Procedural Terrain JSON Schema

Also called: Procedural Terrain Storage Format (JSON)

## Overview
The Procedural Terrain JSON Schema defines a data structure for storing the minimal set of parameters required to reproduce a designed procedural terrain in external applications [S1, unofficial]. Unlike [Noise Layer Evaluation](7076-noise-layer-evaluation.md), which describes the runtime evaluation of a single layer, this schema defines the persistent storage format for a collection of layers and their global bounds [S1, unofficial].

## How it works
The schema represents a terrain as a root object containing an array of noise layers and global extrema [S1, unofficial]. Each layer defines a base noise frequency, a redistribution function (RD) for non-linear mapping, amplitude scaling, and optional masking against other layers [S1, unofficial].

### Inputs and Outputs
- **Input**: A JSON document conforming to the schema [S1, unofficial].
- **Output**: A set of parameters used to reconstruct the height field $H(i,j)$ by summing processed layers [S1, unofficial].

### Data Structures
The root object contains:
- `noiseLayers`: An array of layer objects [S1, unofficial].
- `maxValue`: The expected maximum value of the final terrain function [S1, unofficial].
- `minValue`: The expected minimum value of the final terrain function [S1, unofficial].

Each layer object contains:
- `baseNoise`: An object with a `frequency` field (number). This scaling is applied directly to the base noise (e.g., SimplexNoise) before any other processing [S1, unofficial].
- `rd`: An object containing `points`, an array of objects with `x` and `y` fields (numbers). These are equalized points used to construct the redistribution function [S1, unofficial].
- `preAmpShift`: A number added to the noise output before scaling [S1, unofficial].
- `ampScale`: A number multiplying the translated noise value [S1, unofficial].
- `maskLayerIndex`: An integer index pointing to another layer in `noiseLayers` used for masking [S1, unofficial].
- `maskMinValue`: A number representing the minimum value of the masked range [S1, unofficial].
- `maskMaxValue`: A number representing the maximum value of the masked range [S1, unofficial].

### Processing Steps
To evaluate the terrain at coordinates $(i,j)$:

1. **Initialize Sum**: Let $H(i,j) = 0$.
2. **Iterate Layers**: For each layer $k$ in `noiseLayers`:
    a. **Base Noise**: Compute $n_k = \text{BaseNoise}(i \cdot \text{baseNoise.frequency}, j \cdot \text{baseNoise.frequency})$ [S1, unofficial].
    b. **Redistribution**: Map $n_k$ through the redistribution function defined by `rd.points` to obtain $r_k$ [S1, unofficial].
    c. **Amplitude Scaling**: Compute the processed value $X_k$ using the formula:
       $$X_{i,j} = (r_k + \text{preAmpShift}) \times \text{ampScale}$$
    d. **Masking**: If `maskLayerIndex` is valid, retrieve the processed value $X_m$ from the layer at that index [G]. If $X_m$ falls outside the range $[\text{maskMinValue}, \text{maskMaxValue}]$, discard $X_k$ [S1, unofficial].
    e. **Accumulate**: Add $X_k$ to $H(i,j)$.
3. **Result**: The final height is $H(i,j)$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_terrain(json_data, i, j, base_noise_func):
    """
    Evaluates the procedural terrain defined by json_data at coordinates (i, j).
    
    Args:
        json_data: Dict conforming to the schema.
        i, j: Integer coordinates.
        base_noise_func: Function that takes (x, y) and returns a float.
        
    Returns:
        Float height value.
    """
    noise_layers = json_data['noiseLayers']
    total_height = 0.0
    processed_values = []

    for layer in noise_layers:
        # 1. Base Noise
        freq = layer['baseNoise']['frequency']
        noise_val = base_noise_func(i * freq, j * freq)

        # 2. Redistribution
        rd_points = layer['rd']['points']
        rd_val = interpolate_redistribution(rd_points, noise_val)

        # 3. Amplitude Scaling
        pre_amp_shift = layer['preAmpShift']
        amp_scale = layer['ampScale']
        x_val = (rd_val + pre_amp_shift) * amp_scale

        # 4. Masking
        mask_index = layer['maskLayerIndex']
        if mask_index is not None and 0 <= mask_index < len(noise_layers):
            masked_val = processed_values[mask_index]
            mask_min = layer['maskMinValue']
            mask_max = layer['maskMaxValue']
            if masked_val < mask_min or masked_val > mask_max:
                processed_values.append(0.0)
                continue

        processed_values.append(x_val)
        total_height += x_val

    return total_height

def interpolate_redistribution(points, x):
    """
    Interpolates y for a given x using the provided equalized points.
    Points are assumed sorted by x. Linear interpolation is used [G].
    """
    if not points:
        return x
    for k in range(len(points) - 1):
        p1 = points[k]
        p2 = points[k+1]
        if p1['x'] <= x <= p2['x']:
            if p2['x'] == p1['x']:
                return p1['y']
            t = (x - p1['x']) / (p2['x'] - p1['x'])
            return p1['y'] + t * (p2['y'] - p1['y'])
    if x < points[0]['x']:
        return points[0]['y']
    return points[-1]['y']
```

### Parameters and Edge Cases
- **Base Noise Consistency**: The application rendering the terrain must use the same base noise implementation (e.g., Perlin's reference Simplex) as the design tool [S1, unofficial].
- **Masking Order**: The schema does not explicitly define evaluation order, but masking implies access to the processed value of the target layer [G].
- **Redistribution Construction**: The `rd.points` are equalized points; the exact interpolation method is not specified in the schema but is implemented by the application [G].

## Operating characteristics
Not given in the sources.

## Background
The schema was introduced in a thesis on terrain synthesis using noise [S1, unofficial]. It was designed to allow procedural terrains to be exported from a design tool and imported into applications for rendering [S1, unofficial]. The approach uses noise layers, redistribution functions, and masking to create varied terrain features [S1, unofficial].

## Sources
[S1] Terrain synthesis using noise, https://trepo.tuni.fi/handle/10024/101043, fetched 2026-10-26 (unofficial)
