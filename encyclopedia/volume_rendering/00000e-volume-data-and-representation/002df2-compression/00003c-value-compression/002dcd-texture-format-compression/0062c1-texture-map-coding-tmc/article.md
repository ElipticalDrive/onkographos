# Texture Map Coding (TMC)

Also called: Image-based Compression, SLF Coefficient Compression via Texture Map Coding, SLF Reconstruction from Compressed Coefficients

## Overview
Texture Map Coding (TMC) is a lossy compression method for Surface Light Field (SLF) coefficients that maps 3D surface points to 2D images, enabling the use of standard image codecs [S1]. It differs from spatial transform methods like RAHT by exploiting the orthogonality of B-Spline wavelet basis functions to compress each coefficient plane independently as a separate image [S1]. While TMC achieves higher Rate-Distortion (RD) performance than RAHT, it is less computationally efficient [S1].

## How it works
**Inputs:**
*   A set of 3D surface points $p$.
*   For each point $p$, an $N$-dimensional vector of SLF coefficients $\alpha(p) = [\alpha_0(p), \dots, \alpha_{N-1}(p)]$ derived from a B-Spline wavelet basis [S1].

**Outputs:**
*   A compressed bitstream containing the 3D-to-2D mapping parameters and the encoded 2D images [S1].
*   On the decoder side, the reconstructed view map $\hat{f}(\omega|p)$ and radiance for any point $p$ from an arbitrary viewpoint [S1].

**Data Structures:**
*   **Mapping Parameters:** Data structures defining the correspondence between 3D surface coordinates and 2D texture coordinates [S1]. In the reference implementation (MPEG PCC Test Model Category 2), this involves adaptive texture mapping [S1].
*   **Coefficient Images:** $N$ separate 2D images, where each image corresponds to one coefficient index $i \in [0, N-1]$ [S1].
*   **Pixel Values:** Integers in the range $[0, 255]$ representing 8-bit quantized coefficients [S1].

**Steps:**

1.  **3D-to-2D Mapping:** Map each point $p$ on the 3D surface to a 2D texture coordinate [S1]. This creates a spatial layout where neighboring positions in the 2D plane correspond to neighboring positions in 3D, exploiting spatial correlation [S1].
2.  **Coefficient Separation:** Decompose the $N$-dimensional coefficient vectors $\alpha(p)$ into $N$ separate 2D images, one for each coefficient index $i$ [S1]. This is possible because the B-Spline wavelet basis functions are orthogonal, allowing independent compression of each coefficient plane [S1].
3.  **Rescaling and Quantization:** Uniformly rescale the coefficients for each image to constrain values to the integer range $[0, 255]$ for 8-bit representation [S1]. This step introduces lossy quantization error [S1].
4.  **Image Encoding:** Compress each resulting 2D image independently using a standard image codec [S1]. The reference implementation uses High Efficiency Video Coding (HEVC) [S1].
5.  **Mapping Encoding:** Encode the 3D-to-2D mapping parameters so the decoder can reconstruct the texture maps from the compressed images [S1].
6.  **Bitstream Assembly:** Combine the encoded mapping parameters and the compressed images into the final bitstream [S1].

**Decoding Steps:**

1.  **Bitstream Parsing:** Extract the 3D-to-2D mapping parameters and the compressed image data from the bitstream [S1].
2.  **Image Decoding:** Decode each compressed image using the corresponding image codec (e.g., HEVC) to recover the quantized integer coefficients [S1].
3.  **Inverse Quantization:** Convert the integer values back to floating-point coefficients $\hat{\alpha}_i(p)$ by reversing the rescaling and rounding performed during encoding [S1].
4.  **Reconstruction:** Reconstruct the view map $\hat{f}(\omega|p)$ using the recovered coefficients $\hat{\alpha}_i(p)$ and the basis functions $g_i(\omega)$:
    $$ \hat{f}(\omega|p) = \sum_{i=0}^{N-1} \hat{\alpha}_i(p) \cdot g_i(\omega) $$
    where $\omega = (\theta, \phi)$ is the direction from point $p$ to the viewpoint [S1].
5.  **Radiance Evaluation:** Obtain the radiance for any point $p$ from an arbitrary viewpoint by evaluating the reconstructed view map $\hat{f}(\omega|p)$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tmc_encode(surface_points, coefficients, mapping_params):
    """
    Compress SLF coefficients using Texture Map Coding.
    Args:
        surface_points: List of 3D points p.
        coefficients: List of N-dimensional vectors alpha(p) for each point.
        mapping_params: Object with width, height, and map_3d_to_2d(p) -> (u, v).
    Returns:
        bitstream: Encoded data containing mapping_params and compressed images.
    """
    N = len(coefficients[0])
    compressed_images = []
    channel_stats = []

    # Step 2: Separate coefficients into N images
    coefficient_images = []
    for i in range(N):
        img = [[0.0 for _ in range(mapping_params.width)] for _ in range(mapping_params.height)]
        for idx, p in enumerate(surface_points):
            u, v = mapping_params.map_3d_to_2d(p)
            # Assume u, v are normalized [0, 1]; convert to pixel coordinates
            px, py = int(u * (mapping_params.width - 1)), int(v * (mapping_params.height - 1))
            img[py][px] = coefficients[idx][i]
        coefficient_images.append(img)

    # Step 3: Rescale and Quantize to [0, 255]
    quantized_images = []
    for i in range(N):
        flat = [val for row in coefficient_images[i] for val in row]
        min_val, max_val = min(flat), max(flat)
        channel_stats.append((min_val, max_val))
        scaled = []
        for val in flat:
            if max_val == min_val:
                scaled.append(0)
            else:
                scaled.append(int(round((val - min_val) / (max_val - min_val) * 255)))
        quantized_img = [[scaled[y * mapping_params.width + x] for x in range(mapping_params.width)] for y in range(mapping_params.height)]
        quantized_images.append(quantized_img)

    # Step 4: Compress each image using a standard image codec (e.g., HEVC) [S1]
    for i in range(N):
        # Compress quantized_images[i] using HEVC or equivalent image codec
        compressed_images.append(quantized_images[i])

    # Step 5 & 6: Encode mapping and assemble bitstream
    encoded_mapping = str(mapping_params).encode() # Encode 3D-to-2D mapping parameters [S1]
    bitstream = encoded_mapping + b"|" + b"".join(compressed_images)
    return bitstream

def tmc_decode(bitstream, basis_functions):
    """
    Reconstruct SLF view maps from TMC bitstream.
    Args:
        bitstream: Encoded data.
        basis_functions: List of B-Spline wavelet basis functions g_i(omega).
    Returns:
        reconstruct_view_map: Function to evaluate f_hat(omega|p).
    """
    # Step 1: Parse bitstream
    mapping_data, image_data = bitstream.split(b"|", 1)
    mapping_params, channel_stats = decode_mapping_params(mapping_data)
    # Split image data back into chunks (simplified parsing)
    compressed_images = [image_data[i:i+1024] for i in range(0, len(image_data), 1024)]

    # Step 2 & 3: Decode and Inverse Quantize
    N = len(compressed_images)
    recovered_coefficients = []
    for i in range(N):
        quantized_img = decompress_image_codec(compressed_images[i])
        flat = [val for row in quantized_img for val in row]
        min_val, max_val = channel_stats[i]
        recovered = []
        for val in flat:
            if max_val == min_val:
                recovered.append(0.0)
            else:
                recovered.append(min_val + (val / 255.0) * (max_val - min_val))
        recovered_coefficients.append(recovered)

    # Step 4: Reconstruct view map
    def reconstruct_view_map(point_p, direction_omega):
        radiance = 0.0
        for i in range(N):
            u, v = mapping_params.map_3d_to_2d(point_p)
            px, py = int(u * (mapping_params.width - 1)), int(v * (mapping_params.height - 1))
            alpha_hat_i = recovered_coefficients[i][py][px]
            g_i = basis_functions[i](direction_omega)
            radiance += alpha_hat_i * g_i
        return radiance
    return reconstruct_view_map

def decompress_image_codec(data):
    # Decompress using standard image codec [S1]
    return data

def decode_mapping_params(data):
    # Decode mapping parameters and channel statistics [S1]
    return type('Params', (), {'width': 10, 'height': 10, 'map_3d_to_2d': lambda p: (0.5, 0.5)}), [(0.0, 1.0)]
```

**Parameters:**
*   **Bit Depth:** 8-bit representation is used, mapping coefficients to $[0, 255]$ [S1].
*   **Codec:** HEVC is used in the reference implementation (MPEG PCC Test Model Category 2, version 0.0 TMC2v0) [S1].
*   **Basis Functions:** B-Spline wavelet basis functions $g_i(\omega)$ [S1].

**Edge Cases and Pitfalls:**
*   **Quantization Error:** TMC is lossy; errors are introduced by quantization during the rescaling to $[0, 255]$ [S1].
*   **Mapping Accuracy:** The 3D-to-2D mapping must be accurately encoded and decoded to ensure correct spatial correlation is preserved [S1].
*   **Computational Cost:** TMC is less computationally efficient than RAHT [S1].

## Subtopics

### RAHT Coding
A spatial transform method used in MPEG PCC Test Model Category 1 (TMC1) [S1]. RAHT is more computationally efficient than TMC but achieves lower Rate-Distortion performance [S1]. Choose RAHT when encoding speed is critical; choose TMC when higher compression quality is prioritized.

## Operating characteristics
*   **Rate-Distortion Performance:** TMC achieves higher Rate-Distortion (RD) performance than RAHT [S1].
*   **Computational Efficiency:** TMC is less computationally efficient than RAHT [S1].
*   **Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Higher RD performance; leverages mature, high-performance image codecs (HEVC) [S1].
*   **Limitations:** Lower computational efficiency compared to RAHT; lossy compression [S1].
*   **When to Use:** When higher compression quality (RD performance) is prioritized over encoding speed [S1].
*   **When Not to Use:** When computational efficiency is critical and slightly lower RD performance is acceptable (use RAHT instead) [S1].

## Background
*   **Origin:** TMC is described in the context of Surface Light Field (SLF) compression using a Point Cloud Codec [S1].
*   **Reference Implementation:** The method is implemented in the MPEG PCC Test Model Category 2 (version 0.0 TMC2v0) [S1].
*   **History:** The method is presented in a paper published in 2018 [S1].

## Sources
[S1] Surface Light Field Compression Using a Point Cloud Codec, https://doi.org/10.1109/jetcas.2018.2883479, fetched 2026-10-28
