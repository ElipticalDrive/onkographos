# 2D White Noise Texture Generation

Also called: 2D Random Noise Texture Generation, Noise Texture Generation, Viewport noise texture, White Noise Generation

## Overview
This method generates a 2D texture filled with random values, typically used for noise-based effects such as SSAO variation [S1, unofficial] or volumetric dithering and fine detail [S2, unofficial]. It differs from procedural noise functions (like Perlin or Simplex noise) by producing uncorrelated, high-frequency random values rather than smooth, spatially structured patterns [G].

## How it works
The method generates random data on the CPU, formats it into a specific texture layout, and uploads it to the GPU [S1, unofficial][S2, unofficial][S3, unofficial]. Two distinct approaches are documented: one generating normalized 3D vectors for directional noise [S1, unofficial], and another generating scalar luminance values for dithering [S2, unofficial][S3, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `side`: Integer dimension of the square texture, determining the resolution [S1, unofficial].
    *   `width`, `height`: Viewport dimensions for non-square textures [S3, unofficial].
    *   Random number generator state [S1, unofficial][S3, unofficial].
*   **Outputs**:
    *   A GPU-accessible 2D texture object [S1, unofficial][S2, unofficial][S3, unofficial].

### Data Structures
The source data is stored in a 1D array or linear memory block before upload [S1, unofficial][S3, unofficial]. The layout depends on the target format:
1.  **Vector Format (SSAO/Directional)**:
    *   Type: `glm::vec3` (or equivalent 3-component float vector) [S1, unofficial].
    *   Size: `side * side` elements [S1, unofficial].
    *   Content: Each element is a normalized 3D vector with components in $[-1.0, 1.0]$ [S1, unofficial].
2.  **Scalar Format (Dithering)**:
    *   Type: `unsigned char` (8-bit integer) or `float` (16-bit) [S2, unofficial][S3, unofficial].
    *   Size: `width * height` elements [S3, unofficial].
    *   Content: Random bytes in $[0, 255]$ or random floats [S2, unofficial][S3, unofficial].

### Steps
1.  **Initialize Random Number Generator (RNG)**:
    *   Seed the RNG using `std::random_device` with `std::mt19937` [S1, unofficial] or `std::srand(std::time(NULL))` [S3, unofficial].
    *   Create a uniform distribution over the desired range: $[-1.0, 1.0]$ for vector generation [S1, unofficial], or $[0, 255]$ for byte generation [S3, unofficial].
2.  **Generate Noise Data**:
    *   Allocate memory for the texture data [S1, unofficial][S3, unofficial].
    *   **For Vector Noise [S1, unofficial]**:
        *   Loop $i$ from $0$ to $side \times side - 1$:
        *   Generate three independent uniform random values $x, y, z \in [-1.0, 1.0]$ [S1, unofficial].
        *   Construct a vector $\mathbf{v} = (x, y, z)$ [S1, unofficial].
        *   Normalize $\mathbf{v}$: $\mathbf{v}_{norm} = \frac{\mathbf{v}}{\|\mathbf{v}\|}$ [S1, unofficial].
        *   Store $\mathbf{v}_{norm}$ in the array [S1, unofficial].
    *   **For Scalar Noise [S2, unofficial][S3, unofficial]**:
        *   Loop $i$ from $0$ to $width \times height - 1$:
        *   Generate a random value [S2, unofficial][S3, unofficial].
        *   If using `R16` format, set the `r` component to a random float and leave other components unspecified (likely 0) [S2, unofficial].
        *   If using `R8` format, fill the array with random bytes in the range $[0, 255]$ using a pointer loop [S3, unofficial].
3.  **Create and Configure Texture**:
    *   Create a `GL_TEXTURE_2D` object [S1, unofficial][S3, unofficial].
    *   Set dimensions: `side x side` [S1, unofficial] or `width x height` [S3, unofficial].
    *   Set internal format:
        *   `GL_RGB32F` for vector noise [S1, unofficial].
        *   `R16` for scalar float noise [S2, unofficial].
        *   `GL_R8` for scalar byte noise [S3, unofficial].
    *   Set pixel data type: `GL_FLOAT` [S1, unofficial] or `GL_UNSIGNED_BYTE` [S3, unofficial].
    *   Upload data using `glTexImage2D` [S1, unofficial][S3, unofficial].
4.  **Set Texture Parameters**:
    *   **Filtering**:
        *   `GL_LINEAR` for both `GL_TEXTURE_MIN_FILTER` and `GL_TEXTURE_MAG_FILTER` [S1, unofficial].
        *   `GL_NEAREST` for both filters [S3, unofficial].
    *   **Wrapping**:
        *   `GL_REPEAT` [S3, unofficial].
        *   `GL_MIRROR` [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def generate_white_noise_texture_vector(side):
    """
    Generates a 2D texture of normalized 3D vectors.
    Used for SSAO variation [S1, unofficial].
    """
    # 1. Initialize RNG
    rng = random.Random()
    
    texture_data = []
    
    # 2. Generate Data
    for _ in range(side * side):
        # Generate 3 independent uniform values in [-1.0, 1.0]
        x = rng.uniform(-1.0, 1.0)
        y = rng.uniform(-1.0, 1.0)
        z = rng.uniform(-1.0, 1.0)
        
        # Normalize the vector
        length = math.sqrt(x*x + y*y + z*z)
        if length == 0:
            length = 1e-6 # Guard against zero vector [G]
        texture_data.append((x/length, y/length, z/length))
        
    return texture_data

def generate_white_noise_texture_scalar(width, height):
    """
    Generates a 2D texture of random scalar values.
    Used for dithering [S2, unofficial][S3, unofficial].
    """
    texture_data = []
    
    # 3. Generate Data (Byte format [S3, unofficial])
    for _ in range(width * height):
        # Generate random byte in [0, 255]
        val = random.randint(0, 255)
        texture_data.append(val)
        
    return texture_data
```

### Edge Cases and Pitfalls
*   **Zero Vector Normalization**: When generating random vectors, there is a non-zero probability of generating a $(0,0,0)$ vector. The normalization step must handle this to avoid division by zero [G].

## Subtopics

### [Turing Reaction-Diffusion Noise Generation](12185-turing-reaction-diffusion-noise-generation.md)
Generates initial noise textures with smooth, large 'spots' using Turing's reaction-diffusion equations. It replaces standard white noise for better visual representation of tensor fields. It sets itself apart from 2D White Noise Texture Generation by producing correlated, spatially structured patterns rather than uncorrelated random values [G].

## Operating characteristics
*   **Time Complexity**: $O(N)$ where $N$ is the number of pixels (or $side^2$) [S1, unofficial][S2, unofficial][S3, unofficial]. The generation is a simple loop with constant-time operations per pixel.
*   **Memory Complexity**: $O(N)$ for storing the texture data on the CPU and GPU [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Performance**: Generation is extremely fast on the CPU. Upload to GPU is a one-time cost. Sampling is $O(1)$ on the GPU.
*   **Strengths**: Simple to implement; suitable for dithering and stochastic sampling [S1, unofficial][S2, unofficial].
*   **Limitations**: No spatial coherence; high-frequency noise can appear grainy or aliased if not filtered [S1, unofficial][S3, unofficial]. Not suitable for organic or structured noise patterns [S1, unofficial].
*   **When to use**: SSAO variation [S1, unofficial], volumetric dithering [S2, unofficial], fine detail addition [S2, unofficial].
*   **When not to use**: When smooth, continuous noise is required (use Perlin/Simplex) [G]. When correlated structures are needed (use Reaction-Diffusion) [S1, unofficial].

## Background
White noise textures are a fundamental component in computer graphics, particularly in real-time rendering for anti-aliasing, dithering, and stochastic sampling techniques. The specific implementations cited here are from modern GPU-based volume rendering and visualization projects [S1, unofficial][S2, unofficial][S3, unofficial]. The use of normalized random vectors for SSAO is a common technique in deferred shading pipelines [S1, unofficial]. The scalar noise generation for volumetric smoke is used to add fine-scale detail and reduce banding artifacts [S2, unofficial][S3, unofficial].

## Sources
[S1] ajaspe/ssvdag, https://github.com/ajaspe/ssvdag, fetched 2026-10-24 (unofficial)
[S2] furkanunsal42/VolumetricSmoke, https://github.com/furkanunsal42/VolumetricSmoke, fetched 2026-10-26 (unofficial)
[S3] GitHub - m-pilia/volume-raycasting: Simple visualiser based on GPU ..., https://github.com/m-pilia/volume-raycasting, fetched 2026-10-27 (unofficial)
