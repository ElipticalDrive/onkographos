# B-mode Image Reconstruction

Also called: Image Formation Model

## Overview
B-mode Image Reconstruction is a physics-based forward projection method that synthesizes synthetic ultrasound images from a 3D volume by simulating the propagation and reflection of acoustic waves [S1]. It solves the problem of generating differentiable B-mode (brightness mode) images for inverse rendering and tomographic reconstruction, where the goal is to match a measured sinogram or raw RF data [G]. Unlike standard volumetric rendering which computes line integrals of density, this method explicitly models wave interactions at tissue interfaces using coupled recursion relations, capturing specular reflections and scattering [S1]. It is distinguished from [Space-Time Image Formation Model](3268-space-time-image-formation-model.md) by its focus on static spatial wave propagation rather than temporal dynamics, and from [NeFTY (Neural Field Thermal Tomography)](18902-nefty-neural-field-thermal-tomography.md) by its explicit acoustic physics model rather than thermal field approximation [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric representation of the medium (voxels), where each voxel $i$ is characterized by acoustic impedance $Z_i$ (or reflection coefficient $R_i$ and transmission coefficient $T_i$) [G].
*   **Output:** A 2D B-mode image, where pixel intensity corresponds to echo amplitude first differences, mapped to spatial coordinates of beam angle and depth [S1].

**Data Structures:**
The core data structure is a sparse matrix $A$ representing the coupled wave system [S1]. For a volume with $N$ voxels along a beam path, the matrix $A$ has dimensions $(2N+2) \times (2N+2)$ [S1]. The matrix encodes the recursion relations for forward ($g_i$) and backward ($d_i$) wave amplitudes [S1]. The non-zero entries are defined by indices $r, c$ and an integer $i$ ($0 \le i < N$) [S1]:

$$
A_{r,c} = \begin{cases} 
-T_{i+1 \rightarrow i} & r = 2i + 1, c = 2i + 3 \\
-T_{i \rightarrow i+1} & r = 2i + 2, c = 2i \\
1 & r = 2i + 2, c = 2i + 2 \\
-R_{i+1 \rightarrow i} & r = 2i + 2, c = 2i + 3 \\
0 & \text{otherwise}
\end{cases}
$$

This structure has a fixed bandwidth with at most three non-zero entries per row, resulting in $O(N)$ non-zero elements for $N$ voxels [S1].

**Algorithm Steps:**
1.  **Beam Direction Selection:** Define a set of beam directions originating from a virtual transducer position to create a fan-shaped acquisition pattern [S1].
2.  **Wave System Solving:** For each beam direction:
    a. Initialize the wave propagation system.
    b. Progressively solve the wave system at increasing voxel depths $k = 1, \dots, N$ [S1].
    c. At each step $k$, measure the returning echo amplitude $d_0^{(k)}$ at the transducer location [S1].
3.  **Depth Profile Generation:** Collect the sequence of echo amplitudes $\{d_0^{(1)}, \dots, d_0^{(N)}\}$ to form a depth profile representing the time-sequence of echoes [S1].
4.  **Image Construction:**
    a. Repeat steps 2-3 for all beam directions [S1].
    b. Map the spatial coordinates of the beam angle and depth to the 2D image grid [S1].
    c. Compute pixel intensities as the first differences of the echo amplitudes [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reconstruct_bmode(volume, transducer_pos, beam_angles, image_rows, image_cols):
    # volume: list of 1D arrays, each containing (R, T) coefficients for voxels along a ray
    # transducer_pos: tuple (x, y) of the virtual transducer
    # beam_angles: list of float angles in radians
    # image_rows, image_cols: integer dimensions of the output B-mode image
    image = [[0.0] * image_cols for _ in range(image_rows)]
    
    for angle in beam_angles:
        # Sample voxels along the ray path from transducer at given angle
        ray_voxels = []
        for depth in range(1, 100): # Max depth limit
            x = transducer_pos[0] + depth * cos(angle)
            y = transducer_pos[1] + depth * sin(angle)
            if not in_volume(x, y):
                break
            ray_voxels.append(volume_sample(x, y))
        N = len(ray_voxels)
        
        echo_amplitudes = []
        # Progressive solving at increasing depths k = 1 to N
        for k in range(1, N + 1):
            # Build sparse matrix A_k for current depth k
            size = 2 * k + 2
            A_k = [[0.0] * size for _ in range(size)]
            for i in range(k):
                R = ray_voxels[i].R
                T = ray_voxels[i].T
                # Fill matrix entries per evidence formula
                if 2 * i + 1 < size and 2 * i + 3 < size:
                    A_k[2 * i + 1][2 * i + 3] = -T
                if 2 * i + 2 < size and 2 * i < size:
                    A_k[2 * i + 2][2 * i] = -T
                if 2 * i + 2 < size and 2 * i + 2 < size:
                    A_k[2 * i + 2][2 * i + 2] = 1.0
                if 2 * i + 2 < size and 2 * i + 3 < size:
                    A_k[2 * i + 2][2 * i + 3] = -R
            # Solve linear system A_k * x = b (b represents incident wave)
            # Using a standard dense solver for simplicity as per sources
            x = solve_linear_system(A_k)
            # Extract echo amplitude d_0^(k) at transducer (index 0)
            d_0_k = x[0]
            echo_amplitudes.append(d_0_k)
        
        # Compute first differences and map to image grid
        for k in range(N):
            if k == 0:
                intensity = abs(echo_amplitudes[k])
            else:
                intensity = abs(echo_amplitudes[k] - echo_amplitudes[k - 1])
            # Map angle and depth to 2D grid coordinates
            row = int(image_rows * (k / N))
            col = int(image_cols * (angle / max_angle))
            if 0 <= row < image_rows and 0 <= col < image_cols:
                image[row][col] = intensity
    return image

def in_volume(x, y):
    # Check if coordinates fall within the volume bounds
    return True

def volume_sample(x, y):
    # Return voxel properties (R, T) at coordinates
    return type('Voxel', (), {'R': 0.1, 'T': 0.9})()

def solve_linear_system(A):
    # Standard dense linear solver (Gaussian elimination)
    n = len(A)
    M = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(A)]
    for i in range(n):
        pivot = M[i][i]
        for j in range(n + 1):
            M[i][j] /= pivot
        for k in range(n):
            if k != i:
                factor = M[k][i]
                for j in range(n + 1):
                    M[k][j] -= factor * M[i][j]
    return [M[i][n] for i in range(n)]
```

**Parameters:**
*   **Voxel Impedance/Reflection Coefficients:** Define the acoustic properties of the medium. Not given in the sources.
*   **Beam Angle Resolution:** Determines the angular spacing of the fan-shaped acquisition. Not given in the sources.
*   **Solver Type:** The sources note that a dense solver is used for simplicity, but the sparsity of $A$ permits more efficient factorization using banded linear solvers [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Solving the linear system $A$ requires numerical stability. The sources mention using a dense solver for simplicity, which may be less efficient for large $N$ [S1].
*   **Boundaries:** The matrix $A$ is constructed based on the voxel sequence along the ray. Incorrect ray tracing or voxel indexing will lead to incorrect wave propagation [G].
*   **Degenerate Input:** If the volume has no impedance variations ($R_i = 0$), the echo amplitudes will be zero, resulting in a black image [G].

## Subtopics

### Speckle Noise Injection
*   **Definition:** An optional post-processing stage that injects speckle as multiplicative noise with depth-dependent amplitude. The noise consists of a radially oriented term and a granular term [S1].
*   **Parameters:** The strength and granularity of the noise intensify as the signal-to-noise ratio declines in deeper regions [S1].
*   **When to choose:** Use when realistic ultrasound texture is required for visualization or training data generation, rather than pure physical simulation [G].

### Depth-Dependent Blurring
*   **Definition:** An optional post-processing stage that imposes depth-related blurring by convolving the image with a Gaussian kernel whose width grows linearly with depth [S1].
*   **Parameters:** The kernel width grows linearly with depth [S1].
*   **When to choose:** Use to simulate the attenuation and resolution loss inherent in ultrasound imaging at greater depths [G].

### Multi-Channel Image Reconstruction
*   **Definition:** A variant that reconstructs images using multiple receiver channels in parallel to increase throughput. Raw data is zero-padded in the frequency encoding axis (up to 192) and phase encoding axis (up to $192 \times \text{phaseFOV}$, where $\text{phaseFOV} < 1$ for rectangular field-of-view). Fast Fourier Transforms are performed using the FFTw library. Images are reconstructed using a separate process thread for each receiver channel. Multiple channel data are combined into a single magnitude image for display [S2].
*   **Parameters:** Zero-padding size (192 for frequency, $192 \times \text{phaseFOV}$ for phase). Number of parallel threads equal to the number of receiver channels [S2].
*   **When to choose:** Use when high throughput is required on multi-CPU workstations [S2].

## Operating characteristics
*   **Time Complexity:** The wave system solving step involves solving a linear system with a sparse matrix $A$ of size $(2N+2) \times (2N+2)$ with $O(N)$ non-zero elements. Using a dense solver, the complexity is $O(N^3)$ per beam, but the sparsity allows for $O(N)$ or $O(N \log N)$ with banded solvers [S1]. The total time is proportional to the number of beams times the cost per beam [G].
*   **Memory Complexity:** $O(N)$ to store the sparse matrix $A$ and wave amplitudes for each beam [S1].
*   **Measured Performance:** Not given in the sources. The sources note that the current implementation uses a dense solver for simplicity, which is not optimal for large $N$ [S1].
*   **Strengths:** Explicitly models acoustic physics, providing differentiable gradients for inverse problems. Captures realistic wave interactions like reflections and scattering [S1].
*   **Limitations:** Computationally expensive if dense solvers are used. Requires accurate acoustic property maps (impedance/reflection coefficients) [G].
*   **When to use:** When differentiable ultrasound simulation is needed for inverse rendering, tomographic reconstruction, or training data generation [G].
*   **When not to use:** When real-time performance is critical and approximate methods (like standard volumetric rendering) are sufficient [G].

## Background
B-mode Image Reconstruction in the context of differentiable rendering originates from the DiffUS framework, which introduces differentiable ultrasound rendering from volumetric imaging [S1]. The method builds on the physics of acoustic wave propagation, modeling the interaction of waves at tissue interfaces using coupled recursion relations. It is designed to bridge the gap between physical ultrasound simulation and computational imaging, enabling applications in inverse rendering and tomographic reconstruction. The multi-channel variant is described in the context of real-time volume rendered MRI for interventional guidance, highlighting the use of parallel processing for throughput [S2].

## Sources
[S1] DiffUS: Differentiable Ultrasound Rendering from Volumetric Imaging., https://doi.org/10.1007/978-3-032-06329-8_3, fetched 2026-10-26
[S2] Real-Time Volume Rendered MRI for Interventional Guidance, https://pmc.ncbi.nlm.nih.gov/articles/PMC2570028/, fetched 2026-10-27
