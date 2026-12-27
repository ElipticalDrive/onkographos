# Custom Hardware Rendering
## Overview
Custom Hardware Rendering is a direct volume rendering technique implemented via dedicated, non-standard graphics hardware [S2, unofficial]. It was developed to meet the demand for real-time volume rendering systems when general-purpose CPUs and GPUs lacked sufficient processing power [S1]. Unlike software-based approaches or standard GPU pipelines, these systems use specialized, often reconfigurable hardware blocks to perform parallel sampling, shading, and compositing [G]. They are distinguished by their ability to achieve interactive frame rates on regular data sets through highly regular, fixed-function computation, though they suffer from high development costs and limited memory scalability [S1].

## How it works
Custom hardware rendering systems map volume data to on-chip or dedicated memory and utilize specialized pipelines to execute the volume rendering equation in parallel [G]. The architecture typically consists of multiple identical rendering pipelines or distinct processing stages (e.g., voxel processors and sample processors) that traverse data in memory order [S1].

### Inputs and Outputs
* Input: A 3D volume dataset (typically regular grids, e.g., $256^3$) and camera parameters [S1].
* Output: A 2D rendered image (pixel colors) [S1].

### Data Structures
* Volume Data: Stored in on-chip buffers or dedicated memory banks. The layout is typically linear or slice-based to support memory-order traversal [S1].
* Pipeline State: Registers for intermediate values such as transmittance ($T_i$), density ($\sigma_i$), and accumulated color [S3].

### Algorithm Steps
The core computation follows the standard volume rendering integral, optimized for hardware parallelism [S1, S3].
1. Data Traversal: Voxel processors traverse the volume data slice-by-slice or ray-by-ray in memory order [S1].
2. Sampling: For each sample point $i$ along a ray, the density $\sigma_i$ and color $c_i$ are retrieved. In neural rendering contexts (e.g., NeRF), $c_i$ is the output of an activation function (sigmoid) applied to network outputs [S3].
3. Transmittance Update: The transmittance is updated using the exponential of the optical depth. A CORDIC module or multiplier calculates $\exp(-\sigma_i \cdot \delta_i)$ [S3].
   * Calculate $T_{i+1} = T_i \cdot \exp(-\sigma_i \cdot \delta_i)$ [S3].
   * Here, $\delta_i = x_{i+1} - x_i$ is the distance between adjacent samples [S3].
4. Weight Calculation: Calculate the contribution weight for the current sample.
   * Calculate $w_i = T_i - T_{i+1}$ (equivalent to $T_i \cdot (1 - \exp(-\sigma_i \cdot \delta_i))$) [S3].
5. Color Accumulation: Multiply the weight by the sample color and accumulate into the pixel buffer.
   * Accumulate weighted colors $w_i \cdot c_i$ until the final color $C(r)$ for the pixel is obtained [S3].
6. Iteration: Replace $T_i$ with $T_{i+1}$ and repeat for the next sample point until the ray exits the volume or a maximum number of samples is reached [S3].

### Formulas
The classic volume rendering equation is computed as [S3]:
$$ C(r) = \sum_{i=1}^{N} T_i \cdot (1 - \exp(-\sigma_i \cdot \delta_i)) \cdot c_i $$
Where:
* $C(r)$ is the final color of the ray [S3].
* $N$ is the number of samples [S3].
* $T_i = \exp(\sum_{j=1}^{i-1} -\sigma_j \cdot \delta_j)$ is the transmittance up to sample $i$ [S3].
* $\sigma_i$ is the volume density at sample $i$ [S3].
* $c_i$ is the sample color after activation [S3].
* $\delta_i$ is the step size [S3].
This is often rewritten for hardware efficiency as [S3]:
$$ C(r) = \sum_{i=1}^{N} (T_i - T_{i+1}) \cdot c_i $$
$$ T_{i+1} = T_i \cdot \exp(-\sigma_i \cdot \delta_i) $$

### Parameters
* Pipeline Count: Systems like Cube used eight identical rendering pipelines [S1].
* Resolution: Cube rendered a $256^3$ volume at 30 fps [S1].
* Sample Points: In neural rendering implementations (e.g., ICARUS), 128 sample points per ray are common for fine rendering [S3].

### Edge Cases and Pitfalls
* Memory Bandwidth: Out-of-core solutions are generally not viable due to the high bandwidth required for real-time rendering [S1].
* Perspective: Early custom hardware (e.g., Cube, VolumePro) struggled with perspective rendering, often relying on hybrid-order algorithms like Shear-Warp [S1].
* Development Cost: Changing or extending custom hardware is tedious and costly compared to software or GPU-based solutions [S1].

## Subtopics

### Volume Rendering Unit (VRU)
A dedicated hardware module designed to render final pixel colors by compressing the colors and densities of all sample points in a ray into a single pixel color [S3]. It significantly reduces off-chip memory access compared to CPU-based rendering [S3]. For example, in NeRF implementations, a CPU must output colors and densities for 128 sample points per ray, whereas a VRU outputs only the final color of one pixel, reducing data exchange to approximately 0.586% of the original volume [S3]. It uses CORDIC modules for exponential calculations and accumulates weighted colors directly on-chip [S3]. The unit operates by using a registered transmittance $T_i$ in two parallel calculations: 1) multiplying $T_i$ with $\exp(-\sigma_i \cdot \delta_i)$ to obtain $T_{i+1}$, and 2) subtracting $T_{i+1}$ from $T_i$ to generate the weight $T_i \cdot (1 - \exp(-\sigma_i \cdot \delta_i))$ [S3]. After these operations, $T_i$ is replaced by $T_{i+1}$ for the next accumulation step [S3]. Once the coefficient for $c_i$ is found, it is multiplied with $c_i$ to yield the weighted color, and accumulations proceed until the final pixel color is obtained [S3]. The computation follows the equation $C(r) = \sum_{i=1}^{N} (T_i - T_{i+1}) \cdot c_i$, where $T_{i+1} = T_i \cdot \exp(-\sigma_i \cdot \delta_i)$ [S3].

## Operating characteristics
* Performance: Achieves real-time frame rates (e.g., 30 fps for $256^3$ volumes) due to highly regular computation and parallel pipelines [S1].
* Memory: Limited by on-chip memory capacity; out-of-core rendering is difficult due to bandwidth constraints [S1].
* Flexibility: Changing or extending the hardware is tedious and costly compared to software or GPU-based solutions [S1].
* Scalability: Early systems (Cube) did not support perspective rendering; later generations (VolumePro) improved scalability but remained specialized [S1].
* Use Case: Best suited for applications requiring deterministic, high-throughput rendering of regular data sets where development cost is justified by performance needs [S1].

## Background
Custom hardware rendering emerged in the late 1990s and early 2000s when CPUs and GPUs could not meet the computational demands of real-time volume rendering [S1]. Key early systems included Cube [KK99], Vizard [KS97], and VolumePro [PHK* 99] [S1]. Cube, based on a Shear-Warp hybrid-order algorithm, was a predecessor to VolumePro [S1]. VolumePro evolved to include separate sample and voxel processing pipelines, allowing for more flexible traversal and compositing [S1]. More recently, custom hardware has been applied to neural rendering, such as the ICARUS architecture which implements a Volume Rendering Unit (VRU) to accelerate NeRF rendering on FPGAs [S3].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S3] ICARUS: A Specialized Architecture for Neural Radiance Fields Rendering, https://doi.org/10.48550/arxiv.2203.01414, fetched 2026-10-26
