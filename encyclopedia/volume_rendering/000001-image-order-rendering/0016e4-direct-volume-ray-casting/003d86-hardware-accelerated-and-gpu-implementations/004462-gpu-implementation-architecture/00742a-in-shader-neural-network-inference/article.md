# In-shader neural network inference

Also called: Tiny-CUDA-NN in-shader routine, fully fused MLP inference

## Overview
This method performs neural network inference directly within a GPU shader program to eliminate global memory access overhead, specifically by fusing the hash grid encoding layer into the Multi-Layer Perceptron (MLP) calculation [S1]. It differs from standard approaches by managing data locally within threadblocks via shared memory and utilizing GPU tensor cores for acceleration, setting it apart from CPU-based or standard GPU inference pipelines that rely on global memory transfers [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray-generation kernel (callback) and network parameters (weights, biases, grid dimensions) [S1].
*   **Output:** Rendered image pixels with neural network evaluations integrated into the ray-casting loop [S1].

**Data Structures:**
*   **Shared Memory:** Used to store inputs and outputs locally within each threadblock to avoid global memory latency [S1].
*   **Threadblock Configuration:** Configured to process exactly 16 inputs (feature vectors) per block [S1].
*   **Warp Configuration:** Each warp consists of 32 threads [S1].

**Parameters:**
*   **Group Size:** MLP layers are broken into groups of 16 neurons [S1].
*   **Matrix Dimensions:** Tensor cores accelerate multiplications between two $16 \times 16$ matrices [S1].
*   **Warp Iterations:** In a standard ray tracer where one thread handles one ray, each warp iterates $W/8$ times to compensate for producing only one input coordinate per thread, where $W$ is the total number of 16-neuron groups in the layer [S1].

**Algorithm Steps:**
1.  **Eliminate Global Memory Access:** Remove all global GPU memory reads/writes for network weights and activations. Fuse the hash grid encoding layer fully into the MLP calculation logic [S1].
2.  **Local Management:** Manage inputs and outputs locally within each threadblock. Pass data to the network via shared memory [S1].
3.  **Layer Decomposition:** Break an MLP layer into $W$ groups of 16 neurons each [S1].
4.  **Warp Execution:** Assign each 32-thread warp to compute the operations for one 16-neuron group. The warp processes 16 consecutive feature vectors. This results in the warp handling multiplications between two $16 \times 16$ matrices, leveraging GPU tensor cores [S1].
5.  **Threadblock Aggregation:** Combine all $W$ groups to form a single GPU threadblock. Execute these groups in parallel within the block. Each threadblock processes exactly 16 inputs at a time [S1].
6.  **Iteration Compensation:** If the rendering kernel assigns one ray to one thread (producing one input coordinate), configure each warp to iterate $W/8$ times to cover all $W$ groups [S1].
7.  **Control Flow Management:** GPU tensor cores require all threads in a calling warp to be active. Manage control flow carefully to ensure warp divergence does not stall execution. Use a `block_any` helper function: this function evaluates to true for all threads in a threadblock if any of the thread-local predicates $v$ evaluates to true [S1].
8.  **Kernel Launch:** Use a templated CUDA wrapper function that accepts the ray-generation kernel as a callback. This wrapper initializes the correct threadblock configurations and shared memory sizes, allowing integration into standard GPU volume ray tracing algorithms [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def launch_inference_kernel(ray_gen_kernel, network_params):
    """Templated CUDA wrapper for launching the rendering kernel."""
    W = network_params.num_neurons // 16
    threads_per_block = 32 * W
    shared_mem_size = (16 * network_params.feature_dim + 16 * network_params.out_dim) * 4
    ray_gen_kernel[threads_per_block, 1](network_params, shared_mem_size)

def ray_gen_kernel(network_params, shared_mem_size):
    """Main rendering kernel with fused inference."""
    # Shared memory for 16 inputs and 16 outputs per warp
    shared_inputs = [0.0] * (16 * network_params.feature_dim)
    shared_outputs = [0.0] * 16

    # Each thread handles one ray/coordinate
    coord = get_ray_coordinate(thread_id())
    encoded_features = fuse_hash_encoding(coord, network_params.grid)

    W = network_params.num_neurons // 16
    warp_id = thread_id() // 32
    lane_id = thread_id() % 32

    # Warp iterates W/8 times to cover all groups when 1 thread = 1 ray
    iterations = W // 8
    for iter in range(iterations):
        group_idx = warp_id + iter * 8
        if group_idx >= W:
            break

        # Load 16 feature vectors into shared memory
        for i in range(16):
            start = i * network_params.feature_dim
            end = start + network_params.feature_dim
            shared_inputs[start:end] = encoded_features[start:end]

        # 16x16 matrix multiplication (accelerated by tensor cores)
        output = [0.0] * 16
        for i in range(16):
            for j in range(16):
                output[i] += shared_inputs[i * 16 + j] * network_params.weights[group_idx][i * 16 + j]

        # Store result
        for i in range(16):
            shared_outputs[i] = output[i]

        # Control flow: tensor cores require all warp threads active
        if not block_any(True):
            break

    write_pixel(shared_outputs, thread_id())

# External callbacks: thread_id() returns CUDA thread index, get_ray_coordinate() returns 3D ray origin,
# fuse_hash_encoding() performs grid lookup, block_any() performs warp reduction, write_pixel() writes to framebuffer.
```

**Edge Cases and Pitfalls:**
*   **Warp Divergence:** GPU tensor cores require all threads in the calling warp to be active. Divergent control flow can stall execution. Use `block_any` to manage predicates [S1].
*   **Memory Limits:** Shared memory usage must be calculated precisely to fit within the hardware limits of the GPU [S1].
*   **Input Mismatch:** If the number of neurons is not divisible by 16, padding or handling of the remainder is required (Not given in the sources).

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of neurons and layers, but with a significantly reduced constant factor due to tensor core acceleration and eliminated memory latency [S1].
*   **Memory Complexity:** $O(1)$ per threadblock for shared memory (fixed size for 16 inputs), plus the size of the network weights which are embedded in the shader code [S1].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales with the number of threadblocks. Each block processes 16 inputs independently.
*   **Strengths:** Eliminates global memory access overhead; leverages hardware tensor cores; integrates seamlessly into existing ray tracing pipelines via the wrapper function [S1].
*   **Limitations:** Requires careful control flow management to avoid warp divergence; limited to NVIDIA GPUs with tensor cores; rigid structure (16-neuron groups) [S1].
*   **When to use:** High-performance real-time volume rendering where neural networks are used for density/opacity prediction and memory bandwidth is a constraint [S1].

## Background
This method was developed as part of the Tiny-CUDA-NN framework to enable efficient neural network inference in GPU shaders [S1]. It was concurrently and independently developed by Weiss et al. based on a completely different network architecture [S1]. The technique addresses the bottleneck of global memory access in neural rendering pipelines [S1].

## Sources
[S1] Interactive Volume Visualization via Multi-Resolution Hash Encoding, https://arxiv.org/abs/2207.11620, fetched 2026-10-26
