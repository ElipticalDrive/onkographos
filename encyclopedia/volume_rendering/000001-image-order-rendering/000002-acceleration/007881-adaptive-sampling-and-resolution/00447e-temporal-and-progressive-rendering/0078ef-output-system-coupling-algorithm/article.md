# Output System Coupling Algorithm

Also called: Adaptive Rendering Rate Adjustment, Queue-based Rate Matching, Renderer-Server Coupling Algorithm

## Overview
The Output System Coupling Algorithm solves the latency and quality mismatch in remote volume rendering by dynamically adjusting the number of Monte Carlo iterations per frame based on network bandwidth [S1]. Unlike methods that send all intermediate images (causing lag) or only the final image (no feedback), it uses a buffer queue to decouple the high-speed renderer from the low-speed Web server, sending intermediate images with adaptive quality to balance smoothness and latency [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current iteration count $N$, maximum iteration threshold $N_{max}$, queue status (full/empty), user interaction events, and total iteration limit [S1].
*   **Outputs:** Rendered image frames sent to the Web server, and the adjusted iteration count $N$ for the next frame [S1].

**Data Structures:**
*   **UJUL Queue:** A fixed-capacity buffer connecting the renderer cluster and the Web server, storing rendered images to decouple their differing output rates [S1].

**Parameters:**
*   $N$: Current number of iterations per image. Initialized to 1 for fastest initial rendering [S1].
*   $N_{max}$: Maximum estimated iteration count threshold. Represents the maximum iterations the renderer can output while the Web server remains smooth [S1].
*   $N_{total}$: Total accumulated iterations. Stops rendering when this reaches a preset or user limit [S1].

**Steps:**
1.  **Initialize:** Set $N = 1$ and $N_{total} = 0$. Render an image with $N$ iterations [S1].
2.  **Check Queue Status:**
    *   **If Queue is Full:** The renderer is faster than the Web server [S1]. If $N < N_{max}$, increase $N$ multiplicatively to reduce output frequency and improve quality [S1].
    *   **If Queue is Empty:** The renderer is slower than the Web server [S1]. Decrease $N$ multiplicatively to shorten the output time interval and accelerate rendering [S1].
3.  **Handle User Interaction:** If a user interaction event occurs, clear the queue, reset $N$ to 1, and restart rapid output [S1].
4.  **Check Termination:** If total iterations reach a preset or user limit, stop rendering and send the final image [S1].
5.  **Send Image:** Send the rendered image to the Web server for transmission to the browser [S1].

**Formulas:**
*   **Multiplicative Increase:** $N_{new} = \lfloor N_{old} \times k \rfloor$ where $k > 1$ is a scaling factor [S1].
*   **Multiplicative Decrease:** $N_{new} = \lceil N_{old} / k \rceil$ where $k > 1$ is a scaling factor [S1].
*   **Scaling Factor:** Not given in the sources [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def output_system_coupling_algorithm(N_max, N_total_limit, k=2.0, max_queue_size=10):
    N = 1
    N_total = 0
    queue = []  # UJUL Queue buffer
    # max_queue_size: Not given in the sources; implementation-defined
    
    while N_total < N_total_limit:
        image = render_volume(N)
        
        if check_user_interaction():
            queue.clear()
            N = 1
            N_total = 0
            continue
            
        if len(queue) >= max_queue_size:
            # Renderer is faster than Web server
            if N < N_max:
                N = int(N * k)  # Multiplicative increase
        elif len(queue) == 0:
            # Renderer is slower than Web server
            if N > 1:
                N = max(1, int(N / k))  # Multiplicative decrease
            else:
                N = 1
        
        queue.append(image)
        N_total += N
        
    final_image = render_volume(N)
    queue.append(final_image)
    return final_image

def render_volume(n):
    # Performs n iterations of Monte Carlo volume rendering
    return generate_image(n)

def check_user_interaction():
    # Checks for new user input events
    return False
```

**Edge Cases and Pitfalls:**
*   **Precision:** The multiplicative adjustments must be carefully tuned to avoid oscillation between low and high quality [S1].
*   **Boundaries:** $N$ must be clamped to a minimum of 1 and a maximum of $N_{max}$ [S1].
*   **Degenerate Input:** If the network is extremely slow, $N$ may reach $N_{max}$ quickly, resulting in high-quality but infrequent updates [S1]. If the network is extremely fast, $N$ may stay low, resulting in frequent but noisy updates [S1].

## Subtopics

## Operating characteristics
*   **Time Complexity:** The rendering time per frame is proportional to $N$ [S1]. The algorithm adjusts $N$ to match the network bandwidth, effectively balancing computational load and network load [S1].
*   **Memory Complexity:** The memory usage is dominated by the UJUL queue size, which is fixed [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Scales with network bandwidth. Faster networks allow higher $N$ and thus higher quality per frame [S1].
*   **Strengths:** Provides immediate visual feedback while gradually improving quality. Decouples renderer and server performance [S1].
*   **Limitations:** Requires a buffer queue. Quality is not uniform across frames [S1].

## Background
The algorithm was proposed by Gao Zhan et al. in 2017 [S1]. It addresses the challenges of remote realistic volume rendering, where the renderer's output speed and the Web server's output speed are inconsistent [S1].

## Sources
[S1] Optimized interactive remote realistic volume rendering using renderer server and Web server coupling algorithm, https://doi.org/10.11834/jig.20170313, fetched 2026-10-26
