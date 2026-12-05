# Binary-Swap with Bounding Rectangle (BSBR) Method
## Overview
The Binary-Swap with Bounding Rectangle (BSBR) method is a parallel compositing technique for sort-last-sparse volume rendering that reduces communication and computation overheads by restricting pixel exchange to the bounding rectangle of non-blank pixels [S1, unofficial]. It differs from standard Binary-Swap Compositing by avoiding the transmission of blank pixels outside the object's spatial extent, though it still transmits blank pixels within the bounding rectangle, making it less efficient than run-length encoding variants for sparse data [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** $P$ processors, each holding a 2D subimage frame of size $A$ pixels [S1, unofficial]. Each pixel contains color and opacity data [G].
*   **Output:** A single composited image distributed across the processors [S1, unofficial].

**Data Structures:**
*   **Bounding Rectangle:** Represented by four short integers (2 bytes each, total 8 bytes) storing the upper-left $(x_{min}, y_{min})$ and lower-right $(x_{max}, y_{max})$ coordinates [S1, unofficial].
*   **Sending Buffer:** A contiguous block of memory containing pixel data packed from the sending bounding rectangle [S1, unofficial]. The size depends on the number of pixels in the rectangle [G].

**Algorithm Steps:**
1.  **Initialization (First Stage):**
    *   Each processor iterates through its local pixels to find the coordinates of the upper-left and lower-right corners of the bounding rectangle covering all non-blank pixels [S1, unofficial].
    *   This defines the **local bounding rectangle** for the current stage [S1, unofficial].
    *   Pack all pixels within this local bounding rectangle into a **sending buffer**, which includes both non-blank and blank pixels [S1, unofficial].
    *   Time complexity for this step is $O(A)$ [S1, unofficial].

2.  **Compositing Stages ($k = 1$ to $\log P$):**
    *   In each stage, processors are paired [G]. Let $PE$ be the current processor and $PE'$ be its partner [G].
    *   **Exchange Bounding Rectangles:** $PE$ sends its local bounding rectangle to $PE'$, and $PE'$ sends its local bounding rectangle to $PE$ [S1, unofficial].
    *   **Determine Sending/Receiving Regions:**
        *   If $PE$'s local bounding rectangle overlaps with $PE'$'s local bounding rectangle, $PE$ sends its sending buffer to $PE'$ [S1, unofficial].
        *   The portion of $PE'$'s bounding rectangle that overlaps with $PE$'s is the **receiving bounding rectangle** for $PE$ [S1, unofficial].
    *   **Conditional Pixel Exchange:**
        *   If the receiving bounding rectangle is empty (no overlap), no pixels are exchanged for this stage [S1, unofficial].
        *   If the receiving bounding rectangle is not empty, $PE$ receives the pixel data from $PE'$ [S1, unofficial].
    *   **Compositing:**
        *   $PE$ composites the received pixels with its local pixels within the intersection of the local and receiving bounding rectangles [S1, unofficial].
        *   Update the local bounding rectangle for the next stage by computing the union of the current local bounding rectangle and the receiving bounding rectangle [S1, unofficial].
    *   Time complexity for bounding rectangle comparison and update is $O(1)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def BSBR_Compositing(P, local_image, my_id):
    # local_image: 2D array of pixels (color, opacity)
    # P: total number of processors (power of 2)
    # my_id: unique processor ID (0 to P-1)
    
    # Step 1: Find initial bounding rectangle
    x_min, y_min, x_max, y_max = find_bounding_rectangle(local_image)
    sending_buffer = pack_pixels(local_image, x_min, y_min, x_max, y_max)
    local_rect = (x_min, y_min, x_max, y_max)
    
    num_stages = int(math.log2(P))
    
    for k in range(1, num_stages + 1):
        partner_id = my_id ^ (1 << (k - 1))
        
        # Exchange bounding rectangles
        send_data(partner_id, local_rect)
        partner_rect = recv_data(partner_id)
        
        # Calculate intersection (receiving bounding rectangle)
        recv_x_min = max(local_rect[0], partner_rect[0])
        recv_y_min = max(local_rect[1], partner_rect[1])
        recv_x_max = min(local_rect[2], partner_rect[2])
        recv_y_max = min(local_rect[3], partner_rect[3])
        
        # Check if receiving rectangle is valid (non-empty)
        if recv_x_min <= recv_x_max and recv_y_min <= recv_y_max:
            # Send and receive pixel buffers
            send_data(partner_id, sending_buffer)
            received_buffer = recv_data(partner_id)
            
            # Composite received pixels with local pixels in the intersection
            local_image = composite_pixels(local_image, received_buffer, 
                                           recv_x_min, recv_y_min, recv_x_max, recv_y_max)
            
            # Update local bounding rectangle to the union
            new_x_min = min(local_rect[0], partner_rect[0])
            new_y_min = min(local_rect[1], partner_rect[1])
            new_x_max = max(local_rect[2], partner_rect[2])
            new_y_max = max(local_rect[3], partner_rect[3])
            local_rect = (new_x_min, new_y_min, new_x_max, new_y_max)
            
            # Repack pixels for the next stage's sending buffer
            # (Repacking logic for later stages is not detailed in the sources [S1, unofficial])
            sending_buffer = pack_pixels(local_image, local_rect[0], local_rect[1], local_rect[2], local_rect[3])
        else:
            # No overlap, no exchange; local_rect remains unchanged
            pass

    return local_image

# Helper definitions
def find_bounding_rectangle(image):
    x_min, y_min = image.shape[1], image.shape[0]
    x_max, y_max = 0, 0
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            if image[y, x].opacity > 0:
                x_min = min(x_min, x)
                y_min = min(y_min, y)
                x_max = max(x_max, x)
                y_max = max(y_max, y)
    return x_min, y_min, x_max, y_max

def pack_pixels(image, x_min, y_min, x_max, y_max):
    buffer = []
    for y in range(y_min, y_max + 1):
        for x in range(x_min, x_max + 1):
            buffer.append(image[y, x])
    return buffer

def send_data(dest, data):
    # Standard MPI/inter-processor send
    pass

def recv_data(src):
    # Standard MPI/inter-processor receive
    pass

def composite_pixels(image, received_buffer, rx_min, ry_min, rx_max, ry_max):
    # Standard front-to-back alpha compositing within the intersection region
    pass
```

**Formulas:**
*   **Computation Time:**
    $$T_{comp}(BSBR) = T_{bound} + \sum_{k=1}^{\log P} \left( T_o \times A_{rec}^k [B(k)] \right)$$
    Where:
    *   $T_{bound}$ is the time to find bounding rectangles in the first stage [S1, unofficial].
    *   $T_o$ is the time to composite a single pixel [S1, unofficial].
    *   $A_{rec}^k$ is the number of pixels in a receiving bounding rectangle at stage $k$ [S1, unofficial].
    *   $[B(k)]$ is a flag: 1 if the receiving bounding rectangle is not empty, 0 if empty [S1, unofficial].

*   **Communication Time:**
    $$T_{comm}(BSBR) = \sum_{k=1}^{\log P} \left( T_s + \left( 8 + 16 \cdot A_{rec}^k [B(k)] \right) \times T_c \right)$$
    Where:
    *   $T_s$ is the startup latency for communication [S1, unofficial].
    *   $T_c$ is the time per byte for communication [S1, unofficial].
    *   8 bytes are used for the bounding rectangle coordinates (four short integers) [S1, unofficial].
    *   16 bytes per pixel are sent (assuming 8 bytes per pixel for color and opacity, e.g., 4 bytes RGBA or similar) [S1, unofficial].

*   **Bounding Rectangle Flag:**
    $$[B(k)] = \begin{cases} 1, & \text{if a receiving bounding rectangle is not empty} \\ 0, & \text{if a receiving bounding rectangle is empty} \end{cases}$$

**Parameters:**
*   **Non-empty Bounding Rectangles:**
    *   With normal orthogonal projection, each processor has $\log \sqrt[3]{P}$ non-empty bounding rectangles [S1, unofficial].
    *   With rotation along one axis, max $\log(\sqrt[3]{P^2})$ [S1, unofficial].
    *   With rotation along two axes, max $\log P$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Sparse Data:** The method sends blank pixels within the sending bounding rectangle. It performs poorly when the non-blank pixel density in a bounding rectangle is sparse [S1, unofficial].
*   **Precision:** Uses short integers for coordinates. Ensure coordinate range fits within 16-bit signed integers [G].

## Operating characteristics
*   **Time Complexity:** The first stage takes $O(A)$ to find the bounding rectangle and pack pixels. Subsequent stages take $O(1)$ for bounding rectangle comparison and update, but pixel compositing and packing depend on the number of pixels in the bounding rectangle [S1, unofficial].
*   **Communication Overhead:** Reduced compared to standard binary-swap when subimages are sparse, as only pixels within the bounding rectangle are exchanged [S1, unofficial].
*   **Strengths:** Efficient for dense non-blank regions within the bounding rectangle. Simple to implement with minimal additional data structures (just 4 integers per stage) [S1, unofficial].
*   **Limitations:** Inefficient for sparse data within the bounding rectangle because blank pixels are still transmitted [S1, unofficial].
*   **When to Use:** Use when the non-blank pixels are relatively dense within their bounding boxes and the overhead of run-length encoding is not justified [S1, unofficial].
*   **When Not to Use:** Use BSBRC or BSLC when the data is very sparse within the bounding rectangle [S1, unofficial].

## Background
The BSBR method was proposed by Chung et al. as part of a set of compositing methods for sort-last-sparse parallel volume rendering on distributed memory multicomputers, specifically implemented on an IBM SP2 [S1, unofficial]. It builds on the binary-swap compositing method by Ma et al. [11] and the bounding rectangle scheme by Lee [8] and Ma et al. [11] [S1, unofficial]. The method aims to reduce communication and computation overheads by avoiding the processing of blank pixels outside the object's extent [S1, unofficial].

## Sources
[S1] Efficient Compositing Methods for the Sort-Last-Sparse Parallel Volume Rendering, https://mypage.cuhk.edu.cn/ychung/Journal/2001-TJS.pdf, fetched 2026-10-29 (unofficial)
