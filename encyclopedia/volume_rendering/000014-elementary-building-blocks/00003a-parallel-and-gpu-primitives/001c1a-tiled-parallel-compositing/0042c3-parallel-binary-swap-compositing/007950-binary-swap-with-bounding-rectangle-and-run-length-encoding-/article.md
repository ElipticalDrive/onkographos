# Binary-Swap with Bounding Rectangle and Run-Length Encoding (BSBRC)

Also called: Binary-Swap with Bounding Rectangle and Compositing

## Overview
Binary-Swap with Bounding Rectangle and Run-Length Encoding (BSBRC) is a parallel volume compositing method for sort-last-sparse rendering that reduces communication overhead by encoding only non-blank pixels within bounding rectangles [S1, unofficial]. It builds on [Parallel Binary-Swap Compositing](10844-parallel-binary-swap-compositing.md) and [Binary-Swap with Bounding Rectangle (BSBR) Method](24197-binary-swap-with-bounding-rectangle-bsbr-method.md) by adding run-length encoding to avoid sending blank pixels, which is the primary disadvantage of BSBR [S1, unofficial]. Unlike [2-3 Swap Compositing](12223-2-3-swap-compositing.md), which uses a different communication topology, BSBRC retains the binary-swap tree but optimizes the message payload for sparse data [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A local subimage (volume projection) on each Processing Element (PE), the total number of processors $P$ (must be a power of 2), and the compositing operator (e.g., front-to-back alpha compositing) [S1, unofficial].
*   **Output:** The final composited subimage for that PE's spatial region [S1, unofficial].

**Data Structures:**
*   **Subimage:** A 2D array of pixels. Each pixel contains color and opacity data [G].
*   **Bounding Rectangle:** Region covering non-blank pixels, packed as header information [S1, unofficial].
*   **Sending Buffer:** A byte buffer containing:
    1.  Sending Bounding Rectangle info (8 bytes) [S1, unofficial].
    2.  Run-length codes (variable size) [S1, unofficial].
    3.  Non-blank pixel data (variable size) [S1, unofficial].
*   **Receiving Buffer:** Buffer containing data received from the paired PE [S1, unofficial].
*   **Temporary Buffer:** Holds non-blank pixels during encoding [S1, unofficial].
*   **Compositing Buffer:** Holds unpacked pixels from the receiving buffer for compositing [S1, unofficial].

**Parameters:**
*   $P$: Number of processors.
*   $k$: Stage index, $1 \le k \le \log_2 P$.
*   $T_s$: Communication startup latency.
*   $T_c$: Cost per byte of communication.
*   $T_{bound}$: Time to calculate the bounding rectangle.
*   $T_{encode}$: Time to encode one pixel.
*   $T_o$: Time to process one opaque pixel during compositing.

**Numbered Steps:**
For each PE, execute the following in parallel for $k = 1$ to $\log_2 P$:

1.  **Find Bounding Rectangle:** Iterate through all pixels in the current local subimage to determine the boundary of the local bounding rectangle that covers all non-blank pixels. Let this be $LB_k$ [S1, unofficial].
2.  **Divide Bounding Rectangle:** Use the centerline of the subimage to divide $LB_k$ into two parts:
    *   **New Local Bounding Rectangle ($LB_{k+1}$):** The portion of $LB_k$ on the PE's own side of the centerline [S1, unofficial].
    *   **Sending Bounding Rectangle ($SB_k$):** The portion of $LB_k$ on the paired PE's side of the centerline [S1, unofficial].
3.  **Encode and Pack:**
    *   Iterate through all pixels in the boundary of $SB_k$ [S1, unofficial].
    *   Use run-length encoding (RLE) to generate codes indexing the non-blank pixels within $SB_k$. Pack these non-blank pixels into a temporary buffer [S1, unofficial].
    *   Pack the $SB_k$ information (8 bytes) into the sending buffer [S1, unofficial].
    *   If $SB_k$ is not empty:
        *   Pack the RLE codes into the sending buffer [S1, unofficial].
        *   Pack the non-blank pixels from the temporary buffer into the sending buffer [S1, unofficial].
4.  **Send and Receive:**
    *   Identify the paired PE' for stage $k$ [S1, unofficial].
    *   Send the sending buffer to PE' [S1, unofficial].
    *   Receive the receiving buffer from PE' [S1, unofficial].
5.  **Unpack and Composite:**
    *   Unpack the receiving bounding rectangle information from the receiving buffer. Let this be $RB_k$ (Receiving Bounding Rectangle) [S1, unofficial].
    *   If $RB_k$ is not empty:
        *   Unpack the RLE codes from the receiving buffer [S1, unofficial].
        *   Unpack the pixels from the receiving buffer into a compositing buffer [S1, unofficial].
        *   For each pixel in the compositing buffer, composite it with the corresponding pixel in the local subimage according to the RLE codes [S1, unofficial].
6.  **Update Local Bounding Rectangle:** Calculate the new local bounding rectangle $LB_{k+1}$ by combining the previous $LB_k$ (or specifically the local portion) with the receiving bounding rectangle $RB_k$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def BSBRC(local_subimage, P, current_pe):
    # local_subimage is a 2D list of pixel objects with .x, .y, .r, .g, .b, .opacity attributes
    # P is the number of processors (power of 2)
    # current_pe is the ID of the current processing element
    
    # Step 1: Find initial bounding rectangle
    lb_min_x, lb_max_x, lb_min_y, lb_max_y = find_bounding_rectangle(local_subimage)
    
    num_stages = int(log2(P))
    
    for k in range(1, num_stages + 1):
        # Step 2: Divide bounding rectangle
        # Centerline of the subimage splits the width in half
        subimage_width = len(local_subimage[0])
        split_x = subimage_width // 2
        
        # New local bounding rectangle is the part of lb on our side
        new_lb_min_x = lb_min_x
        new_lb_max_x = min(lb_max_x, split_x)
        new_lb_min_y = lb_min_y
        new_lb_max_y = lb_max_y
        
        # Sending bounding rectangle is the part of lb on partner's side
        send_lb_min_x = max(lb_min_x, split_x + 1)
        send_lb_max_x = lb_max_x
        send_lb_min_y = lb_min_y
        send_lb_max_y = lb_max_y
        
        # Check if sending rectangle is valid (not empty)
        is_send_empty = (send_lb_min_x > send_lb_max_x) or (send_lb_min_y > send_lb_max_y)
        
        # Step 3: Encode and Pack
        sending_buffer = bytearray()
        
        # Pack sending bounding rectangle info (8 bytes: 4 ints)
        sending_buffer.extend(pack_int(send_lb_min_x))
        sending_buffer.extend(pack_int(send_lb_max_x))
        sending_buffer.extend(pack_int(send_lb_min_y))
        sending_buffer.extend(pack_int(send_lb_max_y))
        
        if not is_send_empty:
            # Iterate pixels in the boundary of sending bounding rectangle
            rle_codes = []
            non_blank_pixels = []
            
            for y in range(send_lb_min_y, send_lb_max_y + 1):
                for x in range(send_lb_min_x, send_lb_max_x + 1):
                    pixel = local_subimage[y][x]
                    if pixel.opacity > 0:
                        # Generate RLE code (2 bytes per element as per formula)
                        code = pack_int(x & 0xFF) + pack_int(y & 0xFF)
                        rle_codes.append(code)
                        non_blank_pixels.append(pixel)
            
            # Pack RLE codes
            for code in rle_codes:
                sending_buffer.extend(code)
            # Pack non-blank pixels (16 bytes each: 4 floats)
            for pixel in non_blank_pixels:
                sending_buffer.extend(pack_float(pixel.r))
                sending_buffer.extend(pack_float(pixel.g))
                sending_buffer.extend(pack_float(pixel.b))
                sending_buffer.extend(pack_float(pixel.opacity))
            
        # Step 4: Send and Receive
        partner_pe = current_pe ^ (1 << (k - 1))
        # Synchronous send/recv with partner_pe [G]
        receiving_buffer = exchange_buffers(sending_buffer, partner_pe)
        
        # Step 5: Unpack and Composite
        # Unpack receiving bounding rectangle info
        recv_lb_min_x = unpack_int(receiving_buffer, 0)
        recv_lb_max_x = unpack_int(receiving_buffer, 4)
        recv_lb_min_y = unpack_int(receiving_buffer, 8)
        recv_lb_max_y = unpack_int(receiving_buffer, 12)
        
        # Check if receiving rectangle is valid
        is_recv_empty = (recv_lb_min_x > recv_lb_max_x) or (recv_lb_min_y > recv_lb_max_y)
        
        if not is_recv_empty:
            # Unpack RLE codes and pixels
            offset = 16
            recv_rle_codes = []
            while offset < len(receiving_buffer):
                recv_rle_codes.append(receiving_buffer[offset:offset+2])
                offset += 2
            
            recv_pixels = []
            while offset < len(receiving_buffer):
                r = unpack_float(receiving_buffer, offset)
                g = unpack_float(receiving_buffer, offset + 4)
                b = unpack_float(receiving_buffer, offset + 8)
                opa = unpack_float(receiving_buffer, offset + 12)
                recv_pixels.append({'r': r, 'g': g, 'b': b, 'opacity': opa})
                offset += 16
            
            # Composite
            for i, pixel in enumerate(recv_pixels):
                code = recv_rle_codes[i]
                x = code[0]
                y = code[1]
                # Composite pixel into local_subimage at (x, y)
                local_subimage[y][x] = composite(local_subimage[y][x], pixel)
        
        # Step 6: Update local bounding rectangle
        # Combine local part of previous lb with receiving lb
        lb_min_x = new_lb_min_x
        lb_max_x = new_lb_max_x
        lb_min_y = new_lb_min_y
        lb_max_y = new_lb_max_y
        
        # Merge with receiving bounding rectangle
        lb_min_x = min(lb_min_x, recv_lb_min_x)
        lb_max_x = max(lb_max_x, recv_lb_max_x)
        lb_min_y = min(lb_min_y, recv_lb_min_y)
        lb_max_y = max(lb_max_y, recv_lb_max_y)
        
    return local_subimage

def find_bounding_rectangle(subimage):
    min_x, max_x, min_y, max_y = None, None, None, None
    for y in range(len(subimage)):
        for x in range(len(subimage[0])):
            if subimage[y][x].opacity > 0:
                if min_x is None or x < min_x: min_x = x
                if max_x is None or x > max_x: max_x = x
                if min_y is None or y < min_y: min_y = y
                if max_y is None or y > max_y: max_y = y
    if min_x is None:
        return 0, -1, 0, -1 # Empty rectangle sentinel
    return min_x, max_x, min_y, max_y

def pack_int(val):
    return val.to_bytes(4, byteorder='big')

def unpack_int(buf, offset):
    return int.from_bytes(buf[offset:offset+4], byteorder='big')

def pack_float(val):
    return val.to_bytes(4, byteorder='big', signed=False)

def unpack_float(buf, offset):
    return int.from_bytes(buf[offset:offset+4], byteorder='big', signed=False)

def composite(src, dst):
    # Front-to-back alpha compositing (over operator) [G]
    dst.opacity = dst.opacity + src.opacity * (1 - dst.opacity)
    dst.r = (dst.r * (1 - src.opacity) + src.r * src.opacity)
    dst.g = (dst.g * (1 - src.opacity) + src.g * src.opacity)
    dst.b = (dst.b * (1 - src.opacity) + src.b * src.opacity)
    return dst

def exchange_buffers(send_buf, partner):
    # Synchronous send/recv with partner_pe [G]
    pass
```

**Edge Cases and Pitfalls:**
*   **Empty Bounding Rectangle:** If a subimage has no non-blank pixels, the bounding rectangle is empty. The algorithm handles this by checking if the sending bounding rectangle is not empty before packing codes and pixels, effectively skipping data transmission for that stage [S1, unofficial].
*   **Dense Bounding Rectangles:** As the bounding rectangle becomes denser, the performance advantage of BSBRC over BSBR diminishes because the encoding overhead approaches the cost of sending raw data [S1, unofficial].
*   **Precision:** Run-length encoding requires careful handling of coordinate systems to ensure correct pixel mapping during compositing [G].
*   **Boundary Conditions:** The "boundary" of the sending bounding rectangle must be clearly defined to avoid sending duplicate or missing pixels [G].

## Operating characteristics
**Time and Memory Complexity:**
*   **Computation Time:** $T_{comp}(BSBRC) = T_{bound} + \sum_{k=1}^{\log P} \left( T_{encode} \times A_{send}^k + T_o \times A_{opaque}^k \right)$, where $A_{send}^k$ is the number of pixels in a sending bounding rectangle at stage $k$, $T_{encode}$ is encoding time per pixel, $T_o$ is opaque pixel processing time, and $A_{opaque}^k$ is the number of opaque pixels sent at stage $k$ [S1, unofficial].
*   **Communication Time:** $T_{comm}(BSBRC) = \sum_{k=1}^{\log P} \left( T_s + \left( 8 + 2 \cdot R_{code}^k + 16 \cdot A_{opaque}^k \right) \times T_c \right)$, where $T_s$ is startup latency, $R_{code}^k$ is run-length code size at stage $k$, $T_c$ is cost per byte of communication, 8 bytes is header overhead, and 16 bytes is opaque pixel data size [S1, unofficial].

**Measured Performance:**
*   Tested on an IBM SP2 parallel machine with 768x768 resolution [S1, unofficial].
*   BSBRC achieved the shortest compositing time among four methods (BS, BSBR, BSLC, BSBRC) [S1, unofficial].
*   **For 64 processors:**
    *   Sample 1: $T_{comp}=270.51$ms, $T_{comm}=109.17$ms, $T_{total}=379.68$ms [S1, unofficial].
    *   Sample 2: $T_{comp}=206.82$ms, $T_{comm}=57.40$ms, $T_{total}=264.23$ms [S1, unofficial].
    *   Sample 3: $T_{comp}=237.53$ms, $T_{comm}=99.07$ms, $T_{total}=336.60$ms [S1, unofficial].
    *   Sample 4: $T_{comp}=211.55$ms, $T_{comm}=47.41$ms, $T_{total}=258.96$ms [S1, unofficial].
*   **For 2 processors:**
    *   Sample 1: $T_{comp}=314.63$ms, $T_{comm}=44.06$ms, $T_{total}=358.68$ms [S1, unofficial].
    *   Sample 2: $T_{comp}=269.64$ms, $T_{comm}=42.86$ms, $T_{total}=312.50$ms [S1, unofficial].
    *   Sample 3: $T_{comp}=326.74$ms, $T_{comm}=165.58$ms, $T_{total}=492.32$ms [S1, unofficial].
    *   Sample 4: $T_{comp}=292.14$ms, $T_{comm}=24.50$ms, $T_{total}=316.64$ms [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Lower communication time than BSBR because it encodes non-blank pixels. Best overall performance among BS, BSBR, BSLC, and BSBRC for sparse data [S1, unofficial].
*   **Limitations:** Higher computation time than BSBR due to encoding overhead. Performance advantage diminishes as bounding rectangles become denser. Performance difference with BSBR decreases as the number of processors increases [S1, unofficial].

**When to Use:**
*   Use BSBRC when the volume data is sparse and the bounding rectangles are large and sparse, leading to significant communication savings [S1, unofficial].
*   Avoid BSBRC if the data is very dense, as the encoding overhead may negate communication benefits [S1, unofficial].

## Background
The BSBRC method was proposed as part of a set of compositing methods for sort-last-sparse parallel volume rendering [S1, unofficial]. It was implemented and tested on an IBM SP2 parallel machine [S1, unofficial]. The method addresses the limitations of previous binary-swap variants: BSLC iterates through all pixels (including blank ones), and BSBR sends blank pixels if the bounding rectangle is sparse [S1, unofficial]. By combining bounding rectangles and run-length encoding, BSBRC avoids these disadvantages [S1, unofficial].

## Sources
[S1] Efficient Compositing Methods for the Sort-Last-Sparse Parallel Volume Rendering, https://mypage.cuhk.edu.cn/ychung/Journal/2001-TJS.pdf, fetched 2026-10-29 (unofficial)
