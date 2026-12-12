# MPI Master Node Parallel Rendering Workflow

Also called: MPI Image Assembly, Master-Slave Volume Rendering

## Overview
This method implements a master-slave parallel volume rendering architecture where a single master process coordinates the rendering pipeline by spawning slave processes, distributing rendering parameters, and assembling the final image from per-slice fragments received over TCP [S1, unofficial]. It solves the problem of coordinating distributed rendering tasks and aggregating partial results into a coherent image, distinguishing itself from pure MPI-based image decomposition methods by using TCP sockets for the final image assembly phase while relying on MPI for process management and parameter distribution [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Command-line arguments for `width`, `height`, `slave_size`, `thread_nums`, and `vifo_path` (volume data path); volume metadata (dimensions, brick sizes, bounding box, `mmu_ratio`); transfer function data; camera parameters (position, focus, right direction) [S1, unofficial].
- **Outputs:** A JPEG-encoded image file or stream; rendering time statistics [S1, unofficial].

**Data Structures:**
- `ibuf`: A 2D array of characters with layout `ibuf[slave_size][ibuf_size]`, where `ibuf_size = ceil(height / slave_size) * width * 3` [S1, unofficial]. This buffer stores the raw pixel data (RGB, 3 bytes per pixel) received from each slave [S1, unofficial].
- `slave_request`: An array of `MPI_Request` objects of size `slave_size` for non-blocking receives [S1, unofficial].
- `slave_status`: An array of `MPI_Status` objects of size `slave_size` for status checks [S1, unofficial].
- `msg_buf`: A character buffer of size `MSG_BUF_SIZE` used for broadcasting control messages [S1, unofficial].

**Numbered Steps:**
1. **Initialization and Process Spawning:**
   - Parse command-line arguments to obtain `width`, `height`, `slave_size`, `thread_nums`, and `vifo_path` [S1, unofficial].
   - Load volume metadata [S1, unofficial].
   - Construct a message string containing dimensions, brick sizes, bounding box, `mmu_ratio`, and file path [S1, unofficial].
   - Spawn `slave_size` slave processes using `MPI_Comm_spawn` with the command `./VolumeRendererServer_slave` [S1, unofficial].
   - Send the transfer function data to all slaves using `send_tf1d(v, slave_comm)` [S1, unofficial].

2. **Buffer Allocation and Setup:**
   - Calculate `ibuf_size = ceil(height / slave_size) * width * 3` [S1, unofficial].
   - Allocate `ibuf` of size `slave_size * ibuf_size` [S1, unofficial].
   - Initialize `slave_request` and `slave_status` arrays [S1, unofficial].
   - Set up a TCP acceptor on a predefined `PORT` for receiving the final assembled image [S1, unofficial].

3. **Rendering Loop (for `image_nums` iterations):**
   - Accept a TCP connection [S1, unofficial].
   - Read `MSG_BUF_SIZE` bytes from the socket into `msg_buf` [S1, unofficial].
   - Broadcast `msg_buf` to all slaves via `MPI_Send` [S1, unofficial].
   - Record start time `t1 = MPI_Wtime()` [S1, unofficial].
   - Issue non-blocking receives for each slave `i` (0 to `slave_size-1`): `MPI_Irecv(ibuf_src + ibuf_size*i, ibuf_size, MPI_CHAR, i, i, slave_comm, &slave_request[i])` [S1, unofficial].
   - Wait for all receives to complete: `MPI_Waitall` [S1, unofficial].
   - Record end time `t2 = MPI_Wtime()` [S1, unofficial].
   - Print rendering time `t2 - t1` [S1, unofficial].

4. **Image Assembly:**
   - Initialize `dst_base` pointer to the start of the output image buffer [S1, unofficial].
   - Iterate `row` from 0 to `height - 1`:
     - Determine `slave_no = row % slave_size` [S1, unofficial].
     - Determine `slave_row = row / slave_size` [S1, unofficial].
     - Copy `width * 3` bytes from `ibuf_src[slave_no] + slave_row * width * 3` to `dst_base` [S1, unofficial].
     - Advance `dst_base` by `width * 3` [S1, unofficial].
   - Encode `ibuf_dst` to JPEG [S1, unofficial].
   - Write JPEG size and buffer to the socket, then close connections [S1, unofficial].

5. **Finalization:**
   - Finalize MPI: `MPI_Finalize()` [S1, unofficial].
   - Exit [S1, unofficial].

**Formulas:**
- `ibuf_size = ceil(height / slave_size) * width * 3`
- `slave_no = row % slave_size`
- `slave_row = row / slave_size`

**Parameters:**
- `width`, `height`: Image dimensions in pixels [S1, unofficial].
- `slave_size`: Number of slave processes [S1, unofficial].
- `image_nums`: Number of rendering iterations [S1, unofficial].
- `PORT`: TCP port number for communication [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Uneven Row Distribution:** If `height` is not divisible by `slave_size`, the last rows will be distributed unevenly, but the loop handles it via `row % slave_size` and `row / slave_size` [S1, unofficial].
- **Precision:** Floating-point calculations for `ibuf_size` use `ceil` to ensure sufficient buffer space [S1, unofficial].
- **Boundaries:** The TCP connection must be properly closed to avoid resource leaks [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import socket
from mpi4py import MPI

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    
    if rank == 0:
        # Parse command line: width, height, slave_size, thread_nums, vifo_path
        width = 1024
        height = 1024
        slave_size = 4
        thread_nums = 1
        vifo_path = "data.vifo"
        
        # Load volume metadata
        # Construct message string with dimensions, brick sizes, bounding box, mmu_ratio, and file path
        msg_str = f"{width} {height} ... {vifo_path}"
        
        # Spawn slave_size processes using MPI_Comm_spawn
        slave_comm = comm.Spawn("./VolumeRendererServer_slave", args=[], maxprocs=slave_size, info=MPI.INFO_NULL)
        
        # Send transfer function data to slaves
        send_tf1d(slave_comm)
        
        # Calculate lines_per_slave and buffer size
        lines_per_slave = math.ceil(height / slave_size)
        ibuf_size = lines_per_slave * width * 3
        
        # Allocate ibuf_src and ibuf_dst of size slave_size × lines_per_slave × width × 3
        ibuf_src = [bytearray(ibuf_size) for _ in range(slave_size)]
        ibuf_dst = bytearray(height * width * 3)
        slave_request = [MPI.Request() for _ in range(slave_size)]
        slave_status = [MPI.Status() for _ in range(slave_size)]
        
        # Send image_nums to slaves
        slave_comm.Send([1, MPI.INT], dest=0, tag=0)
        
        image_nums = 5
        t_sum = 0.0
        for j in range(image_nums):
            # Set up TCP acceptor on PORT and accept connection
            # (TCP acceptor implementation omitted per source comment)
            
            # Read MSG_BUF_SIZE bytes from socket into msg_buf
            msg_buf = b"0 0 2 0 0 0 0 1 0"
            
            # Broadcast msg_buf to all slaves via MPI_Send
            for i in range(slave_size):
                slave_comm.Send(msg_buf, dest=i, tag=0)
            
            t1 = MPI.Wtime()
            
            # Issue non-blocking receives for each slave
            for i in range(slave_size):
                slave_request[i] = slave_comm.Irecv([ibuf_src[i], MPI.BYTE], source=i, tag=i)
            
            # Wait for all
            slave_comm.Request.Waitall(slave_request)
            t2 = MPI.Wtime()
            
            if j >= 2:
                print(f"Time: {t2 - t1}")
                t_sum += (t2 - t1)
        
        print(f"Average Time: {t_sum / (image_nums - 2)}")
        
        # Assemble image
        dst_base = ibuf_dst
        for row in range(height):
            slave_no = row % slave_size
            slave_row = row // slave_size
            src_offset = slave_row * width * 3
            dst_offset = row * width * 3
            dst_base[dst_offset:dst_offset + width * 3] = ibuf_src[slave_no][src_offset:src_offset + width * 3]
        
        # Encode ibuf_dst to JPEG, write size and buffer to socket, close connections
        write_image_disk(ibuf_dst, width, height, "test.jpg")
        
        slave_comm.Disconnect()
        MPI.Finalize()
    else:
        pass  # Slave process logic not detailed in master workflow

def send_tf1d(comm):
    # Send transfer function data to slaves [S1, unofficial]
    pass

def write_image_disk(data, width, height, filename):
    # Encode to JPEG and write to disk/socket [S1, unofficial]
    pass

if __name__ == "__main__":
    main()
```

## Subtopics

### [MPI Master-Slave Octree Volume Rendering](2744-mpi-master-slave-octree-volume-rendering.md)
Uses spatial octree encoding for data partitioning and efficient traversal, differing from this method's uniform slice-based distribution.

### [MPI Parallel Slice-Based Volume Rendering](3827-mpi-parallel-slice-based-volume-rendering.md)
Operates on uniform slice blocks without hierarchical structures, similar to this method's slice distribution but potentially differing in communication topology.

### [Transputer Pipeline Volume Rendering System](20417-transputer-pipeline-volume-rendering-system.md)
Uses a strict linear pipeline with fixed processes, unlike the master-slave model with dynamic spawning.

## Operating characteristics
- **Time Complexity:** Dominated by the rendering time on slaves and the network latency for image assembly. The master's assembly is $O(H \times W)$ where $H$ is height and $W$ is width [S1, unofficial].
- **Memory Complexity:** $O(S \times \lceil H/S \rceil \times W \times 3)$ for the image buffer, where $S$ is `slave_size` [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales with the number of slaves, but limited by the TCP bandwidth for image assembly and the master's ability to assemble the image [S1, unofficial].
- **Strengths:** Simple master-slave model, easy to implement with MPI and TCP [S1, unofficial].
- **Limitations:** TCP bottleneck for image assembly, potential load imbalance if slices have varying complexity [S1, unofficial].
- **When to use:** Small to medium-sized volumes where TCP overhead is acceptable, or when MPI-only image decomposition is not feasible [S1, unofficial].
- **When not to use:** Large-scale distributed rendering where MPI-based image decomposition is more efficient [S1, unofficial].

## Background
This method originates from an unofficial GitHub repository [S1, unofficial], demonstrating a practical implementation of parallel volume rendering using MPI for process management and TCP for image assembly. It is used in educational or prototype contexts for understanding distributed rendering workflows [S1, unofficial].

## Sources
[S1] hopexn/VolumeRenderingParallel, https://github.com/hopexn/VolumeRenderingParallel, fetched 2026-10-27 (unofficial)
