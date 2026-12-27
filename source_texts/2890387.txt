# Parallel Mandelbrot Set using MPI

This project implements a parallel computation of the Mandelbrot set using MPI (Message Passing Interface). The goal is to explore parallel programming concepts such as workload distribution, communication overhead, and load balancing in distributed systems.

Two scheduling strategies are implemented and compared:

• Static scheduling – each process is assigned a fixed block of rows to compute  
• Dynamic scheduling – a master–worker approach where tasks are distributed dynamically to balance the workload

The project evaluates the performance of both approaches by measuring runtime, speedup, and efficiency across different numbers of processes.

The results show how dynamic scheduling can improve load balancing when computational workload is uneven, while static scheduling offers lower communication overhead.

## Technologies
- C
- MPI (OpenMPI)
- Parallel Programming
