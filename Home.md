# What is Tinygrad
Tinygrad is a deep learning framework, that is compact, simple, fast and  resource efficient. At the user api level tinygrad looks like any modern tensor library, where one works with a Tensor class to perform computation. Tinygrad has two main strategies to reach the goal of being fast and resource efficient. The first strategy is to reduce memory access by merging and removing redundant operations done on tensors. The second strategy is to make it easy to make good computational accelerators.

## Some features of tinygrad
* Tensor manipulation and fast computation, using various backends.
* Auto grading.
* Lazy evaluation.
* Compactness, Tinygrad aims to be a compact, originally aiming for less than 1000 lines of code. 

## Speed strategies
### Optimizing operations
The computation of tensors are deferd until the result is needed. This deference allows tinygrad to make a graph of what operations are done to a tensor, then optimize the graph by removing redundant operations from the graph and to merge certain operations.

### Simplicity of computational accelerators
Making efficient computational accelerators is complex, by keeping the interface to the computational accelerator simple, tinygrad makes it easier to get all the performance out of the accelerator hardware.

## Code

###  File structure

```
├── LICENSE
├── README.md
├── accel - Accelerator implementations
├── docs - Tinygrad Documentation
├── examples - Tinygrad usage examples
├── extra - Extra things that is not considered core Tinygrad
├── test - Tests for Tinygrad
├── tinygrad - Core Tinygrad
│   ├── ast.py - Defintions for representing abstract syntax trees
│   ├── graph.py - Creating visual graphs of the Tensors depencies.
│   ├── helpers.py - Various helper functions
│   ├── lazy.py - Things that deal with the lazy Evaluation of Tensors
│   ├── llops - Definitions for low level Operations 
│   ├── mlops.py - Mid level Operations 
│   ├── nn - Neural network level things
│   ├── ops.py - Basic definitions for Tensor Operations 
│   ├── shape - Things that deal with Tensor shapes
│   └── tensor.py - Main Tensor Class
```

### Important Classes
* Tensor - Main Tensor class 
* LazyOp - Class that is used to track operations that should be executed on a Tensor .
* DeviceBuffer - Abstract class representing an accelerator hardwares backing buffer of a Tensor object
* ShapeTracker - Tracks “changes” made to a Tensors shape, this used to determine if a Tensors backing memory is contiguous. Knowledge of the memory layout of a tensor allows an accelerator to load a large memory section with many values in a single memory request . Rather than loading each value from memory by itself in many request.
* View - Class that represents some way (a shape) of looking at the values of a Tensor.
* ZeroView - Class that does virtual 0 padding around the values of a tensor. 