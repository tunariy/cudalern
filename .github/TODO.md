# TODO

## Array Operations

- [ ] Get rid of the shitty ass C style casts for kernel functions on launches
- [ ] Fix the exception propagation across the API

### Matrix Operations (Rank=2)

- [ ] Tiled matrix multiplication with shared memory
  - [ ] Support for non-square and non-power-of-two matrices (padding with boundary checks)
  - [ ] Warp-level reduction for dot product accumulation
  - [ ] Tile size selected at runtime via auto-tuner
- [ ] `transpose() const`
- [ ] `trace() const`

### Reduction Operations

- [ ] Warp-level reduction using `__shfl_down_sync`
  - [ ] `sum_all()`, `mean_all()`, `max_all()`, `min_all()`
  - [ ] `sum(dim)`, `mean(dim)`, `max(dim)`, `min(dim)`

## Autograd and Training

### Core Autograd

- [ ] **Tensor class** – wraps `NdArray`, stores `data` (forward), `grad` (backward), `requires_grad` flag, and `grad_fn` (callable for backward)
  - [ ] Use `std::shared_ptr` for graph nodes to enable reference counting
  - [ ] Implement `backward()` to traverse the graph and accumulate gradients
  - [ ] Support `detach()` and `zero_grad()` methods

- [ ] **Gradient functions (GradFn)** – each operation defines a backward pass
  - [ ] Base class `GradFn` with virtual `apply(std::vector<Tensor>& grads)` method
  - [ ] Implement for each op: `Add`, `Mul`, `MatMul`, `ReLU`, `Log`, `Exp`, `Sum`, `Broadcast`
  - [ ] Accumulate gradients correctly (add to existing `grad` if multiple paths)

- [ ] **Operation registration** – functional style (e.g., `add(a, b)` returns a `Tensor` and builds the graph)
  - [ ] Overload operators (`+`, `*`, `-`, etc.) for convenience
  - [ ] Ensure operations are differentiable (propagate `requires_grad`)

### Neural Network Layers (nn::)

- [ ] **Linear (fully connected)** – `output = input @ weight.T + bias`
  - [ ] Stores `weight` and `bias` as `Tensor` parameters with `requires_grad=True`
  - [ ] Forward pass uses `matmul` + broadcasted bias addition
  - [ ] Backward pass handled automatically via autograd

- [ ] **Activation functions** – stateless functions:
  - [ ] `ReLU` (in-place variant optional)
  - [ ] `Tanh`, `Sigmoid`

- [ ] **Normalization layers** (optional for later):
  - [ ] `BatchNorm1d` (for MLPs)
  - [ ] `LayerNorm` (for Transformers)

- [ ] **Dropout** – stochastic mask for regularization (forward only, no gradient)

### Loss Functions

- [ ] **Mean Squared Error (MSE)** – `loss = mean((pred - target)^2)`
- [ ] **CrossEntropyLoss** – combine `log_softmax` and `nll_loss`
  - [ ] Implement stable `log_softmax` (subtract max)
  - [ ] Implement `nll_loss` (negative log likelihood)
- [ ] **L1 / Smooth L1** (optional)

### Optimizers

- [ ] **SGD** – basic stochastic gradient descent: `param -= lr * grad`
  - [ ] Support momentum (classical or Nesterov)
  - [ ] Support weight decay (L2 regularization)
- [ ] **Adam** – adaptive moment estimation (more complex but recommended)
  - [ ] Maintain first and second moment buffers for each parameter
  - [ ] Implement bias correction and epsilon for numerical stability

### Training Loop Utilities

- [ ] **DataLoader** – abstract interface for batching, shuffling, and asynchronous prefetching
  - [ ] Use pinned memory and streams for efficient GPU transfers
  - [ ] Support `from_host_async` to copy batches while computation overlaps
- [ ] **Training loop** – generic function that runs epochs:
  - [ ] Forward pass, loss computation, backward, optimizer step, zero_grad
  - [ ] Log metrics (loss, accuracy) at configurable intervals
  - [ ] Validation loop after each epoch (or on demand)
- [ ] **Checkpointing** – save and load model parameters (weights and optimizer state)
  - [ ] Use binary serialization (e.g., `cereal` or custom format)

### High-Level Model API

- [ ] **Sequential container** – stack layers in order and call forward sequentially
  - [ ] `add_layer(Layer* layer)` method
  - [ ] Forward pass loops through layers
- [ ] **Parameter collection** – iterate over all `requires_grad` tensors (for optimizer)

## Testing

### Unit Tests

- [ ] duh

### Integration Tests

- [ ] **Tiny training** – train MLP on XOR or MNIST subset, verify convergence

## CUDA Kernel Optimizations (later)

- [ ] Memory coalescing patterns (ensure row-major contiguous access)
- [ ] Shared memory tile usage for matmul OR just cublas for matrix mul
- [ ] Warp-level primitives (`__shfl_down_sync`) for reductions
- [x] Async kernel launches with streams
- [ ] Kernel fusion: single kernel for `matmul + bias_add + relu` (fused multiply-add)

## Auto-Tuning & Benchmarking

- [x] Runtime block-size tuner for matmul
- [x] Benchmark harness using `benchtools`

## Documentation

### API Documentation

- [ ] Doxygen comments
- [ ] Usage examples for matmul, reductions, views

### User Guide

- [ ] Getting started guide
- [ ] Basic tensor operations
- [ ] Advanced usage
- [ ] Complete API reference

## Resources (Reading / References)

- [cuda matmul optimization](https://siboehm.com/articles/22/CUDA-MMM) – guide ig.
- [Sylvan Framework (GitHub)](https://github.com/moinfra/sylvan) – educational reference.
- [micrograd C++ port](https://github.com/kfish/micrograd-cpp-2023) – minimal autograd engine.
