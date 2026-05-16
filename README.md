# Machine Learning Library From Scratch

A minimal neural network library written in C from scratch, with a tiny
autodiff engine and an MNIST training demo. No external ML libraries.

## What's in here

| File | Purpose |
|---|---|
| `main.c` | Everything: matrix ops, autodiff graph, training loop, MNIST demo |
| `base.h` | Fixed-width integer typedefs, size macros (`KiB`/`MiB`/`GiB`), `MIN`/`MAX` |
| `prng.h` / `prng.c` | PCG random number generator |
| `mnist.ipynb` | Downloads MNIST via `tensorflow_datasets` and writes `*.mat` files |
| `README.md` | This file |

The library uses plain `malloc` / `calloc` / `free` for memory.

## First-time setup: generate the MNIST data

**Before anything else**, run `mnist.ipynb` once. It downloads MNIST via
`tensorflow_datasets` and writes the four data files the C program reads:

```
train_images.mat   (60000 x 784 float32)
train_labels.mat   (60000 x 1   float32)
test_images.mat    (10000 x 784 float32)
test_labels.mat    (10000 x 1   float32)
```

Requirements:
```
pip install tensorflow tensorflow-datasets
```

Open the notebook and run its single cell, or from the command line:
```
jupyter nbconvert --to notebook --execute mnist.ipynb
```

If you skip this step, `./main` will segfault on the first `mat_load` call
because `fopen` returns `NULL` for the missing files.

## Build

```
gcc -Wall -Wextra -o main main.c -lm
```

`-lm` is required (linker pulls in `expf` / `logf` / `sqrtf` from libm) and
must come **after** `main.c`.

## Run

```
./main
```

The demo trains a 784 -> 16 -> 16 -> 10 MLP with one residual connection
for 10 epochs at batch size 50, learning rate 0.01, and prints per-batch
cost plus per-epoch test accuracy.

## How the model is wired

`create_mnist_model` in `main.c` builds the computation graph from
primitive `model_var` nodes (`mv_create`, `mv_matmul`, `mv_add`, `mv_relu`,
`mv_softmax`, `mv_cross_entropy`). `model_compile` topologically sorts the
graph into a `model_program`. `model_prog_compute` runs the forward pass;
`model_prog_compute_grads` runs reverse-mode autodiff. SGD is done inline
in `model_train`.

To define a different model, write a new function in the shape of
`create_mnist_model` and call it before `model_compile`.

## Acknowledgments

This project follows the build shown in [this YouTube video](https://www.youtube.com/watch?v=hL_n_GljC0I&t=4108s)
step by step. I used the video as a guide for what to build and in what
order, but wrote the implementation in my own style — studying the
underlying mathematics (matrix calculus, reverse-mode autodiff, Xavier
initialization, etc.) as I went.

[Claude Code](https://claude.com/claude-code) was then used to add code
comments, write this README, and help debug a stubborn segfault or two
along the way.
