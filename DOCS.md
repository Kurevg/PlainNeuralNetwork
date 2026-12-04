# plainnn: technical documentation

This is the full technical documentation and specification of `plainnn`: behavior of every command, file formats, math used by the code, tests and code conventions.

- `README.md` is a short introduction for beginners (what it is, how to try it). It must not duplicate details from this file.
- A separate study material with all formulas, derivations and their meaning is planned as an appendix (not part of the implementation work).

> **Note for implementers (human or automated):** this file is the single source of truth for the project.
> Sections are numbered (for example `§6.2`) so that tasks can reference them. If code and this document disagree, fix the code or ask for a change of the document; do not silently diverge.

## Table of contents

1. Overview and scope
2. Requirements and installation
3. Project layout
4. Command-line interface
5. Interactive mode (menu)
6. Commands
7. Datasets
8. Model file
9. Math
10. Seed and reproducibility
11. Plot windows
12. Tests
13. Code conventions
14. Origin of the project

---

## 1. Overview and scope

### 1.1 Features

- Fully connected network with configurable hidden layers
- Hidden activations: `sigmoid`, `tanh`, `relu`
- Output: `sigmoid` + MSE loss, or `softmax` + cross-entropy loss (fixed pairs, see 1.3)
- Weight initialization: `xavier`, `he`, `auto`
- Training with epochs, mini-batches (batch size 1 = online SGD), shuffling
- Datasets: image folders (searched recursively) and CSV files
- Loss curve: shown in a separate window and/or saved to a file
- Models are saved together with their full configuration
- Evaluation: accuracy and confusion matrix
- Interactive menu so that the model path does not have to be typed for every command

### 1.2 Out of scope

Regression, GPU, optimizers other than plain gradient descent (no momentum, no Adam), data augmentation, validation splits (the user passes a separate dataset to `evaluate`), JSON datasets, saving the loss history.

### 1.3 Output activation and loss are a fixed pair

| Output activation | Loss | Output delta |
|---|---|---|
| `sigmoid` | MSE | `(yhat - y) * f'(a_L)` |
| `softmax` | cross-entropy | `(yhat - y)` |

There is no separate loss option, so an invalid combination cannot be built. The pair is stated explicitly wherever the configuration is printed (see 6.0) and in this document.

---

## 2. Requirements and installation

### 2.1 Python and dependencies

- Python >= 3.9
- [NumPy](https://numpy.org/) `>=1.20` (core)
- [Pillow](https://github.com/python-pillow/Pillow) `>=9.1` (image loading; `Image.Resampling` exists since 9.1)
- [matplotlib](https://matplotlib.org/) (optional, only for plots)
- [pytest](https://github.com/pytest-dev/pytest) (development only)

Versions are minimums; lower is better as long as everything works. Verify the minimums against library documentation when creating the repository.

### 2.2 Files

- `requirements.txt`: `numpy`, `Pillow` (with the minimum versions above)
- `requirements-dev.txt`: `-r requirements.txt`, `pytest`, `matplotlib`

```
pip install -r requirements.txt        # numpy, Pillow
pip install matplotlib                 # optional, for --plot / --plot-out
pip install -r requirements-dev.txt    # pytest (+ matplotlib)
```

There is no `pyproject.toml` and no installable package. The program is started only with `python cli.py ...`.

### 2.3 Quick start

The user-facing quick start lives in `README.md`. Every command shown there must be real and must be covered by a test (see 12, items 5 and 9), because a beginner will copy and paste it. The `--lr` and `--epochs` values for XOR are chosen and verified by that test.

---

## 3. Project layout

```
cli.py                  # entry point: argparse parser, main(), interactive menu
conftest.py             # empty file, see 3.1
dataset_example.csv     # XOR example, default dataset for `init`
requirements.txt
requirements-dev.txt
README.md               # short beginner-oriented introduction
DOCS.md                 # this document
.gitignore
plainnn/
  __init__.py
  core/
    __init__.py
    activations.py      # sigmoid, tanh, relu, softmax + derivatives
    losses.py           # mse, cross_entropy, output deltas
    initializers.py     # xavier, he, auto
    network.py          # Network: forward, backward, parameters
    trainer.py          # epochs, batches, shuffling, loss history
    metrics.py          # accuracy, confusion matrix and its text formatting
  loaders/              # code that READS datasets; no datasets live here
    __init__.py         # load_dataset(): detects images vs CSV from the path
    dataset.py          # Dataset container, class list, one-hot
    images.py           # folder scanning, image preprocessing
    tabular.py          # CSV loading
  storage/
    __init__.py
    model_io.py         # save/load .npz + meta
  plotting.py           # plot windows (separate process), plot files
  ui.py                 # prompts, confirmations, formatted output helpers (used by cli.py)
  commands.py           # command handlers (init, train, evaluate, run, info)
tests/
```

### 3.1 Why `conftest.py` exists

`cli.py` lives in the repository root and the project is not installed as a package. An **empty `conftest.py` in the root** makes pytest add the root directory to `sys.path`, so tests can `import cli` and `import plainnn` without installation. Do not delete it and do not put code in it.

### 3.2 Notes

- The default dataset path for `init` is `dataset_example.csv` located **next to `cli.py`** (computed from `__file__`, not from the current working directory).
- `plainnn/loaders/` contains only Python modules that load datasets. Datasets are always provided by the user (except `dataset_example.csv`).
- `.gitignore`: `__pycache__/`, `*.npz`, `.pytest_cache/`, `*.egg-info/`.

---

## 4. Command-line interface

```
python cli.py                       # interactive menu (needs a terminal), see 5
python cli.py <command> [options]   # single command
```

Commands: `init`, `train`, `evaluate`, `run`, `info`.

### 4.1 Missing parameters

- In a terminal, a missing parameter is requested with `input()`; the default is shown in brackets and Enter accepts it. Fixed choices are numbered (see 5.2).
- `--no-input` disables questions: defaults are used for optional parameters, and missing required parameters are an error.
- Without a TTY (scripts, CI) the behavior is the same as with `--no-input`. If every required parameter is given on the command line, the command runs normally. If something required is missing, the program exits with an error that lists the missing parameters.
- Required parameters: `--model` (all commands), the dataset path (`train`, `evaluate`), and the input (`--image` or `--vector`) for `run`. `init` has a default dataset (3.2).

### 4.2 Confirmations

| Situation | Question | Default | Without TTY |
|---|---|---|---|
| `init`, file does not exist | `Create model? (Y/n)` | Y | needs `--yes`, otherwise error |
| `init`, file exists | `Model file exists. Overwrite? (y/N)` | N | needs `--yes`, otherwise error |
| `train`, after training | `Save weights to <file>? (Y/n)` | Y | needs `--yes`, otherwise error **before** training starts |

`--yes` answers the question affirmatively without asking.

### 4.3 Errors and exit codes

User errors (missing file, bad option, mismatched dataset, and so on) print a short message to stderr without a traceback and exit with a non-zero code. `0` means success. Declining a confirmation is not an error.

### 4.4 Printing the configuration

`init`, `train`, `info` print the same configuration block:

```
Network:            2 -> 20 -> 20 -> 2
Hidden activation:  sigmoid
Output:             sigmoid + MSE loss (fixed pair)
```

For softmax the output line is `softmax + cross-entropy loss (fixed pair)`.

### 4.5 Dataset summary

Whenever a dataset is selected (`init`, `train`, `evaluate`), the number of inputs and outputs is printed immediately:

```
Dataset: dataset_example.csv | 4 samples | inputs: 2 | outputs: 2 (classes: false, true)
```

---

## 5. Interactive mode (menu)

`python cli.py` without arguments in a terminal opens the menu. Without a TTY and without arguments, the program prints the help text and exits with an error.

```
Current model: (none)
1. Create model (init)
2. Train
3. Evaluate
4. Run one input
5. Model info
6. Select model file
0. Exit
```

### 5.1 Principles

- The dialog does **not** duplicate logic. It only collects arguments into the same structure that `argparse` produces and calls the same command handlers. It can be tested by replacing `input`.
- The current model path and the last dataset path are remembered in memory for the session only, so they are typed once.
- After each command the menu is shown again. Errors are printed as short messages, never as tracebacks.
- Plot windows (section 11) stay open while the menu is used; on exit they are closed.

### 5.2 Number-based choices

Fixed choices are selected with numbers; Enter takes the default:

```
Hidden activation: 1) sigmoid  2) tanh  3) relu  [1]:
```

Paths and numeric values are typed as text.

---

## 6. Commands

### 6.0 Shared rules

- The number of inputs and outputs is printed whenever a dataset is selected (4.5).
- Architecture and preprocessing live in the model file. Commands other than `init` never take architecture options.
- Dataset loading options valid in `init`, `train`, `evaluate`: `--resize`, `--label-from name|folder`. In `init`, `--size WxH` and `--invert` define preprocessing and are stored in the model (images only). `--resize` and `--label-from` are not stored; they are per-call loading options.

### 6.1 `init`: create a model without training

`python cli.py init [DATASET] --model PATH [options]`

`DATASET` is used only to determine the number of inputs and the class list. Default: `dataset_example.csv` (3.2).

Order of steps:

1. Dataset selection (default shown).
2. Dataset summary (4.5).
3. Network and preprocessing parameters.
4. Configuration block (4.4), seed shown.
5. Confirmation (4.2). On success the file with initial weights is written.

| Option | Default | Description |
|---|---|---|
| `--model PATH` | required | Model file to create |
| `--hidden N [N ...]` | `20 20` | Hidden layer sizes. Input size comes from the dataset, output size = number of classes |
| `--activation` | `sigmoid` | Hidden activation: `sigmoid`, `tanh`, `relu` |
| `--output` | `sigmoid` | `sigmoid` (MSE) or `softmax` (cross-entropy), see 1.3 |
| `--init` | `auto` | `xavier`, `he`, `auto` (see 9.6) |
| `--seed N` | random | Seed stored in the model (see 10). If omitted, a random one is generated and **still stored** |
| `--size WxH` | `32x32` | Image size (images only) |
| `--invert` | off | Invert image values (images only) |
| `--resize` | off | Stretch images to `--size` instead of skipping them |
| `--label-from` | `name` | `name` or `folder` |
| `--yes` | off | Skip the confirmation |
| `--no-input` | off | Disable questions (4.1) |

### 6.2 `train`: one training session

`python cli.py train DATASET --model PATH [options]`

`train` never creates a model. If the model file does not exist, it is an error (use `init`). The architecture and preprocessing are read from the file; there are no `--hidden`, `--size`, `--invert`, `--seed` options. A session is one call.

Session flow:

1. Load the model. Load the dataset using the model's preprocessing. Print the header (see example below).
2. Check compatibility: the number of inputs must match the model; every label must exist in the model's class list. Otherwise: error.
3. Compute metrics **before** training (whole dataset, fixed weights).
4. Train in memory; print progress every `--log-every` epochs.
5. Compute metrics **after** training in the same way (whole dataset, fixed weights).
6. Print the result block. If the final loss is greater than the loss before training, print `Warning: loss increased` first.
7. Show/save plots (`--plot`, `--plot-out`). The plot window opens **before** the save question.
8. Ask `Save weights to <file>? (Y/n)`. On `n`, print `Training discarded, <file> unchanged` and leave the file as is. On `Y`, overwrite the file with the new weights and the updated `trained_epochs`.

| Option | Default | Description |
|---|---|---|
| `--model PATH` | required | Existing model file |
| `--lr` | `0.1` | Learning rate |
| `--epochs` | `100` | Number of passes over the dataset in this session |
| `--batch-size` | `1` | 1 = online SGD; N (dataset size) = full batch |
| `--no-shuffle` | off | Disable shuffling between epochs |
| `--log-every` | `10` | Print the loss every N epochs |
| `--plot` | off | Show the loss curve in a separate window (section 11) |
| `--plot-out FILE` | none | Save the loss curve to a file |
| `--resize`, `--label-from` | see 6.0 | Dataset loading options |
| `--yes` | off | Save without asking. Required without a TTY; without it the program fails **before** training starts |
| `--no-input` | off | Disable questions |

Notes:

- There is no "continue training?" loop and no `--resume`. To train further, call `train` again on the same file. In the menu this is one menu item.
- `trained_epochs` in the model accumulates across saved sessions (two saved sessions of 100 epochs give 200). A discarded session changes nothing.
- The loss history is not stored in the file.
- Seed is not an option of `train`; shuffling uses the model's seed (10.2).

Example output (XOR):

```
$ python cli.py train dataset_example.csv --model xor.npz --lr 0.5 --epochs 5000 --log-every 1000

Model:      xor.npz (trained epochs so far: 0, seed: 42)
Dataset:    dataset_example.csv | 4 samples | inputs: 2 | outputs: 2 (classes: false, true)
Network:    2 -> 20 -> 20 -> 2
Hidden activation: sigmoid
Output:     sigmoid + MSE loss (fixed pair)
Training:   epochs 5000 | batch size 1 (online SGD) | learning rate 0.5 | shuffle on

Before training: loss 0.2543 | accuracy 50.0% (2/4)

Epoch lines show the running mean loss during the epoch (weights change while it is computed).
Epoch 1000/5000 | mean loss 0.2488
Epoch 2000/5000 | mean loss 0.0912
Epoch 3000/5000 | mean loss 0.0138
Epoch 4000/5000 | mean loss 0.0071
Epoch 5000/5000 | mean loss 0.0048

Result (loss and accuracy measured on the whole dataset with fixed weights)
  Loss:            0.2543 -> 0.0045
  Accuracy:        50.0% (2/4) -> 100.0% (4/4)
  Trained epochs:  0 -> 5000
  Time:            1.2 s

Save weights to xor.npz? (Y/n)
```

Rules for this output:

- The "mean loss" in epoch lines is the running mean over the epoch while weights change, so it differs slightly from the final loss in the result block. This is stated in the output (the note line above).
- "Before" and "after" metrics are computed in the same way and are comparable.
- For image datasets the header gets one more line: `Preprocessing: 32x32, grayscale, invert on`.
- Per-sample results are not printed (use `evaluate` or `run`).
- Epoch numbers in the log are session-relative (`1000/5000`); the result block shows the cumulative `trained_epochs`.

### 6.3 `evaluate`: measure quality

`python cli.py evaluate DATASET --model PATH [--confusion] [--resize] [--label-from name|folder]`

Prints the dataset summary (4.5), accuracy (`correct / total`) and optionally the confusion matrix. Preprocessing is taken from the model. Labels must exist in the model, and the number of inputs must match; otherwise: error.

Accuracy: the class with the largest output value is compared with the true label.

Confusion matrix (`--confusion`): rows = true class, columns = predicted class, diagonal = correct answers.

```
true\pred   cat  dog  bird
cat           9    1     0
dog           2    7     1
bird          0    0    10
```

The dataset passed to `evaluate` is chosen by the user (the training set or a different one); the program does not split data automatically.

### 6.4 `run`: run one input through the network

`python cli.py run (--image PATH | --vector "v1,v2,...") --model PATH [--show-all] [--resize]`

- Default: prints the winning class and its value (`3  0.912`).
- `--show-all`: prints every class with its value.
- For `softmax` the values are probabilities (they sum to 1). For `sigmoid` they are independent scores and need not sum to 1.
- `--image` uses the model's stored preprocessing (size, invert). A wrong size is an error unless `--resize` is given. `--vector` must have exactly as many values as the model has inputs.

### 6.5 `info`: inspect a model

`python cli.py info --model PATH`

Prints: format version, configuration block (4.4), number of parameters, classes (in output order), input kind (`image` / `vector`), preprocessing (for images), initialization used, **seed**, trained epochs.

---

## 7. Datasets

The dataset type is detected from the path: a directory means images, a file with the `.csv` extension means vectors. Anything else is an error.

### 7.1 Images (directory)

- The directory is searched recursively. Supported: `png`, `jpg`, `jpeg`, `bmp`. File paths are processed in **sorted** order (reproducibility, see 10.3).
- `--size WxH` (default `32x32`, `init` only): only images of this size are used; others are skipped with a warning. If nothing is left, it is an error.
- `--resize`: instead of skipping, stretch the image to `WxH` (bilinear interpolation, aspect ratio is **not** preserved).
- `--invert`: use `1 - value` (dark ink on a light background becomes "active").
- `--label-from name` (default): label is the file name without extension (`3.png` -> `3`).
- `--label-from folder`: label is the parent folder name (`cats/001.png` -> `cats`).

Pipeline: open -> composite alpha onto a **white** background (transparent pixels become white) -> grayscale -> resize if needed -> scale to [0, 1] -> invert if requested -> flatten to a vector. The input size is `width * height`.

### 7.2 CSV (file)

The first row is a header. All columns except the last are numeric inputs; the last column is the class label. Errors point to the file and row.

`dataset_example.csv` (XOR) in the repository root:

```csv
x1,x2,label
0,0,false
0,1,true
1,0,true
1,1,false
```

Three classes with two features:

```csv
x,y,label
0.1,0.2,left
0.2,0.1,left
0.9,0.8,right
0.8,0.9,right
0.5,0.9,up
```

### 7.3 Classes

- The class list is built when the model is created, and it is **sorted** so that it does not depend on the file system or on the order in which files are found. Output neuron `i` corresponds to class `i`.
- If all labels are numeric, they are sorted as numbers (`2` before `10`); otherwise as strings.
- One-hot targets are built internally from the class list.
- The class list is stored in the model. In `train`, `evaluate` and `run`, dataset labels are matched against the model's list and are **not** re-sorted. An unknown label is an error.

---

## 8. Model file

A single `.npz` file:

- `matrix_<i>`: weights of layer `i`, shape `(out, in)`
- `bias_<i>`: biases of layer `i`, shape `(out, 1)`
- `meta`: JSON string with: format version, layer sizes, hidden activation, output activation, loss name, initialization name, classes, input kind (`image` / `vector`), preprocessing (size, invert), **seed**, trained epochs

Rules:

- Loading validates all shapes against `meta`. A mismatch is an error. There is no "confirm and load anyway".
- Files are read with `allow_pickle=False`.
- Writing a model never happens silently over an existing file; see 4.2.

---

## 9. Math

This section is the implementation-level summary (what the code must compute). Derivations and explanations belong to the separate study material.

Column-vector convention. For layer `l` (`l = 1..L`) with input `x_{l-1}`:

```
a_l = W_l x_{l-1} + b_l        z_l = f_l(a_l)
```

### 9.1 Losses

Batch size `m`, one-hot target `y`:

```
MSE (sigmoid output):            J = (1/m) * sum over samples of 1/2 * sum_k (y_k - yhat_k)^2
Cross-entropy (softmax output):  J = -(1/m) * sum over samples of sum_k y_k * log(yhat_k)
```

### 9.2 What is propagated backwards

The error that is propagated back is the **derivative** of the loss, not the loss value. The square in MSE disappears in the derivative: `dJ/dyhat = yhat - y`. (Using the loss value itself as the error is always non-negative, so every correction would go in one direction; this was a problem in the original script.)

### 9.3 Output delta

```
sigmoid + MSE:  delta_L = (yhat - y) * f'(a_L)
softmax + CE:   delta_L = (yhat - y)
```

### 9.4 Hidden deltas

The derivative of the layer's **own** activation is applied at every layer:

```
delta_l = (W_{l+1}^T delta_{l+1}) * f_l'(a_l)
```

(The original script omitted the derivative of the next layer inside the sum; here it is correct and verified by a numerical gradient check, see 12.)

### 9.5 Gradients and update

Averaged over the batch of `m` samples:

```
dJ/dW_l = (1/m) * delta_l x_{l-1}^T        dJ/db_l = (1/m) * sum of delta_l over samples
W_l <- W_l - lr * dJ/dW_l                   b_l <- b_l - lr * dJ/db_l
```

Samples are stored as the columns of a matrix, so one code path serves any batch size. One epoch = one pass over all samples; the epoch loss reported in the log is the running mean over the epoch.

### 9.6 Activations and stability

- `sigmoid' = s(1 - s)`, `tanh' = 1 - tanh^2`, `relu' = 1 if a > 0 else 0`.
- Sigmoid is computed in a numerically stable form (no overflow for large negative inputs).
- Softmax subtracts the maximum before exponentiation.
- `log` arguments are clipped away from 0.

### 9.7 Weight initialization (biases are always zero)

```
xavier (Glorot, UNIFORM):  W ~ U(-L, L),  L = sqrt(6 / (fan_in + fan_out))
he (Kaiming, NORMAL):      W ~ N(0, sigma^2),  sigma^2 = 2 / fan_in
auto:                      he if the hidden activation is relu, otherwise xavier
```

Explicitly: **Xavier is the uniform variant, He is the normal variant**, following the original papers. `fan_in` is the input size of the layer, `fan_out` the output size. `auto` is the default.

---

## 10. Seed and reproducibility

### 10.1 Where the seed comes from

The seed is set only in `init` (`--seed`). If omitted, a random seed is generated. In both cases it is stored in the model file and shown by `info`, so every model is reproducible.

### 10.2 How it is used

- Initial weights: `numpy.random.default_rng(seed)`.
- Shuffling in `train`: `numpy.random.default_rng([seed, trained_epochs])`, where `trained_epochs` is the value stored in the model at the **start** of the session. A session that starts at epoch 0 and one that starts at epoch 100 therefore get different permutations, and each is reproducible. Within a session, one generator is used for all epochs.
- No global `numpy.random` state is used anywhere.

### 10.3 Condition

The same model file, the same dataset, the same file order and the same options give the same result. Therefore image loaders must process paths in sorted order.

---

## 11. Plot windows

### 11.1 Behavior

- `--plot` opens a window with the loss curve. Several windows can be open at the same time, also while the interactive menu is used.
- Each window is a **separate process** started with `multiprocessing` using the `spawn` context (same behavior on Windows, macOS and Linux). The child process imports matplotlib, draws the curve and calls the normal blocking `plt.show()`. The window stays responsive because it has its own event loop.
- Rationale: `plt.show(block=False)` in the main process does not work reliably while the program waits in `input()`, because the GUI event loop does not run.
- The parent process **never imports matplotlib**. It only checks that it is installed (`importlib.util.find_spec`) and reports a missing installation **before** training starts.
- The history is passed to the child process as an argument or via a temporary file.
- Menu mode: windows are closed on exit. Single-command mode (`python cli.py train ... --plot`): after the save question the program waits until the windows are closed.
- If no GUI backend is available, the child prints a warning that suggests `--plot-out`.
- `--plot-out FILE` writes an image with the `Agg` backend (no window, no GUI needed) and is independent of the above.
- `cli.py` must guard its entry point with `if __name__ == "__main__":` (required by `spawn`).

### 11.2 Module

`plainnn/plotting.py` contains the window launcher and the file writer. Imports of matplotlib are lazy (inside functions). A missing matplotlib gives a clear message with the install command.

---

## 12. Tests

Run with `pytest` from the repository root (see 3.1). Tests create their own temporary data (`tmp_path`); no datasets are stored in `tests/`. Set `MPLBACKEND=Agg` for plot tests; the process launcher is replaced by a stub.

Required coverage:

1. **Activations**: values, derivatives, no overflow for large inputs, softmax rows sum to 1.
2. **Losses**: values and output deltas for both fixed pairs.
3. **Initializers**: Xavier is uniform within `L`, He has the expected variance, `auto` selection, biases are zero.
4. **Gradient check**: `Network.backward` compared with numerical gradients (central finite differences) for every hidden activation with both output pairs, on a network with at least two hidden layers.
5. **Training**: XOR reaches 100% accuracy with a fixed seed and parameters from the Quick start (this test fixes the exact `--lr` / `--epochs`); reproducibility for the same seed; batch sizes 1, intermediate, N; shuffling differs between sessions with different `trained_epochs`.
6. **Datasets**: PNG with alpha (transparent -> white), skip by size with a warning, `--resize`, `--invert`, `--label-from name|folder`, sorted order, CSV with bad rows, numeric class sorting.
7. **Storage**: save/load round-trip including `meta`, shape mismatch error, `allow_pickle=False`, no silent overwrite.
8. **CLI** through `main([...])`: every command, missing model for `train` is an error, `train` with `--yes` and without, behavior without TTY, missing required parameters listed in the error, confirmation flows, the menu with substituted `input`, the `Warning: loss increased` line, `Training discarded` on `n`.
9. **README commands**: the Quick start sequence from `README.md` (init, train, evaluate, run, info on `dataset_example.csv`) runs end to end and the XOR model reaches 100% accuracy.

---

## 13. Code conventions

1. Everything is in English: code, comments, docstrings, messages, `README.md`, `DOCS.md`.
2. `snake_case` for functions and variables, `PascalCase` for classes. Type hints on all public functions, with `from __future__ import annotations` (Python 3.9). Docstrings for public functions and classes.
3. Validation uses exceptions, not `assert` (asserts disappear with `-O`).
4. No absolute or machine-specific paths anywhere. No module executes work at import time; entry points are guarded by `if __name__ == "__main__":`.
5. No mutable default arguments. No `except:` without a type; do not hide errors.
6. No debug prints, no commented-out code, no dead code.
7. Dependencies: NumPy and Pillow are required, matplotlib is optional with lazy import. The standard library covers CLI (`argparse`), CSV (`csv`) and JSON (`json`).
8. `README.md`, `DOCS.md` and sources contain no license text and no license headers; the license is added separately by the repository owner.
9. `README.md` stays short and beginner-oriented (what it is, install, try it, where to read more). All details live in `DOCS.md` and are not duplicated.

---

## 14. Origin of the project

The project grew from a personal learning script. What was kept: the column-vector layout, `(out, in)` weight shapes, `matrix_i` / `bias_i` keys in `.npz`, grayscale and invert image preprocessing, top-1 or full output, the loss-curve plot, and the idea of labeling images by file name.

What was fixed: hidden-layer backpropagation (9.4), the error definition (9.2), positive-only weight initialization (now Xavier/He with zero biases), the cross-entropy loss, the sigmoid-only update, the hard-coded paths, switching behavior by commenting code in and out (now commands and options), and the unused heavy dependency on `manim`.
