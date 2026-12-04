# plainnn

A tiny neural network written with plain math, for learning.

There are no machine-learning frameworks here. The forward pass, backpropagation, losses and weight initialization are written by hand on top of [NumPy](https://numpy.org/), so you can read the code next to the formulas and see what a neural network actually does.

It solves one kind of task: **classification** (for example, "which digit is on this picture?" or "is the XOR result true or false?").

## What you can do

- Create a network with your own number of hidden layers and neurons
- Train it on a folder of images or on a small CSV table
- Watch the loss go down (in a separate window or saved as a picture)
- Save the trained network in a model file and use it again later
- Check how good it is (accuracy and confusion matrix)
- Feed it one image or one vector and see what it answers
- Try different activations (`sigmoid`, `tanh`, `relu`) and the two output types (`sigmoid` + MSE, `softmax` + cross-entropy) and compare the results

## Install

You need Python 3.9 or newer.

```
pip install -r requirements.txt
pip install matplotlib        # optional, only if you want loss plots
```

The first command installs NumPy and Pillow. Matplotlib is only needed for `--plot` and `--plot-out`.

## Try it in 2 minutes: XOR

XOR is the classic "hello world" of neural networks: two numbers go in, and the network has to learn that the answer is true when exactly one of them is set.

The repository contains `dataset_example.csv` with the XOR problem. Run the interactive menu in a terminal and follow the questions (press Enter to accept defaults):

```
python cli.py
```

Or do the same with commands:

```
python cli.py init --model xor.npz --hidden 4 --seed 42
python cli.py train dataset_example.csv --model xor.npz --lr 0.5 --epochs 5000 --log-every 1000
python cli.py evaluate dataset_example.csv --model xor.npz --confusion
python cli.py run --vector "0,1" --model xor.npz --show-all
python cli.py info --model xor.npz
```

What each step does:

| Command | Meaning |
|---|---|
| `init` | Creates a model file with random starting weights |
| `train` | Trains the model, shows the result and asks whether to save the new weights |
| `evaluate` | Measures accuracy on a dataset |
| `run` | Gives the network one input and prints its answer |
| `info` | Shows the settings stored in a model file |

`init` also asks a question before it writes the file, and `train` asks one before it overwrites the weights.

Training can be repeated: run `train` again on the same file to continue from where you stopped. If you answer `n` to the save question, nothing changes and the model file keeps its old weights.

Add `--plot` to `train` to see the loss curve in a window, or `--plot-out loss.png` to save it as a picture.

## Try it on your own images

Put your pictures into a folder. By default the file name is the answer: `3.png` means "this is a 3". Use `--label-from folder` if you sort pictures into folders named after the answer.

```
python cli.py init path/to/images --model digits.npz --size 32x32 --invert --hidden 20 20
python cli.py train path/to/images --model digits.npz --epochs 200 --batch-size 4 --plot
python cli.py run --image my_digit.png --model digits.npz --show-all
```

Images are converted to grayscale and must have the chosen size, so `--size 32x32` means that only 32x32 pictures are used and all others are skipped with a warning. If you want pictures of any size, add `--resize` to stretch them instead; it is a per-call option, so repeat it on every command that reads images. Use `--invert` for dark drawings on a light background.

`--size`, `--invert` and the network shape are stored in the model file, so `train` and `run` do not need them again.

## Good to know

- Your data is never stored in this repository. You pass the path to it.
- Everything about a network (layers, activations, class names, image size) is stored in the model file, so you do not have to repeat it. Only `--resize` and `--label-from` are given per command.
- The same seed gives the same starting weights, so experiments can be repeated and compared. The seed is chosen once, in `init`, and stored in the model file.
- Small datasets are learned by heart easily. For a fair check, use `evaluate` on pictures the network has not seen.

## Troubleshooting

- **`matplotlib is not installed`**: install it with `pip install matplotlib`. It is only needed for `--plot` and `--plot-out`.
- **The plot window does not open**: the window needs a graphical backend. On Linux, install `python3-tk`; if there is no interactive backend at all, the program prints a warning and suggests `--plot-out loss.png`, which always works.
- **`no image of the size 32x32 found`**: your pictures have another size. Either match the size with `--size WxH`, or add `--resize` to stretch them.
- **`cannot ask 'Save weights to ...?' without a terminal`**: the program needs an answer but has no terminal to ask. Add `--yes` to confirm automatically (this is what you want in scripts and CI).
- **`model file not found`**: `train` never creates a model. Run `init` first to create the model file.

## Learn more

- [DOCS.md](DOCS.md): all commands and options, dataset and model file formats, the math used by the code, tests
