# plainnn

A tiny neural network written with plain math, for learning.

There are no machine-learning frameworks here. The forward pass, backpropagation, losses and weight initialization are written by hand on top of [NumPy](https://numpy.org/), so you can read the code next to the formulas and see what a neural network actually does.

It solves one kind of task: **classification** (for example, "which digit is on this picture?" or "is the XOR result true or false?").

## What you can do

- Create a network with your own number of hidden layers and neurons
- Train it on a folder of images or on a small CSV table
- Watch the loss go down (in a separate window or saved as a picture)
- Save the trained network and load it later
- Check how good it is (accuracy and confusion matrix)
- Feed it one image or one vector and see what it answers
- Try different activations (`sigmoid`, `tanh`, `relu`) and the two output types (`sigmoid` + MSE, `softmax` + cross-entropy) and compare the results

## Install

You need Python 3.9 or newer.

```
pip install -r requirements.txt
pip install matplotlib        # optional, only if you want loss plots
```

## Try it in 2 minutes: XOR

The repository contains `dataset_example.csv` with the XOR problem. Run the interactive menu and follow the questions (press Enter to accept defaults):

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

Training can be repeated: run `train` again on the same file to continue from where you stopped. If you answer `n` to the save question, nothing changes.

Add `--plot` to `train` to see the loss curve in a window, or `--plot-out loss.png` to save it.

## Try it on your own images

Put your pictures into a folder. By default the file name is the answer: `3.png` means "this is a 3". Use `--label-from folder` if you sort pictures into folders named after the answer.

```
python cli.py init path/to/images --model digits.npz --size 32x32 --invert --hidden 20 20
python cli.py train path/to/images --model digits.npz --epochs 200 --batch-size 4 --plot
python cli.py run --image my_digit.png --model digits.npz --show-all
```

Images are converted to grayscale and must have the chosen size (`--resize` stretches them instead of skipping them). Use `--invert` for dark drawings on a light background.

## Good to know

- Your data is never stored in this repository. You pass the path to it.
- Everything about a network (layers, activations, class names, image size) is stored in the model file, so you do not have to repeat it.
- The same seed gives the same result, so experiments can be repeated and compared.
- Small datasets are learned by heart easily. For a fair check, use `evaluate` on pictures the network has not seen.

## Learn more

- [DOCS.md](DOCS.md): all commands and options, dataset and model file formats, the math used by the code, tests
