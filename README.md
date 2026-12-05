<h1 align="center">🧠 plainnn</h1>

<p align="center">
  <b>A tiny neural network written with plain math, for learning.</b><br>
  No ML frameworks. Just Python and <a href="https://numpy.org/">NumPy</a>, so you can read the code next to the formulas.
</p>

<p align="center">
  <a href="#-try-it-in-2-minutes-xor">Quick start</a> ·
  <a href="#-what-you-can-do">Features</a> ·
  <a href="#-commands-at-a-glance">Commands</a> ·
  <a href="#-your-own-data">Your own data</a> ·
  <a href="#-experiments-to-try">Experiments</a> ·
  <a href="#-troubleshooting">Troubleshooting</a>
</p>

---

## 👋 What is this?

`plainnn` is a small neural network that learns to **classify** things: *"which digit is on this picture?"*, *"is the XOR result true or false?"*, *"is this point on the left or on the right?"*.

Everything is written by hand: the forward pass, backpropagation, the loss functions and the weight initialization. There is no hidden magic, so it is a good playground if you want to understand how neural networks really work.

You do not need to write any code. Everything is done from the terminal, or from a simple numbered menu.

## ✨ What you can do

| | |
|---|---|
| 🏗️ **Build** | Create a network with your own number of hidden layers and neurons |
| 🎓 **Train** | Learn from a folder of images or from a small CSV table |
| 📉 **Watch** | See the loss go down in a window or save the curve as a picture |
| 💾 **Save and continue** | Weights are saved together with all settings; train again any time to continue |
| ✅ **Check** | Measure accuracy and see a confusion matrix |
| 🔮 **Ask** | Give the network one image or one vector and see its answer |
| 🧪 **Compare** | Switch activations (`sigmoid`, `tanh`, `relu`) and outputs (`sigmoid` + MSE, `softmax` + cross-entropy) and see the difference |
| 🎲 **Repeat** | A saved seed makes every experiment repeatable |
| 🧭 **Menu** | Do all of this from an interactive menu, without typing paths over and over |

## 📦 Install

You need **Python 3.9 or newer**.

```
pip install -r requirements.txt
pip install matplotlib        # optional: only needed for loss plots
```

## 🚀 Try it in 2 minutes: XOR

The repository contains `dataset_example.csv` with the classic XOR problem. It is tiny, so the network learns it in seconds.

**The easiest way: the interactive menu.** Press Enter to accept the suggested defaults.

```
python cli.py
```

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

**Or use commands:**

```
python cli.py init --model xor.npz --hidden 4 --seed 42
python cli.py train dataset_example.csv --model xor.npz --lr 0.5 --epochs 5000 --log-every 1000
python cli.py evaluate dataset_example.csv --model xor.npz --confusion
python cli.py run --vector "0,1" --model xor.npz --show-all
python cli.py info --model xor.npz
```

| Step | What happens |
|---|---|
| `init` | Creates a model file with random starting weights and remembers your settings |
| `train` | Trains the network, shows the result and asks whether to save the new weights |
| `evaluate` | Measures accuracy on a dataset |
| `run` | Gives the network one input and prints its answer |
| `info` | Shows the settings stored in a model file |

Here is what training looks like:

```
Before training: loss 0.2543 | accuracy 50.0% (2/4)

Epoch 1000/5000 | mean loss 0.2488
Epoch 2000/5000 | mean loss 0.0912
Epoch 3000/5000 | mean loss 0.0138
...
Result (loss and accuracy measured on the whole dataset with fixed weights)
  Loss:            0.2543 -> 0.0045
  Accuracy:        50.0% (2/4) -> 100.0% (4/4)
  Trained epochs:  0 -> 5000

Save weights to xor.npz? (Y/n)
```

> [!TIP]
> Not happy with the result? Answer `n` and nothing changes. Want to learn more? Run `train` again on the same file and it continues from where you stopped.

## 🧰 Commands at a glance

### `init`: create a model

```
python cli.py init --model my.npz --hidden 20 20 --activation tanh --output softmax --seed 7
```

The dataset is only used to find out how many inputs the network needs and which classes exist. Both numbers are printed, so you can check them. If you do not name a dataset, the XOR example is used.

### `train`: teach the model

```
python cli.py train data.csv --model my.npz --epochs 200 --batch-size 4 --lr 0.1 --plot-out loss.png
```

- `--epochs`: how many times the network sees the whole dataset
- `--batch-size`: `1` updates after every example (online SGD), a bigger number averages several examples
- `--lr`: learning rate (step size)
- `--plot`: show the loss curve in a separate window, `--plot-out FILE`: save it as a picture
- `--no-shuffle`: keep the original order of examples

After training you see the result and decide whether to save it.

### `evaluate`: how good is it?

```
python cli.py evaluate test_data.csv --model my.npz --confusion
```

Prints accuracy and, with `--confusion`, a table of what was mixed up with what. Rows are the true classes, columns are the network's answers:

```
true\pred   cat  dog  bird
cat           9    1     0
dog           2    7     1
bird          0    0    10
```

### `run`: ask the network

```
python cli.py run --vector "0.3,0.9" --model my.npz
python cli.py run --image my_digit.png --model digits.npz --show-all
```

By default you get the winning class and its value (for example `3  0.912`). With `--show-all` you see every class.

### `info`: look inside a model file

```
python cli.py info --model my.npz
```

Shows the layers, activations, class names, image settings, seed and how many epochs the model has been trained.

## 🗂️ Your own data

Your data is never stored in this repository. You just pass its path, and the program detects the type: a folder means **images**, a `.csv` file means **a table**.

### 🖼️ Images

Put your pictures into a folder (subfolders are fine). By default **the file name is the answer**: `3.png` means "this is a 3".

```
python cli.py init path/to/images --model digits.npz --size 32x32 --invert --hidden 20 20
python cli.py train path/to/images --model digits.npz --epochs 200 --batch-size 4 --plot
python cli.py run --image my_digit.png --model digits.npz --show-all
```

- Pictures are converted to grayscale (transparent areas count as white).
- Only pictures of the chosen `--size` are used (default `32x32`). `--resize` stretches other pictures to that size instead of skipping them.
- `--invert` is for dark drawings on a light background.
- Prefer folders named after the answer? Use `--label-from folder`, so `cats/001.png` is a "cats" example.

The size and invert settings are stored in the model, so `run` prepares your picture in exactly the same way as during training.

### 📋 CSV tables

The first row is a header. All columns except the last are numbers, and the **last column is the class**:

```csv
x,y,label
0.1,0.2,left
0.2,0.1,left
0.9,0.8,right
0.8,0.9,right
0.5,0.9,up
```

The list of classes is built automatically and saved in the model.

## 🧪 Experiments to try

Because every model stores its seed and settings, it is easy to compare ideas fairly. Create several models from the same seed and change one thing at a time:

```
python cli.py init --model sig.npz  --hidden 8 --activation sigmoid --seed 1
python cli.py init --model tanh.npz --hidden 8 --activation tanh    --seed 1
python cli.py init --model relu.npz --hidden 8 --activation relu    --seed 1

python cli.py init --model soft.npz --hidden 8 --output softmax     --seed 1
```

Then train each with `train` and compare the loss curves and the final accuracy. Things to explore:

- **Activations:** `sigmoid`, `tanh` or `relu` in hidden layers. Some need a different `--lr`.
- **Output type:** `sigmoid` + MSE loss, or `softmax` + cross-entropy loss. These two always come as a fixed pair, and the program tells you which one is in use.
- **Batch size:** `1` (online SGD), something in between, or the whole dataset.
- **Network size:** try `--hidden 2`, `--hidden 4`, `--hidden 20 20`.
- **Weight initialization:** `--init xavier`, `--init he` or the default `auto`.

## 💡 Good to know

- 🎲 **Repeatable.** The seed is stored in the model, so the same model, data and options give the same result.
- 🛟 **Safe.** `train` never overwrites weights without asking, and `init` asks before replacing an existing file.
- 🧠 **Small data memorizes easily.** For an honest check, use `evaluate` on examples the network has not seen during training.
- 🤖 **Scripts and CI.** Everything can be given as arguments. Add `--yes` to skip confirmations and `--no-input` to disable questions.

## 🩺 Troubleshooting

- **"matplotlib is not installed"**: run `pip install matplotlib` (only needed for `--plot` and `--plot-out`).
- **The plot window does not open on Linux**: you may need the Tk package (for example `sudo apt install python3-tk`). `--plot-out loss.png` works without any window.
- **"No images found" or images are skipped**: check that the pictures have the size given by `--size`, or add `--resize`.
- **Accuracy stays low**: train for more epochs, try another `--lr`, or change the activation or the number of neurons.

## 📚 Learn more

Full details (every option, file formats, the math used by the code, tests and conventions) are in **[DOCS.md](DOCS.md)**.
