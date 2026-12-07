# Java ML library
Here I implemented my own simplistic Machine Learning training model from scratch that uses feed-forward fully-connected neural networks with any number of hidden layers. Hidden layers use ReLU activation, the output layer goes through softmax with cross-entropy loss, and weights use He initialization. Training uses minibatches split over several CPU threads, the AdamW optimizer with a warmup + cosine learning-rate schedule, dropout, data augmentation (random shifts and rotations of the training images) and early stopping on a validation set. Trained and tested on the MNIST dataset of handwritten numbers:

| Layer sizes | Training | Test accuracy |
|---|---|---|
| 784-256-10 | 15 epochs, Adam, no regularization (~7s/epoch, 1 thread) | 98.14% |
| 784-512-256-10 | 15 epochs, Adam, no regularization (~20s/epoch, 1 thread) | 98.50% |
| 784-512-256-10 | dropout 0.2, weight decay 0.01, ±2px shifts, ±10° rotations, best of 35 epochs (~5s/epoch, 8 threads) | **99.15%** |

**Running:** put the four uncompressed MNIST files (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`) into `./data`, or pass their folder as the first argument:

```
mvn compile
java -cp target/classes Main path/to/mnist
```

All the settings (data folders, validation split, network structure, learning rate schedule, batch size, number of epochs, regularization, threads, seed) are set at the top of `Main.java`, in a `NetworkConfig`.

**Code structure** (`src/main/java`):
- `data/`: `MNISTImageData` reads the MNIST files; `Augmentation` makes randomly shifted/rotated copies of training images.
- `network/`: the model. `Network` (forward and backward pass), `DenseLayer` (one fully-connected layer), `ModelIO` (saving/loading).
- `training/`: `Trainer` (training loop, validation, early stopping), `NetworkConfig` (all settings), `AdamWOptimizer`, `LearningRateSchedule`, and the multi-threading helpers `Worker`, `Gradients`, `ParallelRunner`, `RowRange`.
- `Main.java`: the configuration and the run.

**Tests:** `mvn test` runs the unit tests, including checks of the backpropagation gradients (with and without dropout, single sample and multi-threaded minibatches) against numerical ones, reproducibility of training, and a save/load round trip.

**Models:** the trained network parameters are saved to `resources/models/`. The best pretrained model is included there: [`net_params_size784_512_256_10_lr0.001_trainEps40_augmented.txt`](resources/models/net_params_size784_512_256_10_lr0.001_trainEps40_augmented.txt) (784-512-256-10, 99.15% test accuracy).

The file holds the layer sizes and accuracy in its header, then the comma-separated weights and biases of every layer. Load it with `network.ModelIO.load(file)`. Parameters and loss plots from the earlier, buggy (:cry:) version of the network (87-89% accuracy) are kept in `resources/old_models/` for reference.

The code was written purely for academic purposes and by the time of writing it I wasn't that much familiar with Java.


**What's next:**

-- I need to turn this code into an actual package that could be used by other applications.

