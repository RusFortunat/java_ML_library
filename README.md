# Java ML library
Here I implemented my own simplistic Machine Learning training model from scratch that uses feed-forward fully-connected neural networks with any number of hidden layers. Hidden layers use ReLU activation, the output layer goes through softmax with cross-entropy loss, weights use He initialization and training uses the Adam optimizer with a decaying learning rate. Trained and tested on the MNIST dataset of handwritten numbers:

| Layer sizes | Test accuracy (15 epochs) | Time per epoch (1 CPU core) |
|---|---|---|
| 784-256-10 | 98.14% | ~7s |
| 784-512-256-10 | 98.50% | ~20s |

**Running:** put the four uncompressed MNIST files (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`) into `./data`, or pass their folder as the first argument:

```
mvn compile
java -cp target/classes Main path/to/mnist
```

All the settings (network structure `layerSizes`, learning rate and its decay, batch size, number of epochs, seed, data and output folders) are set at the top of `Main.java`.

**Tests:** `mvn test` runs the unit tests, including a check of the backpropagation gradients against numerical ones and a save/load round trip.

**Models:** the trained network parameters are saved to `resources/models/`. Two pretrained models are included there:
- [`net_params_size784_256_10_lr0.001_trainEps15.txt`](resources/models/net_params_size784_256_10_lr0.001_trainEps15.txt): 98.14% test accuracy
- [`net_params_size784_512_256_10_lr0.001_trainEps15.txt`](resources/models/net_params_size784_512_256_10_lr0.001_trainEps15.txt): 98.50% test accuracy

Each file holds the layer sizes and accuracy in its header, then the comma-separated weights and biases of every layer. Load one with `Network.loadNetworkParameters(file, learningRate, seed)`. Parameters and loss plots from the earlier, buggy (:cry:) version of the network (87-89% accuracy) are kept in `resources/old_models/` for reference.

The code was written purely for academic purposes and by the time of writing it I wasn't that much familiar with Java.


**What's next:**

-- I need to turn this code into an actual package that could be used by other applications.

