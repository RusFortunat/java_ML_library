# Java ML library
Here I implemented my own simplistic Machine Learning training model from scratch that uses feed-forward fully-connected neural networks. At the moment the code only supports the neural network structure with a single hidden layer. It uses ReLU activation in the hidden layer, a softmax output with cross-entropy loss, He weight initialization and the Adam optimizer with a decaying learning rate. Trained and tested on the MNIST dataset of handwritten numbers, a 784-256-10 network reaches about 98% test accuracy after 15 epochs (~7 s per epoch on a single CPU core).

**Running:** put the four uncompressed MNIST files (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`) into `./data`, or pass their folder as the first argument:

```
mvn compile
java -cp target/classes Main path/to/mnist
```

The trained network parameters are saved to `resources/models/`. A pretrained 784-256-10 model with 98.14% test accuracy is included there: [`resources/models/net_params_size784_256_10_lr0.001_trainEps15.txt`](resources/models/net_params_size784_256_10_lr0.001_trainEps15.txt) (comma-separated weights and biases of both layers, with the layer sizes and accuracy in the header). Parameters and loss plots from the earlier, buggy version of the network (87-89% accuracy) are kept in `resources/old_models/` for reference.

The code was written purely for academic purposes and by the time of writing it I wasn't that much familiar with Java.


**What's next:**

-- Restructure the code to add suport of multi-layered network structures.

-- I need to turn this code into an actual package that could be used by other applications.

