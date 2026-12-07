/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 */
import java.io.BufferedReader;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.util.Arrays;
import java.util.Random;

// Feed-forward fully-connected network with any number of layers:
// input -> [hidden layers with ReLU] -> output layer -> softmax.
// Trained with cross-entropy loss and the Adam optimizer.
public class Network {
    private double learningRate;
    private final int[] layerSizes;
    private final DenseLayer[] layers;
    private final double[] outputVector; // softmax probabilities of the last forward() call
    private final double[] outputDelta;  // dLoss/dLogits for the current sample
    private final Random random;
    private double predictionAccuracy;
    private long adamStep = 0;
    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;

    // layerSizes: input size, hidden layer sizes..., output size, e.g. 784, 256, 128, 10
    public Network(double learningRate, long seed, int... layerSizes){
        if(layerSizes.length < 2){
            throw new IllegalArgumentException("Need at least an input and an output size");
        }
        for(int size : layerSizes){
            if(size <= 0) throw new IllegalArgumentException("Layer sizes must be positive: " + Arrays.toString(layerSizes));
        }
        this.learningRate = learningRate;
        this.layerSizes = layerSizes.clone();
        this.random = new Random(seed);
        this.layers = new DenseLayer[layerSizes.length - 1];
        for(int l = 0; l < layers.length; l++){
            boolean isOutput = (l == layers.length - 1);
            layers[l] = new DenseLayer(layerSizes[l], layerSizes[l + 1], isOutput, random);
        }
        int outputSize = layerSizes[layerSizes.length - 1];
        this.outputVector = new double[outputSize];
        this.outputDelta = new double[outputSize];
    }

    // runs the input through all layers and applies softmax; returns the probabilities (reused between calls)
    public double[] forward(double[] input){
        double[] activations = input;
        for(DenseLayer layer : layers){
            activations = layer.forward(activations);
        }

        // numerically stable softmax: subtracting the max logit doesn't change the result but prevents overflow
        double maxLogit = Double.NEGATIVE_INFINITY;
        for(double logit : activations) maxLogit = Math.max(maxLogit, logit);
        double totalSum = 0.0;
        for(int i = 0; i < outputVector.length; i++){
            outputVector[i] = Math.exp(activations[i] - maxLogit);
            totalSum += outputVector[i];
        }
        for(int i = 0; i < outputVector.length; i++){
            outputVector[i] /= totalSum;
        }
        return outputVector;
    }

    // Backpropagation for softmax + cross-entropy loss, L = -log(output[label]).
    // For this pair the gradient w.r.t. the logits is simply (output - target); each layer then
    // turns the error it receives into the error of its input, from the last layer back to the first.
    // Must be called right after forward(). Gradients are averaged over the minibatch.
    public void computeGradients(int label, int batchSize){
        double scale = 1.0 / batchSize;
        for(int k = 0; k < outputDelta.length; k++){
            outputDelta[k] = (outputVector[k] - (k == label ? 1.0 : 0.0)) * scale;
        }
        double[] delta = outputDelta;
        for(int l = layers.length - 1; l >= 0; l--){
            delta = layers[l].backward(delta);
        }
    }

    // update all parameters with Adam, i.e., optimizer.step() in PyTorch
    public void backpropagateError(){
        adamStep++;
        double correction1 = 1.0 - Math.pow(BETA1, adamStep);
        double correction2 = 1.0 - Math.pow(BETA2, adamStep);
        double stepSize = learningRate * Math.sqrt(correction2) / correction1;
        for(DenseLayer layer : layers){
            layer.update(stepSize);
        }
    }

    public void clearGradients(){
        for(DenseLayer layer : layers){
            layer.clearGradients();
        }
    }

    // one pass over the whole shuffled training set; returns the average cross-entropy loss
    public double trainEpisode(MNISTImageData trainDataMNIST, int batchSize){
        double[][] trainImages = trainDataMNIST.getImages();
        int[] trainLabels = trainDataMNIST.getLabels();
        int datasetSize = trainImages.length;
        if(datasetSize == 0) throw new IllegalArgumentException("Training dataset is empty");

        // shuffle the dataset (Fisher-Yates) to get different minibatches each training episode
        int[] indices = new int[datasetSize];
        for(int i = 0; i < datasetSize; i++) indices[i] = i;
        for(int i = datasetSize - 1; i > 0; i--){
            int j = random.nextInt(i + 1);
            int tmp = indices[i]; indices[i] = indices[j]; indices[j] = tmp;
        }

        double loss = 0;
        for(int start = 0; start < datasetSize; start += batchSize){
            int currentBatchSize = Math.min(batchSize, datasetSize - start);
            clearGradients();
            for(int b = 0; b < currentBatchSize; b++){
                int imageIndex = indices[start + b];
                int label = trainLabels[imageIndex];
                forward(trainImages[imageIndex]);
                computeGradients(label, currentBatchSize);
                loss -= Math.log(Math.max(outputVector[label], 1e-15));
            }
            backpropagateError();
        }
        return loss / datasetSize;
    }

    // returns the fraction of correctly predicted images
    public double test(MNISTImageData testDataMNIST){
        double[][] testImages = testDataMNIST.getImages();
        int[] testLabels = testDataMNIST.getLabels();

        int correct = 0;
        for(int image = 0; image < testImages.length; image++){
            forward(testImages[image]);
            if(getMaxIndex() == testLabels[image]) correct++;
        }
        predictionAccuracy = 1.0 * correct / testImages.length;
        return predictionAccuracy;
    }

    public int getMaxIndex(){
        int maxIndex = 0;
        for(int i = 1; i < outputVector.length; i++){
            if(outputVector[i] > outputVector[maxIndex]) maxIndex = i;
        }
        return maxIndex;
    }

    public double getLearningRate(){
        return learningRate;
    }

    public void setLearningRate(double learningRate){
        this.learningRate = learningRate;
    }

    public int[] getLayerSizes(){
        return layerSizes.clone();
    }

    // package-private, used by the unit tests
    DenseLayer[] getLayers(){
        return layers;
    }

    // Saves the network to a text file:
    //   Layer sizes: 784,256,10
    //   Prediction accuracy: 0.98
    //   then for every layer a "Layer N weights:" line followed by the comma-separated weights
    //   (row by row, one row per neuron), and a "Layer N biases:" line followed by the biases.
    public void saveNetworkParameters(String filename) throws IOException{
        try(FileWriter file = new FileWriter(filename)){
            file.write("Layer sizes: " + joinSizes(layerSizes) + "\n");
            file.write("Prediction accuracy: " + predictionAccuracy + "\n");
            for(int l = 0; l < layers.length; l++){
                file.write("\nLayer " + (l + 1) + " weights:\n");
                StringBuilder line = new StringBuilder();
                for(double[] row : layers[l].weights){
                    for(double w : row) line.append(w).append(',');
                }
                file.write(line.append('\n').toString());

                file.write("Layer " + (l + 1) + " biases:\n");
                line.setLength(0);
                for(double b : layers[l].biases) line.append(b).append(',');
                file.write(line.append('\n').toString());
            }
        }
    }

    // Rebuilds a network from a file written by saveNetworkParameters().
    public static Network loadNetworkParameters(String filename, double learningRate, long seed) throws IOException{
        try(BufferedReader reader = new BufferedReader(new FileReader(filename))){
            String header = reader.readLine();
            if(header == null || !header.startsWith("Layer sizes: ")){
                throw new IOException(filename + " doesn't start with a 'Layer sizes:' line");
            }
            int[] sizes = Arrays.stream(header.substring("Layer sizes: ".length()).split(","))
                    .map(String::trim).mapToInt(Integer::parseInt).toArray();
            Network network = new Network(learningRate, seed, sizes);

            for(int l = 0; l < network.layers.length; l++){
                DenseLayer layer = network.layers[l];
                double[] weights = readValues(reader, "Layer " + (l + 1) + " weights:",
                        layer.getOutputSize() * layer.getInputSize(), filename);
                for(int i = 0; i < layer.getOutputSize(); i++){
                    System.arraycopy(weights, i * layer.getInputSize(), layer.weights[i], 0, layer.getInputSize());
                }
                double[] biases = readValues(reader, "Layer " + (l + 1) + " biases:", layer.getOutputSize(), filename);
                System.arraycopy(biases, 0, layer.biases, 0, biases.length);
            }
            return network;
        }
    }

    // skips to the line with the given title and parses the comma-separated values on the line after it
    private static double[] readValues(BufferedReader reader, String title, int expectedCount, String filename) throws IOException{
        String line;
        while((line = reader.readLine()) != null && !line.trim().equals(title)) { }
        String values = (line == null) ? null : reader.readLine();
        if(values == null) throw new IOException(filename + ": missing '" + title + "'");
        String[] tokens = values.split(",");
        if(tokens.length != expectedCount){
            throw new IOException(filename + ": '" + title + "' has " + tokens.length + " values, expected " + expectedCount);
        }
        double[] result = new double[expectedCount];
        for(int i = 0; i < expectedCount; i++) result[i] = Double.parseDouble(tokens[i]);
        return result;
    }

    private static String joinSizes(int[] sizes){
        StringBuilder sb = new StringBuilder();
        for(int i = 0; i < sizes.length; i++){
            if(i > 0) sb.append(',');
            sb.append(sizes[i]);
        }
        return sb.toString();
    }
}
