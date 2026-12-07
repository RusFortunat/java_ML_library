/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 */
import java.io.FileWriter;
import java.io.IOException;
import java.util.Arrays;
import java.util.Random;

// Fully-connected network: input -> hidden (ReLU) -> output (softmax), trained with
// cross-entropy loss and the Adam optimizer. At the moment just 1 hidden layer.
public class Network {
    private double learningRate;
    private final int inputSize;
    private final int hiddenSize;
    private final int outputSize;
    private double predictionAccuracy;
    private final double[] hiddenVector; // hidden activations after ReLU
    private final double[] outputVector; // softmax probabilities
    private final double[] outputDelta;  // dLoss/dLogits for the current sample
    private final double[] hiddenDelta;  // dLoss/dHidden for the current sample
    private final Random random;
    // NN params
    private final double[][] firstLayerWeights;
    private final double[] firstLayerBiases;
    private final double[][] secondLayerWeights;
    private final double[] secondLayerBiases;
    // gradients, averaged over a minibatch
    private final double[][] GRADfirstLayerWeights;
    private final double[] GRADfirstLayerBiases;
    private final double[][] GRADsecondLayerWeights;
    private final double[] GRADsecondLayerBiases;
    // Adam optimizer state: first (m) and second (v) moment estimates of the gradients
    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;
    private static final double EPSILON = 1e-8;
    private long adamStep = 0;
    private final double[][] mW1, vW1, mW2, vW2;
    private final double[] mB1, vB1, mB2, vB2;

    public Network(double learningRate, int inputSize, int hiddenSize, int outputSize){
        this(learningRate, inputSize, hiddenSize, outputSize, System.nanoTime());
    }

    // initialize a fully-connected neural network with random weights and zero biases
    public Network(double learningRate, int inputSize, int hiddenSize, int outputSize, long seed){
        this.learningRate = learningRate;
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;
        this.random = new Random(seed);
        this.hiddenVector = new double[hiddenSize];
        this.outputVector = new double[outputSize];
        this.outputDelta = new double[outputSize];
        this.hiddenDelta = new double[hiddenSize];
        this.firstLayerWeights = new double[hiddenSize][inputSize];
        this.firstLayerBiases = new double[hiddenSize];
        this.secondLayerWeights = new double[outputSize][hiddenSize];
        this.secondLayerBiases = new double[outputSize];
        this.GRADfirstLayerWeights = new double[hiddenSize][inputSize];
        this.GRADfirstLayerBiases = new double[hiddenSize];
        this.GRADsecondLayerWeights = new double[outputSize][hiddenSize];
        this.GRADsecondLayerBiases = new double[outputSize];
        this.mW1 = new double[hiddenSize][inputSize];
        this.vW1 = new double[hiddenSize][inputSize];
        this.mB1 = new double[hiddenSize];
        this.vB1 = new double[hiddenSize];
        this.mW2 = new double[outputSize][hiddenSize];
        this.vW2 = new double[outputSize][hiddenSize];
        this.mB2 = new double[outputSize];
        this.vB2 = new double[outputSize];

        // He initialization: gaussian with std = sqrt(2 / fanIn), the standard choice for ReLU layers.
        // It keeps the scale of the activations roughly the same from layer to layer.
        double stdW1 = Math.sqrt(2.0 / inputSize);
        for(int i = 0; i < hiddenSize; i++){
            for(int j = 0; j < inputSize; j++) {
                firstLayerWeights[i][j] = random.nextGaussian() * stdW1;
            }
        }
        double stdW2 = Math.sqrt(2.0 / hiddenSize);
        for(int i = 0; i < outputSize; i++){
            for(int j = 0; j < hiddenSize; j++) {
                secondLayerWeights[i][j] = random.nextGaussian() * stdW2;
            }
        }
    }

    // feed-forward propagation:
    // 1. hidden = ReLU(W1 * input + b1)  -- ReLU acts on the whole weighted sum, the bias is added once
    // 2. logits = W2 * hidden + b2       -- no activation on the last layer
    // 3. output = softmax(logits)        -- probability distribution over the labels
    public void forward(double[] input){
        for(int i = 0; i < hiddenSize; i++){
            double[] weights = firstLayerWeights[i];
            double sum = firstLayerBiases[i];
            for(int j = 0; j < inputSize; j++){
                sum += weights[j] * input[j];
            }
            hiddenVector[i] = sum > 0 ? sum : 0; // ReLU
        }

        double maxLogit = Double.NEGATIVE_INFINITY;
        for(int i = 0; i < outputSize; i++){
            double[] weights = secondLayerWeights[i];
            double sum = secondLayerBiases[i];
            for(int j = 0; j < hiddenSize; j++){
                sum += weights[j] * hiddenVector[j];
            }
            outputVector[i] = sum;
            if(sum > maxLogit) maxLogit = sum;
        }

        // numerically stable softmax: subtracting the max logit doesn't change the result but prevents overflow
        double totalSum = 0.0;
        for(int i = 0; i < outputSize; i++){
            outputVector[i] = Math.exp(outputVector[i] - maxLogit);
            totalSum += outputVector[i];
        }
        for(int i = 0; i < outputSize; i++){
            outputVector[i] /= totalSum;
        }
    }

    // Backpropagation for softmax + cross-entropy loss, L = -log(output[label]).
    // For this pair the gradient w.r.t. the logits is simply (output - target).
    // Must be called right after forward(inputVector). Gradients are averaged over the minibatch.
    public void computeGradients(double[] inputVector, int label, int batchSize){
        double scale = 1.0 / batchSize;
        for(int k = 0; k < outputSize; k++){
            outputDelta[k] = (outputVector[k] - (k == label ? 1.0 : 0.0)) * scale;
        }

        // Second (final) layer W2 & B2 gradients; also propagate the error back to the hidden layer
        Arrays.fill(hiddenDelta, 0.0);
        for(int k = 0; k < outputSize; k++){
            double delta = outputDelta[k];
            double[] grad = GRADsecondLayerWeights[k];
            double[] weights = secondLayerWeights[k];
            for(int j = 0; j < hiddenSize; j++){
                grad[j] += delta * hiddenVector[j];
                hiddenDelta[j] += delta * weights[j];
            }
            GRADsecondLayerBiases[k] += delta;
        }

        // First (starting) layer W1 & B1 gradients
        for(int i = 0; i < hiddenSize; i++){
            if(hiddenVector[i] <= 0) continue; // ReLU derivative is 0 here
            double delta = hiddenDelta[i];
            double[] grad = GRADfirstLayerWeights[i];
            for(int j = 0; j < inputSize; j++){
                grad[j] += delta * inputVector[j];
            }
            GRADfirstLayerBiases[i] += delta;
        }
    }

    // update neural network parameters with Adam, i.e., optimizer.step() in PyTorch
    public void backpropagateError(){
        adamStep++;
        double correction1 = 1.0 - Math.pow(BETA1, adamStep);
        double correction2 = 1.0 - Math.pow(BETA2, adamStep);
        double stepSize = learningRate * Math.sqrt(correction2) / correction1;

        for(int i = 0; i < hiddenSize; i++){
            adamUpdate(firstLayerWeights[i], GRADfirstLayerWeights[i], mW1[i], vW1[i], stepSize);
        }
        adamUpdate(firstLayerBiases, GRADfirstLayerBiases, mB1, vB1, stepSize);
        for(int i = 0; i < outputSize; i++){
            adamUpdate(secondLayerWeights[i], GRADsecondLayerWeights[i], mW2[i], vW2[i], stepSize);
        }
        adamUpdate(secondLayerBiases, GRADsecondLayerBiases, mB2, vB2, stepSize);
    }

    private static void adamUpdate(double[] params, double[] grads, double[] m, double[] v, double stepSize){
        for(int j = 0; j < params.length; j++){
            double g = grads[j];
            m[j] = BETA1 * m[j] + (1 - BETA1) * g;
            v[j] = BETA2 * v[j] + (1 - BETA2) * g * g;
            params[j] -= stepSize * m[j] / (Math.sqrt(v[j]) + EPSILON);
        }
    }

    public void train(MNISTImageData trainDataMNIST, int trainingEpisodes, int batchSize){
        for(int episode = 0; episode < trainingEpisodes; episode++){
            double loss = trainEpisode(trainDataMNIST, batchSize);
            System.out.printf("Episode: %d, loss = %.5f%n", episode + 1, loss);
        }
        System.out.println("The training of neural network is done.");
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
                computeGradients(trainImages[imageIndex], label, currentBatchSize);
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
        double maxValue = outputVector[0];
        for(int i = 1; i < outputVector.length; i++){
            if(outputVector[i] > maxValue){
                maxValue = outputVector[i];
                maxIndex = i;
            }
        }
        return maxIndex;
    }

    public void clearGradients(){
        for(double[] row : GRADfirstLayerWeights) Arrays.fill(row, 0.0);
        Arrays.fill(GRADfirstLayerBiases, 0.0);
        for(double[] row : GRADsecondLayerWeights) Arrays.fill(row, 0.0);
        Arrays.fill(GRADsecondLayerBiases, 0.0);
    }

    public double getLearningRate(){
        return learningRate;
    }

    public void setLearningRate(double learningRate){
        this.learningRate = learningRate;
    }

    // save network parameters to a file, in a comma-separated fashion
    public void saveNetworkParameters(String filename) throws IOException{
        try(FileWriter file = new FileWriter(filename)){
            // metadata
            file.write("Input layer size: " + inputSize
                    + "; Hidden layer size: " + hiddenSize + "; Output layer size: " + outputSize + "\n");
            file.write("Prediction accuracy: " + predictionAccuracy + "\n\n");

            file.write("First layer weights:\n");
            for(int i = 0; i < hiddenSize; i++){
                for(int j = 0; j < inputSize; j++) {
                    file.write(firstLayerWeights[i][j] + ",");
                }
            }
            file.write("\n\n");

            file.write("First layer biases:\n");
            for(int i = 0; i < hiddenSize; i++){
                file.write(firstLayerBiases[i] + ",");
            }
            file.write("\n\n");

            file.write("Second layer weights:\n");
            for(int i = 0; i < outputSize; i++){
                for(int j = 0; j < hiddenSize; j++) {
                    file.write(secondLayerWeights[i][j] + ",");
                }
            }
            file.write("\n\n");

            file.write("Second layer biases:\n");
            for(int i = 0; i < outputSize; i++){
                file.write(secondLayerBiases[i] + ",");
            }
            file.write("\n");
        }
    }
}
