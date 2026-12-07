/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package network;

import java.util.Arrays;
import java.util.Random;

/**
 * The model: a feed-forward fully-connected neural network with any number of layers,
 * {@code input -> [hidden layers: ReLU (+ dropout in training)] -> output layer -> softmax}.
 *
 * <p>This class only knows how to compute things: the forward pass ({@link #forward}) and the
 * backward pass ({@link #backward}) of one sample. How it is trained (minibatches, threads, the
 * optimizer, regularization) lives in the {@code training} package, and saving/loading in {@link ModelIO}.
 *
 * <p>Methods that take buffers as arguments don't change any state of the network, so many
 * threads can use the same network at once, each with its own buffers.
 */
public class Network {
    private final int[] layerSizes;
    private final DenseLayer[] layers;

    /**
     * Creates a network with randomly initialized weights.
     *
     * @param layerSizes input size, hidden layer sizes..., output size, e.g. {784, 256, 128, 10}
     * @param seed       seed of the random weight initialization
     */
    public Network(int[] layerSizes, long seed){
        if(layerSizes.length < 2){
            throw new IllegalArgumentException("Need at least an input and an output size");
        }
        for(int size : layerSizes){
            if(size <= 0) throw new IllegalArgumentException("Layer sizes must be positive: " + Arrays.toString(layerSizes));
        }
        this.layerSizes = layerSizes.clone();
        Random random = new Random(seed);
        this.layers = new DenseLayer[layerSizes.length - 1];
        for(int l = 0; l < layers.length; l++){
            boolean isOutput = (l == layers.length - 1);
            layers[l] = new DenseLayer(layerSizes[l], layerSizes[l + 1], isOutput, random);
        }
    }

    // ===================================== inference =========================================

    /** Runs one input through the network and returns the softmax probabilities of the labels. */
    public double[] forward(double[] input){
        double[][] activations = newActivations();
        double[] probabilities = new double[getOutputSize()];
        forward(input, activations, null, probabilities);
        return probabilities;
    }

    /** The most probable label for the input. */
    public int predict(double[] input){
        double[] probabilities = forward(input);
        int best = 0;
        for(int i = 1; i < probabilities.length; i++){
            if(probabilities[i] > probabilities[best]) best = i;
        }
        return best;
    }

    // ============================ forward and backward pass ==================================

    /**
     * Forward pass of one sample, keeping every layer's activations for the backward pass.
     *
     * @param input         the image
     * @param activations   buffers from {@link #newActivations()}; afterwards {@code activations[0]} is the
     *                      input and {@code activations[l+1]} the output of layer l (the last one holds the logits)
     * @param dropoutMasks  {@code dropoutMasks[l]} for every hidden layer l, or {@code null} for no dropout
     * @param probabilities receives the softmax of the logits
     */
    public void forward(double[] input, double[][] activations, double[][] dropoutMasks, double[] probabilities){
        activations[0] = input;
        for(int l = 0; l < layers.length; l++){
            double[] mask = (dropoutMasks != null && !layers[l].isOutput()) ? dropoutMasks[l] : null;
            layers[l].forward(activations[l], activations[l + 1], mask);
        }
        softmax(activations[layers.length], probabilities);
    }

    /**
     * Backward pass (backpropagation) of the sample from the last {@link #forward} call with the same
     * buffers, for softmax + cross-entropy loss {@code L = -log(probability[label])}.
     *
     * <p>For this pair the gradient w.r.t. the logits is simply {@code probability - target}. Then each
     * layer, from the last to the first, adds its parameter gradients and hands the error of its
     * input to the layer before it.
     *
     * @param label       the correct label of the sample
     * @param scale       weight of this sample's gradient, e.g. 1/batchSize to average over a minibatch
     * @param activations the buffers the last forward() call filled
     * @param dropoutMasks the masks the last forward() call used, or null
     * @param probabilities the probabilities the last forward() call produced
     * @param deltas      error buffers from {@link #newDeltas()}: {@code deltas[l]} gets dLoss/dOutput of layer l
     * @param gradWeights accumulators the gradients are added to, {@code [layer][neuron][input]}
     * @param gradBiases  accumulators for the bias gradients, {@code [layer][neuron]}
     */
    public void backward(double[][] activations, double[][] dropoutMasks, double[] probabilities, int label,
                         double scale, double[][] deltas, double[][][] gradWeights, double[][] gradBiases){
        int last = layers.length - 1;
        for(int k = 0; k < probabilities.length; k++){
            deltas[last][k] = (probabilities[k] - (k == label ? 1.0 : 0.0)) * scale;
        }
        for(int l = last; l >= 0; l--){
            double[] mask = (dropoutMasks != null && !layers[l].isOutput()) ? dropoutMasks[l] : null;
            double[] inputDelta = l > 0 ? deltas[l - 1] : null; // the image's own error isn't needed
            layers[l].backward(activations[l], activations[l + 1], deltas[l], mask, inputDelta,
                    gradWeights[l], gradBiases[l]);
        }
    }

    /**
     * Numerically stable softmax: {@code p_i = exp(z_i) / sum_k exp(z_k)}. Subtracting the largest
     * logit first doesn't change the result but keeps exp() from overflowing.
     */
    public static void softmax(double[] logits, double[] probabilities){
        double maxLogit = Double.NEGATIVE_INFINITY;
        for(double logit : logits) maxLogit = Math.max(maxLogit, logit);
        double totalSum = 0.0;
        for(int i = 0; i < probabilities.length; i++){
            probabilities[i] = Math.exp(logits[i] - maxLogit);
            totalSum += probabilities[i];
        }
        for(int i = 0; i < probabilities.length; i++){
            probabilities[i] /= totalSum;
        }
    }

    // ===================================== buffers ===========================================

    /** Activation buffers for {@link #forward(double[], double[][], double[][], double[])}; slot 0 is set to the input. */
    public double[][] newActivations(){
        double[][] activations = new double[layers.length + 1][];
        for(int l = 0; l < layers.length; l++) activations[l + 1] = new double[layers[l].getOutputSize()];
        return activations;
    }

    /** Error buffers for {@link #backward}, and also the right shape for dropout masks: one array per layer output. */
    public double[][] newDeltas(){
        double[][] deltas = new double[layers.length][];
        for(int l = 0; l < layers.length; l++) deltas[l] = new double[layers[l].getOutputSize()];
        return deltas;
    }

    // ================================ parameter snapshots ====================================

    /** A copy of all weights and biases, e.g. to remember the parameters of the best epoch. */
    public Parameters copyParameters(){
        double[][][] weights = new double[layers.length][][];
        double[][] biases = new double[layers.length][];
        for(int l = 0; l < layers.length; l++){
            double[][] layerWeights = layers[l].getWeights();
            weights[l] = new double[layerWeights.length][];
            for(int i = 0; i < layerWeights.length; i++) weights[l][i] = layerWeights[i].clone();
            biases[l] = layers[l].getBiases().clone();
        }
        return new Parameters(weights, biases);
    }

    /** Puts back weights and biases from {@link #copyParameters()}. */
    public void setParameters(Parameters parameters){
        for(int l = 0; l < layers.length; l++){
            double[][] layerWeights = layers[l].getWeights();
            for(int i = 0; i < layerWeights.length; i++){
                System.arraycopy(parameters.weights[l][i], 0, layerWeights[i], 0, layerWeights[i].length);
            }
            System.arraycopy(parameters.biases[l], 0, layers[l].getBiases(), 0, layers[l].getBiases().length);
        }
    }

    /** All weights and biases of a network, see {@link #copyParameters()}. */
    public static final class Parameters {
        private final double[][][] weights; // [layer][neuron][input]
        private final double[][] biases;    // [layer][neuron]

        private Parameters(double[][][] weights, double[][] biases){
            this.weights = weights;
            this.biases = biases;
        }
    }

    // ===================================== getters ===========================================

    public int[] getLayerSizes(){
        return layerSizes.clone();
    }

    public int getInputSize(){
        return layerSizes[0];
    }

    public int getOutputSize(){
        return layerSizes[layerSizes.length - 1];
    }

    /** The layers themselves (used by the optimizer to update the parameters, and by {@link ModelIO}). */
    public DenseLayer[] getLayers(){
        return layers;
    }
}
