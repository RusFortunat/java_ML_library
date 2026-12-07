/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package network;

import java.util.Arrays;
import java.util.Random;

/**
 * One fully-connected layer: {@code output = activation(W * input + b)}.
 *
 * <p>Hidden layers use ReLU (optionally followed by dropout); the output layer is linear,
 * and {@link Network} applies softmax on top of it.
 *
 * <p>The layer holds only its parameters. Everything that belongs to one sample (activations,
 * errors, dropout masks) and the gradients are passed in as arguments, so several threads can
 * run {@link #forward} and {@link #backward} on the same layer at the same time. The parameters
 * are changed only by the optimizer ({@code training.AdamWOptimizer}), between minibatches.
 */
public class DenseLayer {
    private final int inputSize;
    private final int outputSize;
    private final boolean isOutput; // the output layer has no ReLU and no dropout
    private final double[][] weights; // weights[neuron][input]
    private final double[] biases;    // biases[neuron]

    /**
     * Creates a layer with He-initialized weights and zero biases.
     *
     * @param isOutput true for the last layer of the network (linear, no ReLU)
     * @param random   source of randomness for the weight initialization
     */
    public DenseLayer(int inputSize, int outputSize, boolean isOutput, Random random){
        this.inputSize = inputSize;
        this.outputSize = outputSize;
        this.isOutput = isOutput;
        this.weights = new double[outputSize][inputSize];
        this.biases = new double[outputSize];

        // He initialization: gaussian with std = sqrt(2 / fanIn), the standard choice for ReLU networks.
        // It keeps the scale of the activations roughly the same from layer to layer.
        double std = Math.sqrt(2.0 / inputSize);
        for(int i = 0; i < outputSize; i++){
            for(int j = 0; j < inputSize; j++){
                weights[i][j] = random.nextGaussian() * std;
            }
        }
    }

    /**
     * Forward pass of one sample: {@code output = mask * ReLU(W * input + b)} for hidden layers,
     * {@code output = W * input + b} (the logits) for the output layer.
     *
     * @param input       activations of the previous layer (or the image for the first layer)
     * @param output      array of size outputSize that receives this layer's activations
     * @param dropoutMask per-neuron multipliers (0 for a dropped neuron, 1/keepProbability for a kept one),
     *                    or {@code null} for no dropout, which is always the case outside of training
     */
    public void forward(double[] input, double[] output, double[] dropoutMask){
        for(int i = 0; i < outputSize; i++){
            double[] w = weights[i];
            double sum = biases[i];
            for(int j = 0; j < inputSize; j++){
                sum += w[j] * input[j];
            }
            if(!isOutput){
                sum = sum > 0 ? sum : 0; // ReLU
                if(dropoutMask != null) sum *= dropoutMask[i];
            }
            output[i] = sum;
        }
    }

    /**
     * Backward pass (backpropagation) of one sample, called after {@link #forward} with the same
     * arrays. Adds this sample's parameter gradients to {@code gradW}/{@code gradB} and computes
     * the error that is handed on to the previous layer.
     *
     * <p>The chain rule for neuron i: with {@code delta_i = dLoss/dOutput_i}, the error before the
     * activation is {@code delta_i * mask_i * ReLU'(z_i)}; the gradient of weight W_ij is that error
     * times {@code input_j}, and the error of input j collects that error times {@code W_ij} from every neuron.
     *
     * @param input       the same input that was given to forward()
     * @param output      the activations forward() produced
     * @param outputDelta dLoss/dOutput of this layer
     * @param dropoutMask the same mask that was given to forward(), or null
     * @param inputDelta  receives dLoss/dInput; {@code null} for the first layer, where the error of
     *                    the image itself isn't needed (saves a third of the work)
     * @param gradW       accumulator for the weight gradients, same shape as the weights
     * @param gradB       accumulator for the bias gradients
     */
    public void backward(double[] input, double[] output, double[] outputDelta, double[] dropoutMask,
                         double[] inputDelta, double[][] gradW, double[] gradB){
        if(inputDelta != null) Arrays.fill(inputDelta, 0.0);
        for(int i = 0; i < outputSize; i++){
            double delta = outputDelta[i];
            if(!isOutput){
                // ReLU derivative is 0 for inactive neurons; a dropped neuron also has output 0
                if(output[i] <= 0) continue;
                if(dropoutMask != null) delta *= dropoutMask[i];
            }
            double[] w = weights[i];
            double[] grad = gradW[i];
            if(inputDelta != null){
                for(int j = 0; j < inputSize; j++){
                    grad[j] += delta * input[j];
                    inputDelta[j] += delta * w[j];
                }
            }else{
                for(int j = 0; j < inputSize; j++){
                    grad[j] += delta * input[j];
                }
            }
            gradB[i] += delta;
        }
    }

    public int getInputSize(){
        return inputSize;
    }

    public int getOutputSize(){
        return outputSize;
    }

    public boolean isOutput(){
        return isOutput;
    }

    /**
     * The weight matrix itself (not a copy), {@code [neuron][input]}: the optimizer updates it in
     * place, and {@link ModelIO} reads/writes it.
     */
    public double[][] getWeights(){
        return weights;
    }

    /** The bias vector itself (not a copy). */
    public double[] getBiases(){
        return biases;
    }
}
