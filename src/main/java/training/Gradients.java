/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import java.util.Arrays;
import network.DenseLayer;
import network.Network;

/**
 * Gradients of the loss w.r.t. all parameters of a network: one array of the same shape as
 * every weight matrix and bias vector.
 *
 * <p>Each {@link Worker} has one to accumulate the gradients of its samples; {@link Trainer} has
 * one more where it sums up the workers' gradients, which {@link AdamWOptimizer} then uses.
 */
public class Gradients {
    final double[][][] weights; // [layer][neuron][input]
    final double[][] biases;    // [layer][neuron]

    public Gradients(Network network){
        DenseLayer[] layers = network.getLayers();
        weights = new double[layers.length][][];
        biases = new double[layers.length][];
        for(int l = 0; l < layers.length; l++){
            weights[l] = new double[layers[l].getOutputSize()][layers[l].getInputSize()];
            biases[l] = new double[layers[l].getOutputSize()];
        }
    }

    /** Sets all gradients to zero, before a new minibatch. */
    public void clear(){
        for(int l = 0; l < weights.length; l++){
            for(double[] row : weights[l]) Arrays.fill(row, 0.0);
            Arrays.fill(biases[l], 0.0);
        }
    }

    /**
     * Sets rows {@code range.from..range.to-1} of one layer to the sum of the same rows of {@code parts}.
     * Parts are always added in the same order, so the result doesn't depend on thread timing.
     */
    void setToSum(Gradients[] parts, RowRange range){
        int l = range.layer;
        for(int row = range.from; row < range.to; row++){
            double[] sum = weights[l][row];
            System.arraycopy(parts[0].weights[l][row], 0, sum, 0, sum.length);
            double biasSum = parts[0].biases[l][row];
            for(int p = 1; p < parts.length; p++){
                double[] part = parts[p].weights[l][row];
                for(int j = 0; j < sum.length; j++) sum[j] += part[j];
                biasSum += parts[p].biases[l][row];
            }
            biases[l][row] = biasSum;
        }
    }

    /** Gradient of weight {@code [layer][neuron][input]} (for tests and debugging). */
    public double weight(int layer, int neuron, int input){
        return weights[layer][neuron][input];
    }

    /** Gradient of bias {@code [layer][neuron]} (for tests and debugging). */
    public double bias(int layer, int neuron){
        return biases[layer][neuron];
    }
}
