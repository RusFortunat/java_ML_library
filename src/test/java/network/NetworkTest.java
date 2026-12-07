/**
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package network;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Random;
import org.junit.jupiter.api.Test;

/** Tests of the model itself: backpropagation, softmax and parameter snapshots. */
class NetworkTest {

    private static double[] randomInput(Random random, int size){
        double[] input = new double[size];
        for(int i = 0; i < size; i++) input[i] = random.nextGaussian();
        return input;
    }

    private static double loss(Network network, double[] input, int label){
        return -Math.log(network.forward(input)[label]);
    }

    /**
     * Compares the backprop gradients of one sample with central finite differences,
     * {@code (L(p + eps) - L(p - eps)) / 2eps}, for every parameter of a network with two hidden layers.
     * If backward() had a bug, the two would disagree.
     */
    @Test
    void backpropGradientsMatchNumericalGradients(){
        Network network = new Network(new int[]{6, 5, 4, 3}, 1);
        double[] input = randomInput(new Random(2), 6);
        int label = 1;

        double[][] activations = network.newActivations();
        double[] probabilities = new double[3];
        DenseLayer[] layers = network.getLayers();
        double[][][] gradWeights = new double[layers.length][][];
        double[][] gradBiases = new double[layers.length][];
        for(int l = 0; l < layers.length; l++){
            gradWeights[l] = new double[layers[l].getOutputSize()][layers[l].getInputSize()];
            gradBiases[l] = new double[layers[l].getOutputSize()];
        }
        network.forward(input, activations, null, probabilities);
        network.backward(activations, null, probabilities, label, 1.0, network.newDeltas(), gradWeights, gradBiases);

        double eps = 1e-6;
        int checked = 0;
        for(int l = 0; l < layers.length; l++){
            double[][] weights = layers[l].getWeights();
            double[] biases = layers[l].getBiases();
            for(int i = 0; i < weights.length; i++){
                for(int j = 0; j < weights[i].length; j++){
                    double original = weights[i][j];
                    weights[i][j] = original + eps;
                    double lossPlus = loss(network, input, label);
                    weights[i][j] = original - eps;
                    double lossMinus = loss(network, input, label);
                    weights[i][j] = original;
                    assertGradientClose((lossPlus - lossMinus) / (2 * eps), gradWeights[l][i][j]);
                    checked++;
                }
                double original = biases[i];
                biases[i] = original + eps;
                double lossPlus = loss(network, input, label);
                biases[i] = original - eps;
                double lossMinus = loss(network, input, label);
                biases[i] = original;
                assertGradientClose((lossPlus - lossMinus) / (2 * eps), gradBiases[l][i]);
                checked++;
            }
        }
        assertEquals(6*5 + 5 + 5*4 + 4 + 4*3 + 3, checked);
    }

    /** The same finite-difference check, with fixed dropout masks on both hidden layers. */
    @Test
    void backpropGradientsMatchNumericalGradientsWithDropout(){
        Network network = new Network(new int[]{6, 8, 7, 3}, 21);
        double[] input = randomInput(new Random(22), 6);
        int label = 2;
        // fixed masks: some neurons dropped (0), the kept ones scaled by 1/keep = 2
        double[][] masks = network.newDeltas();
        Random random = new Random(23);
        for(int l = 0; l < 2; l++){
            for(int i = 0; i < masks[l].length; i++) masks[l][i] = random.nextBoolean() ? 2.0 : 0.0;
        }

        double[][] activations = network.newActivations();
        double[] probabilities = new double[3];
        DenseLayer[] layers = network.getLayers();
        double[][][] gradWeights = new double[layers.length][][];
        double[][] gradBiases = new double[layers.length][];
        for(int l = 0; l < layers.length; l++){
            gradWeights[l] = new double[layers[l].getOutputSize()][layers[l].getInputSize()];
            gradBiases[l] = new double[layers[l].getOutputSize()];
        }
        network.forward(input, activations, masks, probabilities);
        network.backward(activations, masks, probabilities, label, 1.0, network.newDeltas(), gradWeights, gradBiases);

        double eps = 1e-6;
        for(int l = 0; l < layers.length; l++){
            double[][] weights = layers[l].getWeights();
            for(int i = 0; i < weights.length; i++){
                for(int j = 0; j < weights[i].length; j++){
                    double original = weights[i][j];
                    weights[i][j] = original + eps;
                    network.forward(input, activations, masks, probabilities);
                    double lossPlus = -Math.log(probabilities[label]);
                    weights[i][j] = original - eps;
                    network.forward(input, activations, masks, probabilities);
                    double lossMinus = -Math.log(probabilities[label]);
                    weights[i][j] = original;
                    assertGradientClose((lossPlus - lossMinus) / (2 * eps), gradWeights[l][i][j]);
                }
            }
        }
    }

    static void assertGradientClose(double numerical, double analytical){
        double tolerance = 1e-6 * Math.max(1.0, Math.abs(numerical) + Math.abs(analytical));
        assertEquals(numerical, analytical, tolerance);
    }

    @Test
    void outputIsAProbabilityDistribution(){
        Network network = new Network(new int[]{8, 16, 16, 5}, 3);
        double[] input = randomInput(new Random(4), 8);
        for(int i = 0; i < input.length; i++) input[i] *= 1000; // large logits must not overflow softmax
        double[] output = network.forward(input);
        double sum = 0;
        for(double p : output){
            assertTrue(p >= 0 && p <= 1, "probability out of range: " + p);
            sum += p;
        }
        assertEquals(1.0, sum, 1e-9);
        assertEquals(argMax(output), network.predict(input));
    }

    private static int argMax(double[] values){
        int best = 0;
        for(int i = 1; i < values.length; i++) if(values[i] > values[best]) best = i;
        return best;
    }

    @Test
    void copiedParametersCanBePutBack(){
        Network network = new Network(new int[]{5, 4, 3}, 14);
        double[] input = randomInput(new Random(6), 5);
        double[] before = network.forward(input);
        Network.Parameters saved = network.copyParameters();
        network.getLayers()[0].getWeights()[0][0] += 1.0;
        network.getLayers()[1].getBiases()[2] -= 1.0;
        network.setParameters(saved);
        assertArrayEquals(before, network.forward(input), 0.0);
    }

    @Test
    void sameSeedGivesTheSameNetwork(){
        double[] input = randomInput(new Random(8), 7);
        assertArrayEquals(new Network(new int[]{7, 6, 2}, 5).forward(input),
                new Network(new int[]{7, 6, 2}, 5).forward(input), 0.0);
    }

    @Test
    void rejectsInvalidLayerSizes(){
        assertThrows(IllegalArgumentException.class, () -> new Network(new int[]{10}, 0));
        assertThrows(IllegalArgumentException.class, () -> new Network(new int[]{10, 0, 2}, 0));
    }
}
