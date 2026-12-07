/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import data.Augmentation;
import java.util.Random;
import network.Network;

/**
 * Everything one thread needs to push training samples through the network: activation and
 * error buffers for every layer, dropout masks, a buffer for the augmented image, its own
 * gradient accumulators and its own random generator.
 *
 * <p>{@link Trainer} gives each thread one Worker and a part of every minibatch. Because each
 * Worker only writes to its own buffers (the network's parameters are only read), threads never
 * get in each other's way.
 */
class Worker {
    private final Network network;
    private final double dropoutRate;
    private final Random random;            // for dropout masks and augmentation
    final Gradients gradients;              // gradients of the samples this worker processed
    double loss;                            // summed cross-entropy loss of those samples

    private final double[][] activations;   // filled by the forward pass, read by the backward pass
    private final double[][] deltas;        // errors of every layer's output in the backward pass
    private final double[][] dropoutMasks;  // which hidden neurons are dropped for the current sample
    private final double[] probabilities;   // softmax output for the current sample
    private final double[] augmentedInput;  // buffer for the shifted/rotated image

    /**
     * @param dropoutRate fraction of hidden neurons to drop in training (0 = no dropout)
     * @param random      this worker's random generator (seeded by Trainer, for reproducibility)
     */
    Worker(Network network, double dropoutRate, Random random){
        this.network = network;
        this.dropoutRate = dropoutRate;
        this.random = random;
        this.gradients = new Gradients(network);
        this.activations = network.newActivations();
        this.deltas = network.newDeltas();
        this.dropoutMasks = network.newDeltas(); // same shape: one value per neuron of every layer
        this.probabilities = new double[network.getOutputSize()];
        this.augmentedInput = new double[network.getInputSize()];
    }

    /**
     * Clears this worker's gradients and loss, then runs forward + backward on the samples
     * {@code indices[from..to-1]}, adding up their gradients and loss.
     *
     * @param scale        weight of every sample's gradient, 1/batchSize to average over the minibatch
     * @param augmentation random image transformations, or null for none
     * @param training     if false, dropout and augmentation are switched off
     *                     (e.g. for checking gradients against numerical ones)
     */
    void processSamples(double[][] images, int[] labels, int[] indices, int from, int to,
                        double scale, Augmentation augmentation, boolean training){
        gradients.clear();
        loss = 0;
        boolean useDropout = training && dropoutRate > 0;
        for(int i = from; i < to; i++){
            int index = indices[i];
            double[] input = images[index];
            if(training && augmentation != null){
                augmentation.randomTransform(input, augmentedInput, random);
                input = augmentedInput;
            }
            if(useDropout) fillDropoutMasks();
            double[][] masks = useDropout ? dropoutMasks : null;

            network.forward(input, activations, masks, probabilities);
            loss -= Math.log(Math.max(probabilities[labels[index]], 1e-15));
            network.backward(activations, masks, probabilities, labels[index], scale,
                    deltas, gradients.weights, gradients.biases);
        }
    }

    /**
     * Inverted dropout: every hidden neuron is kept with probability {@code keep = 1 - dropoutRate}
     * and then multiplied by {@code 1/keep}, or dropped (multiplied by 0). The scaling keeps the
     * expected activation the same as without dropout, so nothing has to change at test time.
     * Dropping random neurons forces the network not to rely on any single one, which reduces overfitting.
     */
    void fillDropoutMasks(){
        double keep = 1.0 - dropoutRate;
        for(int l = 0; l < dropoutMasks.length - 1; l++){ // the last layer (output) never gets dropout
            double[] mask = dropoutMasks[l];
            for(int i = 0; i < mask.length; i++){
                mask[i] = random.nextDouble() < keep ? 1.0 / keep : 0.0;
            }
        }
    }

    // for tests
    double[][] getDropoutMasks(){
        return dropoutMasks;
    }
}
