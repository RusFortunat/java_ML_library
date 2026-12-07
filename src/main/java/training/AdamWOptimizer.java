/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import network.DenseLayer;
import network.Network;

/**
 * The AdamW optimizer, i.e., {@code torch.optim.AdamW} in PyTorch: updates the network's
 * parameters from the minibatch gradients, once per minibatch ({@link #step}).
 *
 * <p><b>Adam</b> keeps, for every parameter, running averages of its gradient (m, "momentum") and
 * of its squared gradient (v). The step is {@code m / sqrt(v)}: it follows the average direction
 * of the recent gradients, and every parameter gets a step of about the same size, however large
 * or small its gradients are.
 *
 * <p><b>W</b> stands for decoupled weight decay: before the Adam step every weight shrinks by
 * {@code learningRate * weightDecay} of its value. That's L2 regularization: it keeps the weights
 * small, which makes the network smoother and less prone to overfitting. Biases are not decayed.
 *
 * <p>The learning rate of every step comes from a {@link LearningRateSchedule}.
 */
public class AdamWOptimizer {
    // the usual defaults from the Adam paper
    static final double BETA1 = 0.9;    // how slowly the gradient average m changes
    static final double BETA2 = 0.999;  // how slowly the squared-gradient average v changes
    private static final double EPSILON = 1e-8; // avoids division by zero

    private final Network network;
    private final double weightDecay;
    private final ParallelRunner runner;
    private final RowRange[] rowRanges; // parts of the weight matrices updated in parallel
    private LearningRateSchedule schedule;
    private long stepCount = 0;
    private double currentLearningRate;
    // Adam state for every parameter, the same shapes as the weights and biases
    private final double[][][] mWeights, vWeights;
    private final double[][] mBiases, vBiases;

    /**
     * @param schedule    learning rate of every step
     * @param weightDecay AdamW weight decay (0 = plain Adam)
     * @param runner      threads to update different rows of the weight matrices in parallel
     */
    public AdamWOptimizer(Network network, LearningRateSchedule schedule, double weightDecay, ParallelRunner runner){
        this.network = network;
        this.weightDecay = weightDecay;
        this.runner = runner;
        this.rowRanges = RowRange.split(network, runner.getNumThreads());
        setSchedule(schedule);
        DenseLayer[] layers = network.getLayers();
        mWeights = new double[layers.length][][];
        vWeights = new double[layers.length][][];
        mBiases = new double[layers.length][];
        vBiases = new double[layers.length][];
        for(int l = 0; l < layers.length; l++){
            mWeights[l] = new double[layers[l].getOutputSize()][layers[l].getInputSize()];
            vWeights[l] = new double[layers[l].getOutputSize()][layers[l].getInputSize()];
            mBiases[l] = new double[layers[l].getOutputSize()];
            vBiases[l] = new double[layers[l].getOutputSize()];
        }
    }

    public void setSchedule(LearningRateSchedule schedule){
        this.schedule = schedule;
        this.currentLearningRate = schedule.learningRate(stepCount);
    }

    /** One optimizer step: updates all parameters of the network using the given minibatch gradients. */
    public void step(Gradients gradients){
        currentLearningRate = schedule.learningRate(stepCount);
        stepCount++;
        // Adam's bias correction: m and v start at 0, so in the first steps they underestimate the
        // gradient statistics; dividing by (1 - beta^t) compensates for that
        double correction1 = 1.0 - Math.pow(BETA1, stepCount);
        double correction2 = 1.0 - Math.pow(BETA2, stepCount);
        double stepSize = currentLearningRate * Math.sqrt(correction2) / correction1;
        double decayFactor = currentLearningRate * weightDecay;

        runner.parallelFor(
            rowRanges.length, 
            r -> updateRows(rowRanges[r], gradients, stepSize, decayFactor)
        );
    }

    // AdamW update of the rows (neurons) of one layer; rows are independent, so different threads can do different rows
    private void updateRows(RowRange range, Gradients gradients, double stepSize, double decayFactor){
        int l = range.layer;
        DenseLayer layer = network.getLayers()[l];
        double[][] weights = layer.getWeights();
        double[] biases = layer.getBiases();
        for(int i = range.from; i < range.to; i++) {
            double[] w = weights[i];
            double[] g = gradients.weights[l][i];
            double[] m = mWeights[l][i];
            double[] v = vWeights[l][i];
            for(int j = 0; j < w.length; j++){
                w[j] -= decayFactor * w[j];                    // decoupled weight decay
                m[j] = BETA1 * m[j] + (1 - BETA1) * g[j];        // running average of the gradient
                v[j] = BETA2 * v[j] + (1 - BETA2) * g[j] * g[j]; // running average of the squared gradient
                w[j] -= stepSize * m[j] / (Math.sqrt(v[j]) + EPSILON);
            }
            // the same Adam update for the bias of neuron i, without weight decay
            double gb = gradients.biases[l][i];
            mBiases[l][i] = BETA1 * mBiases[l][i] + (1 - BETA1) * gb;
            vBiases[l][i] = BETA2 * vBiases[l][i] + (1 - BETA2) * gb * gb;
            biases[i] -= stepSize * mBiases[l][i] / (Math.sqrt(vBiases[l][i]) + EPSILON);
        }
    }

    /** Learning rate of the last step (or of the first one, before training). */
    public double getLearningRate(){
        return currentLearningRate;
    }

    /** Number of steps (minibatches) done so far. */
    public long getStepCount(){
        return stepCount;
    }
}
