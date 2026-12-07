/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import java.util.Arrays;

/**
 * All settings of the network and of its training, in one place.
 *
 * <p>Main creates one, sets every field, and hands it to {@link Trainer}. The defaults below are
 * reasonable values for MNIST, but Main sets all of them explicitly so they're visible there.
 */
public class NetworkConfig {
    // ---------------------------------- network ----------------------------------
    /** Input size, hidden layer sizes..., output size. */
    public int[] layerSizes = {28*28, 256, 10};

    // ------------------------- optimizer and learning rate -------------------------
    /** Peak learning rate, reached at the end of the warmup (see {@link LearningRateSchedule#warmupCosine}). */
    public double maxLearningRate = 0.001;
    /** Learning rate at the end of training. */
    public double minLearningRate = 1e-5;
    /** Number of epochs over which the learning rate grows from ~0 to maxLearningRate. */
    public int warmupEpisodes = 1;
    /** Number of training images per minibatch, i.e. per optimizer step. */
    public int batchSize = 128;
    /** Maximum number of epochs (passes over the training set). */
    public int trainingEpisodes = 15;
    /** Stop when the validation accuracy hasn't improved for this many epochs (0 = never stop early). */
    public int earlyStoppingPatience = 0;

    // --------------------------- regularization ---------------------------
    /** Fraction of hidden neurons switched off at random during training (0 = no dropout). */
    public double dropoutRate = 0.0;
    /** AdamW weight decay: every step, weights shrink by learningRate * weightDecay of their value (0 = off). */
    public double weightDecay = 0.0;
    /** Data augmentation: random shift of the training images by up to this many pixels (0 = off). */
    public int maxShiftPixels = 0;
    /** Data augmentation: random rotation of the training images by up to this many degrees (0 = off). */
    public double maxRotationDegrees = 0.0;

    // ------------------------------- other -------------------------------
    /** Number of threads for training and evaluation. Results are reproducible for a fixed number of threads. */
    public int numThreads = 1;
    /** Seed for the weight initialization, shuffling, dropout and augmentation. */
    public long seed = 42;

    /** Checks that the settings make sense; throws IllegalArgumentException otherwise. */
    public void validate(){
        require(layerSizes != null && layerSizes.length >= 2, "layerSizes needs at least an input and an output size");
        require(Arrays.stream(layerSizes).allMatch(size -> size > 0), "layer sizes must be positive");
        require(maxLearningRate > 0 && minLearningRate >= 0 && minLearningRate <= maxLearningRate,
                "need 0 <= minLearningRate <= maxLearningRate, maxLearningRate > 0");
        require(warmupEpisodes >= 0, "warmupEpisodes can't be negative");
        require(batchSize > 0, "batchSize must be positive");
        require(trainingEpisodes > 0, "trainingEpisodes must be positive");
        require(earlyStoppingPatience >= 0, "earlyStoppingPatience can't be negative");
        require(dropoutRate >= 0 && dropoutRate < 1, "dropoutRate must be in [0, 1)");
        require(weightDecay >= 0, "weightDecay can't be negative");
        require(maxShiftPixels >= 0 && maxRotationDegrees >= 0, "augmentation ranges can't be negative");
        require(numThreads > 0, "numThreads must be positive");
    }

    private static void require(boolean condition, String message){
        if(!condition) throw new IllegalArgumentException("NetworkConfig: " + message);
    }

    @Override
    public String toString(){
        return "layers " + Arrays.toString(layerSizes)
                + ", lr " + maxLearningRate + " -> " + minLearningRate + " (warmup " + warmupEpisodes + " ep)"
                + ", batch " + batchSize + ", up to " + trainingEpisodes + " episodes"
                + ", dropout " + dropoutRate + ", weight decay " + weightDecay
                + ", shift " + maxShiftPixels + "px, rotation " + maxRotationDegrees + "deg"
                + ", " + numThreads + " threads, seed " + seed;
    }
}
