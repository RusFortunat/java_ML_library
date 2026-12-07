package training;

/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */

/**
 * Gives the learning rate to use at a given optimizer step (one step = one minibatch).
 * {@link AdamWOptimizer} asks for it before every parameter update.
 *
 * <p>Use one of the factory methods below; {@link Trainer} builds a warmup + cosine schedule
 * from the settings in {@link NetworkConfig}.
 */
public interface LearningRateSchedule {

    /** @param step number of optimizer steps done so far (starts at 0) */
    double learningRate(long step);

    /** The same learning rate for the whole training. */
    static LearningRateSchedule constant(double learningRate){
        return step -> learningRate;
    }

    /**
     * Multiplies the learning rate by {@code decayPerEpoch} after every epoch
     * (the schedule this project used before).
     */
    static LearningRateSchedule exponentialDecay(double learningRate, double decayPerEpoch, int stepsPerEpoch){
        return step -> learningRate * Math.pow(decayPerEpoch, step / stepsPerEpoch);
    }

    /**
     * Linear warmup followed by cosine decay:
     * <ul>
     *   <li>for the first {@code warmupSteps} steps the rate grows linearly from ~0 to {@code maxLearningRate}.
     *       At the start Adam's estimates of the gradient statistics are noisy, and small steps keep
     *       the freshly initialized network from jumping somewhere bad;</li>
     *   <li>afterwards it follows half a cosine wave down to {@code minLearningRate} at {@code totalSteps}:
     *       big steps early on, small careful ones at the end to settle into a good minimum.</li>
     * </ul>
     */
    static LearningRateSchedule warmupCosine(double maxLearningRate, double minLearningRate,
                                             long warmupSteps, long totalSteps){
        return step -> {
            if(step < warmupSteps){
                return maxLearningRate * (step + 1) / warmupSteps;
            }
            double progress = Math.min(1.0, (double) (step - warmupSteps) / Math.max(1, totalSteps - warmupSteps));
            return minLearningRate + 0.5 * (maxLearningRate - minLearningRate) * (1 + Math.cos(Math.PI * progress));
        };
    }
}
