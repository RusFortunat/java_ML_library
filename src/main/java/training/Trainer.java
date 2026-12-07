/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import data.Augmentation;
import data.MNISTImageData;
import java.util.Random;
import network.Network;

/**
 * Trains a {@link Network} with the settings of a {@link NetworkConfig}.
 *
 * <p><b>Where things happen:</b>
 * <ul>
 *   <li>{@link #train}: the whole training run. Epoch after epoch it calls {@link #trainEpisode},
 *       measures the validation accuracy, remembers the best parameters and stops early if they
 *       don't improve any more. At the end the best parameters are put back into the network.</li>
 *   <li>{@link #trainEpisode}: one epoch. Shuffles the training set and, for every minibatch, calls
 *       {@link #computeBatchGradients} and then the optimizer's {@link AdamWOptimizer#step}.</li>
 *   <li>{@link #computeBatchGradients}: the minibatch is split into one part per thread; every
 *       {@link Worker} runs forward + backward on its samples, then the workers' gradients are summed up.</li>
 *   <li>{@link #evaluate}: accuracy on a dataset, using all threads.</li>
 * </ul>
 *
 * <p>Runs are reproducible for a given seed and number of threads. Close the trainer when done,
 * to stop its threads.
 */
public class Trainer implements AutoCloseable {
    private final Network network;
    private final NetworkConfig config;
    private final ParallelRunner runner;
    private final Worker[] workers;          // one per thread
    private final Gradients batchGradients;  // sum of the workers' gradients, what the optimizer uses
    private final RowRange[] rowRanges;      // parts of the gradient arrays summed in parallel
    private final AdamWOptimizer optimizer;
    private final Random shuffleRandom;

    public Trainer(Network network, NetworkConfig config){
        config.validate();
        this.network = network;
        this.config = config;
        this.runner = new ParallelRunner(config.numThreads);
        this.workers = new Worker[config.numThreads];
        for(int w = 0; w < workers.length; w++){
            // each worker gets its own random generator derived from the seed, so the runs stay reproducible
            workers[w] = new Worker(network, config.dropoutRate, new Random(config.seed + 1_000_003L * (w + 1)));
        }
        this.batchGradients = new Gradients(network);
        this.rowRanges = RowRange.split(network, config.numThreads);
        // a constant learning rate until train() sets up the warmup + cosine schedule, which needs the dataset size
        this.optimizer = new AdamWOptimizer(network, LearningRateSchedule.constant(config.maxLearningRate),
                config.weightDecay, runner);
        this.shuffleRandom = new Random(config.seed + 1);
    }

    /**
     * The whole training run, see the class description. Prints one line per epoch.
     *
     * @param trainData      images to train on
     * @param validationData images to pick the best epoch with (never trained on)
     * @return which epoch was the best, and its validation accuracy
     */
    public Result train(MNISTImageData trainData, MNISTImageData validationData){
        long stepsPerEpisode = (trainData.size() + config.batchSize - 1) / config.batchSize;
        optimizer.setSchedule(LearningRateSchedule.warmupCosine(config.maxLearningRate, config.minLearningRate,
                config.warmupEpisodes * stepsPerEpisode, config.trainingEpisodes * stepsPerEpisode));

        double bestAccuracy = -1;
        int bestEpisode = 0;
        Network.Parameters bestParameters = null;
        for(int episode = 1; episode <= config.trainingEpisodes; episode++){
            long start = System.currentTimeMillis();
            double loss = trainEpisode(trainData);
            double accuracy = evaluate(validationData);

            boolean improved = accuracy > bestAccuracy;
            if(improved){
                bestAccuracy = accuracy;
                bestEpisode = episode;
                bestParameters = network.copyParameters();
            }
            System.out.printf("Episode: %2d, lr = %.6f, loss = %.5f, validation accuracy = %.2f%%%s (%.1fs)%n",
                    episode, optimizer.getLearningRate(), loss, 100 * accuracy, improved ? " *" : "",
                    (System.currentTimeMillis() - start) / 1000.0);

            if(config.earlyStoppingPatience > 0 && episode - bestEpisode >= config.earlyStoppingPatience){
                System.out.println("No improvement for " + config.earlyStoppingPatience + " episodes, stopping early.");
                break;
            }
        }
        network.setParameters(bestParameters); // keep the best epoch, not the last one
        return new Result(bestEpisode, bestAccuracy);
    }

    /**
     * One epoch: a pass over the whole shuffled training set in minibatches. For every minibatch:
     * forward + backward on all its samples, then one optimizer step.
     *
     * @return the average cross-entropy loss over the epoch (with dropout and augmentation active,
     *         so it's higher than the loss the network would have on the same images at test time)
     */
    public double trainEpisode(MNISTImageData trainData){
        double[][] images = trainData.getImages();
        int[] labels = trainData.getLabels();
        int datasetSize = images.length;
        if(datasetSize == 0) throw new IllegalArgumentException("Training dataset is empty");
        Augmentation augmentation = new Augmentation(trainData.getNRows(), trainData.getNCols(),
                config.maxShiftPixels, config.maxRotationDegrees);

        // shuffle the dataset (Fisher-Yates) to get different minibatches each training episode
        int[] indices = new int[datasetSize];
        for(int i = 0; i < datasetSize; i++) indices[i] = i;
        for(int i = datasetSize - 1; i > 0; i--){
            int j = shuffleRandom.nextInt(i + 1);
            int tmp = indices[i]; indices[i] = indices[j]; indices[j] = tmp;
        }

        double loss = 0;
        for(int start = 0; start < datasetSize; start += config.batchSize){
            int count = Math.min(config.batchSize, datasetSize - start);
            loss += computeBatchGradients(images, labels, indices, start, count,
                    augmentation.isEnabled() ? augmentation : null, true);
            optimizer.step(batchGradients);
        }
        return loss / datasetSize;
    }

    /**
     * Computes the gradients of the minibatch {@code indices[start..start+count-1]} into
     * {@link #getBatchGradients()}, averaged over the minibatch:
     * <ol>
     *   <li>in parallel, every worker runs forward + backward on its part of the minibatch;</li>
     *   <li>in parallel over rows of the weight matrices, the workers' gradients are summed up
     *       (always in the same order, so the result doesn't depend on thread timing).</li>
     * </ol>
     *
     * @param training if false, no dropout and no augmentation (used by the gradient-check test)
     * @return the summed cross-entropy loss of the minibatch
     */
    double computeBatchGradients(double[][] images, int[] labels, int[] indices, int start, int count,
                                 Augmentation augmentation, boolean training){
        double scale = 1.0 / count;
        runner.parallelFor(workers.length, w -> workers[w].processSamples(images, labels, indices,
                start + ParallelRunner.partStart(count, workers.length, w),
                start + ParallelRunner.partStart(count, workers.length, w + 1),
                scale, augmentation, training));

        Gradients[] parts = new Gradients[workers.length];
        for(int w = 0; w < workers.length; w++) parts[w] = workers[w].gradients;
        runner.parallelFor(rowRanges.length, r -> batchGradients.setToSum(parts, rowRanges[r]));

        double loss = 0;
        for(Worker worker : workers) loss += worker.loss;
        return loss;
    }

    /** Fraction of correctly predicted images of the dataset (no dropout, no augmentation). */
    public double evaluate(MNISTImageData data){
        double[][] images = data.getImages();
        int[] labels = data.getLabels();
        int parts = runner.getNumThreads();
        int[] correct = new int[parts];
        runner.parallelFor(parts, p -> {
            int from = ParallelRunner.partStart(images.length, parts, p);
            int to = ParallelRunner.partStart(images.length, parts, p + 1);
            for(int i = from; i < to; i++){
                if(network.predict(images[i]) == labels[i]) correct[p]++;
            }
        });
        int total = 0;
        for(int c : correct) total += c;
        return (double) total / images.length;
    }

    /** The minibatch gradients of the last {@link #computeBatchGradients} call. */
    Gradients getBatchGradients(){
        return batchGradients;
    }

    AdamWOptimizer getOptimizer(){
        return optimizer;
    }

    /** Stops the worker threads. */
    @Override
    public void close(){
        runner.close();
    }

    /** Outcome of {@link #train}: the best epoch and its validation accuracy. */
    public static final class Result {
        public final int bestEpisode;
        public final double bestValidationAccuracy;

        Result(int bestEpisode, double bestValidationAccuracy){
            this.bestEpisode = bestEpisode;
            this.bestValidationAccuracy = bestValidationAccuracy;
        }
    }
}
