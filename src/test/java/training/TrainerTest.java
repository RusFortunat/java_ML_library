/**
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import static org.junit.jupiter.api.Assertions.*;

import data.MNISTImageData;
import data.MnistTestFiles;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Random;
import network.DenseLayer;
import network.Network;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** Tests of the training loop: minibatch gradients, threads, reproducibility and actual learning. */
class TrainerTest {

    @TempDir
    Path tempDir;

    private static NetworkConfig config(int numThreads, int... layerSizes){
        NetworkConfig config = new NetworkConfig();
        config.layerSizes = layerSizes;
        config.numThreads = numThreads;
        config.seed = 9;
        return config;
    }

    private static double[][] randomInputs(Random random, int count, int size){
        double[][] inputs = new double[count][size];
        for(double[] input : inputs){
            for(int i = 0; i < size; i++) input[i] = random.nextGaussian();
        }
        return inputs;
    }

    private static int[] range(int n){
        int[] indices = new int[n];
        for(int i = 0; i < n; i++) indices[i] = i;
        return indices;
    }

    private static double meanLoss(Network network, double[][] inputs, int[] labels){
        double loss = 0;
        for(int i = 0; i < inputs.length; i++) loss -= Math.log(network.forward(inputs[i])[labels[i]]);
        return loss / inputs.length;
    }

    /**
     * The minibatch gradients, computed by 3 threads and summed up, must be the gradient of the
     * mean loss of the minibatch: checked against finite differences for every parameter.
     */
    @Test
    void batchGradientsMatchNumericalGradientsOfTheMeanLoss(){
        NetworkConfig config = config(3, 6, 5, 4, 3);
        Network network = new Network(config.layerSizes, config.seed);
        double[][] inputs = randomInputs(new Random(2), 5, 6);
        int[] labels = {0, 1, 2, 1, 0};
        try(Trainer trainer = new Trainer(network, config)){
            trainer.computeBatchGradients(inputs, labels, range(5), 0, 5, null, false);
            Gradients gradients = trainer.getBatchGradients();

            double eps = 1e-6;
            DenseLayer[] layers = network.getLayers();
            for(int l = 0; l < layers.length; l++){
                double[][] weights = layers[l].getWeights();
                for(int i = 0; i < weights.length; i++){
                    for(int j = 0; j < weights[i].length; j++){
                        double original = weights[i][j];
                        weights[i][j] = original + eps;
                        double lossPlus = meanLoss(network, inputs, labels);
                        weights[i][j] = original - eps;
                        double lossMinus = meanLoss(network, inputs, labels);
                        weights[i][j] = original;
                        double numerical = (lossPlus - lossMinus) / (2 * eps);
                        assertEquals(numerical, gradients.weight(l, i, j), 1e-6 * Math.max(1, Math.abs(numerical)));
                    }
                }
            }
        }
    }

    @Test
    void multiThreadedGradientsMatchSingleThreaded(){
        double[][] inputs = randomInputs(new Random(3), 37, 20);
        int[] labels = new int[37];
        for(int i = 0; i < labels.length; i++) labels[i] = i % 5;

        NetworkConfig singleConfig = config(1, 20, 16, 12, 5);
        NetworkConfig multiConfig = config(4, 20, 16, 12, 5);
        Network single = new Network(singleConfig.layerSizes, 9);
        Network multi = new Network(multiConfig.layerSizes, 9);
        try(Trainer singleTrainer = new Trainer(single, singleConfig);
            Trainer multiTrainer = new Trainer(multi, multiConfig)){
            double lossSingle = singleTrainer.computeBatchGradients(inputs, labels, range(37), 0, 37, null, false);
            double lossMulti = multiTrainer.computeBatchGradients(inputs, labels, range(37), 0, 37, null, false);
            assertEquals(lossSingle, lossMulti, 1e-10);

            Gradients a = singleTrainer.getBatchGradients(), b = multiTrainer.getBatchGradients();
            for(int l = 0; l < a.weights.length; l++){
                for(int i = 0; i < a.weights[l].length; i++){
                    assertArrayEquals(a.weights[l][i], b.weights[l][i], 1e-12);
                }
                assertArrayEquals(a.biases[l], b.biases[l], 1e-12);
            }
        }
    }

    @Test
    void trainingIsReproducibleForTheSameSeedAndThreads() throws IOException{
        MNISTImageData data = MnistTestFiles.smallDataset(tempDir);
        double[] losses = new double[2];
        double[][] outputs = new double[2][];
        for(int run = 0; run < 2; run++){
            NetworkConfig config = config(3, 16, 12, 4);
            config.batchSize = 8;
            config.dropoutRate = 0.3;
            config.maxShiftPixels = 1;
            config.maxRotationDegrees = 15;
            Network network = new Network(config.layerSizes, config.seed);
            try(Trainer trainer = new Trainer(network, config)){
                for(int episode = 0; episode < 3; episode++) losses[run] = trainer.trainEpisode(data);
            }
            outputs[run] = network.forward(data.getImages()[0]);
        }
        assertEquals(losses[0], losses[1], 0.0);
        assertArrayEquals(outputs[0], outputs[1], 0.0);
    }

    // a deep network, trained with every feature switched on, should learn a small, simple dataset perfectly
    @Test
    void deepNetworkLearnsSmallDataset() throws IOException{
        MNISTImageData data = MnistTestFiles.smallDataset(tempDir);
        NetworkConfig config = config(2, 16, 32, 16, 4);
        config.batchSize = 16;
        config.maxLearningRate = 0.01;
        config.minLearningRate = 1e-4;
        config.trainingEpisodes = 30;
        config.dropoutRate = 0.1;
        config.weightDecay = 0.01;
        Network network = new Network(config.layerSizes, config.seed);
        try(Trainer trainer = new Trainer(network, config)){
            double lossBefore = trainer.trainEpisode(data);
            Trainer.Result result = trainer.train(data, data);
            assertEquals(1.0, result.bestValidationAccuracy);
            assertEquals(1.0, trainer.evaluate(data)); // the best parameters were put back
            assertTrue(trainer.getOptimizer().getStepCount() > 0);
            assertTrue(lossBefore > 0.1, "first epoch loss " + lossBefore);
        }
    }

    @Test
    void earlyStoppingEndsTrainingWhenValidationAccuracyStopsImproving() throws IOException{
        MNISTImageData data = MnistTestFiles.smallDataset(tempDir);
        NetworkConfig config = config(1, 16, 8, 4);
        config.maxLearningRate = 0.01;
        config.trainingEpisodes = 100;
        config.earlyStoppingPatience = 3;
        try(Trainer trainer = new Trainer(new Network(config.layerSizes, config.seed), config)){
            Trainer.Result result = trainer.train(data, data);
            long stepsPerEpisode = (data.size() + config.batchSize - 1) / config.batchSize;
            long episodesRun = trainer.getOptimizer().getStepCount() / stepsPerEpisode;
            assertEquals(result.bestEpisode + config.earlyStoppingPatience, episodesRun);
        }
    }
}
