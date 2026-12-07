/**
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import static org.junit.jupiter.api.Assertions.*;

import network.DenseLayer;
import network.Network;
import org.junit.jupiter.api.Test;

/** Tests of the AdamW parameter update. */
class AdamWOptimizerTest {

    // with zero gradients Adam does nothing, so only the weight decay changes the parameters
    @Test
    void weightDecayShrinksWeightsButNotBiases(){
        Network network = new Network(new int[]{4, 3, 2}, 13);
        DenseLayer layer = network.getLayers()[0];
        layer.getBiases()[1] = 0.7;
        double weightBefore = layer.getWeights()[1][2];
        try(ParallelRunner runner = new ParallelRunner(1)){
            AdamWOptimizer optimizer = new AdamWOptimizer(network, LearningRateSchedule.constant(0.01), 0.5, runner);
            optimizer.step(new Gradients(network)); // all gradients zero
        }
        assertEquals(weightBefore * (1 - 0.01 * 0.5), layer.getWeights()[1][2], 1e-15);
        assertEquals(0.7, layer.getBiases()[1], 0.0);
    }

    // Adam's first step moves every parameter by (almost exactly) the learning rate, against its gradient's sign
    @Test
    void firstStepMovesEachParameterByTheLearningRate(){
        Network network = new Network(new int[]{3, 2}, 4);
        Gradients gradients = new Gradients(network);
        gradients.weights[0][0][0] = 5.0;    // big positive gradient
        gradients.weights[0][1][2] = -0.001; // tiny negative gradient
        double[][] weights = network.getLayers()[0].getWeights();
        double w00 = weights[0][0], w12 = weights[1][2], w01 = weights[0][1];

        try(ParallelRunner runner = new ParallelRunner(2)){
            AdamWOptimizer optimizer = new AdamWOptimizer(network, LearningRateSchedule.constant(0.1), 0.0, runner);
            optimizer.step(gradients);
            assertEquals(0.1, optimizer.getLearningRate(), 0.0);
            assertEquals(1, optimizer.getStepCount());
        }
        assertEquals(w00 - 0.1, weights[0][0], 1e-6);
        assertEquals(w12 + 0.1, weights[1][2], 1e-4);
        assertEquals(w01, weights[0][1], 0.0); // zero gradient, no decay: unchanged
    }
}
