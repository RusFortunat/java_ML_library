/**
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Random;
import network.Network;
import org.junit.jupiter.api.Test;

/** Tests of a worker's dropout masks. */
class WorkerTest {

    @Test
    void dropoutMasksDropTheRightFractionAndKeepTheExpectedActivation(){
        Network network = new Network(new int[]{4, 1000, 1000, 3}, 1);
        Worker worker = new Worker(network, 0.25, new Random(2));
        worker.fillDropoutMasks();
        double[][] masks = worker.getDropoutMasks();

        for(int l = 0; l < 2; l++){ // the two hidden layers
            int dropped = 0;
            double sum = 0;
            for(double m : masks[l]){
                assertTrue(m == 0.0 || Math.abs(m - 1 / 0.75) < 1e-12, "unexpected mask value " + m);
                if(m == 0.0) dropped++;
                sum += m;
            }
            assertEquals(250, dropped, 50);             // about 25% dropped
            assertEquals(1.0, sum / masks[l].length, 0.07); // mean multiplier ~1: expected activation unchanged
        }
        for(double m : masks[2]) assertEquals(0.0, m, 0.0); // output layer is never masked
    }
}
