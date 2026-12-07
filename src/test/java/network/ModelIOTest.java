/**
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package network;

import static org.junit.jupiter.api.Assertions.*;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** Tests of saving networks to files and loading them back. */
class ModelIOTest {

    @TempDir
    Path tempDir;

    @Test
    void savedAndLoadedNetworkGivesIdenticalOutputs() throws IOException{
        Network network = new Network(new int[]{7, 6, 5, 4}, 5);
        String file = tempDir.resolve("model.txt").toString();
        ModelIO.save(network, 0.5, file);

        Network loaded = ModelIO.load(file);
        assertArrayEquals(network.getLayerSizes(), loaded.getLayerSizes());
        Random random = new Random(6);
        for(int sample = 0; sample < 10; sample++){
            double[] input = new double[7];
            for(int i = 0; i < input.length; i++) input[i] = random.nextGaussian();
            assertArrayEquals(network.forward(input), loaded.forward(input), 0.0);
        }
        assertTrue(Files.readAllLines(Path.of(file)).get(1).contains("0.5"));
    }

    @Test
    void loadingAFileWithMissingValuesFails() throws IOException{
        Path file = tempDir.resolve("broken.txt");
        Files.writeString(file,
                "Layer sizes: 3,2\nPrediction accuracy: 0.0\n\nLayer 1 weights:\n1,2,3,4,5\nLayer 1 biases:\n0,0,\n");
        IOException e = assertThrows(IOException.class, () -> ModelIO.load(file.toString()));
        assertTrue(e.getMessage().contains("expected 6"), e.getMessage());
    }

    @Test
    void loadingAFileWithoutHeaderFails() throws IOException{
        Path file = tempDir.resolve("old-format.txt");
        Files.writeString(file, "Input layer size: 784; Hidden layer size: 256; Output layer size: 10\n");
        assertThrows(IOException.class, () -> ModelIO.load(file.toString()));
    }
}
