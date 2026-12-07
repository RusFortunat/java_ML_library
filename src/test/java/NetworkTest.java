import static org.junit.jupiter.api.Assertions.*;

import java.io.File;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class NetworkTest {

    @TempDir
    Path tempDir;

    // cross-entropy loss of a single sample
    private static double loss(Network network, double[] input, int label){
        return -Math.log(network.forward(input)[label]);
    }

    private static double[] randomInput(Random random, int size){
        double[] input = new double[size];
        for(int i = 0; i < size; i++) input[i] = random.nextGaussian();
        return input;
    }

    // Compares the backprop gradients with central finite differences for every parameter
    // of a small network with two hidden layers.
    @Test
    void backpropGradientsMatchNumericalGradients(){
        Network network = new Network(0.001, 1, 6, 5, 4, 3);
        double[] input = randomInput(new Random(2), 6);
        int label = 1;

        network.clearGradients();
        network.forward(input);
        network.computeGradients(label, 1);

        double eps = 1e-6;
        int checked = 0;
        for(DenseLayer layer : network.getLayers()){
            for(int i = 0; i < layer.getOutputSize(); i++){
                for(int j = 0; j < layer.getInputSize(); j++){
                    double original = layer.weights[i][j];
                    layer.weights[i][j] = original + eps;
                    double lossPlus = loss(network, input, label);
                    layer.weights[i][j] = original - eps;
                    double lossMinus = loss(network, input, label);
                    layer.weights[i][j] = original;
                    assertGradientClose((lossPlus - lossMinus) / (2 * eps), layer.getGradWeights()[i][j]);
                    checked++;
                }
                double original = layer.biases[i];
                layer.biases[i] = original + eps;
                double lossPlus = loss(network, input, label);
                layer.biases[i] = original - eps;
                double lossMinus = loss(network, input, label);
                layer.biases[i] = original;
                assertGradientClose((lossPlus - lossMinus) / (2 * eps), layer.getGradBiases()[i]);
                checked++;
            }
        }
        assertEquals(6*5 + 5 + 5*4 + 4 + 4*3 + 3, checked);
    }

    private static void assertGradientClose(double numerical, double analytical){
        double tolerance = 1e-6 * Math.max(1.0, Math.abs(numerical) + Math.abs(analytical));
        assertEquals(numerical, analytical, tolerance);
    }

    @Test
    void outputIsAProbabilityDistribution(){
        Network network = new Network(0.001, 3, 8, 16, 16, 5);
        double[] input = randomInput(new Random(4), 8);
        for(int i = 0; i < input.length; i++) input[i] *= 1000; // large logits must not overflow softmax
        double[] output = network.forward(input);
        double sum = 0;
        for(double p : output){
            assertTrue(p >= 0 && p <= 1, "probability out of range: " + p);
            sum += p;
        }
        assertEquals(1.0, sum, 1e-9);
    }

    @Test
    void savedAndLoadedNetworkGivesIdenticalOutputs() throws IOException{
        Network network = new Network(0.001, 5, 7, 6, 5, 4);
        String file = tempDir.resolve("model.txt").toString();
        network.saveNetworkParameters(file);

        Network loaded = Network.loadNetworkParameters(file, 0.001, 0);
        assertArrayEquals(network.getLayerSizes(), loaded.getLayerSizes());

        Random random = new Random(6);
        for(int sample = 0; sample < 10; sample++){
            double[] input = randomInput(random, 7);
            double[] expected = network.forward(input).clone();
            assertArrayEquals(expected, loaded.forward(input), 0.0);
        }
    }

    @Test
    void loadingAFileWithMissingValuesFails() throws IOException{
        File file = tempDir.resolve("broken.txt").toFile();
        java.nio.file.Files.writeString(file.toPath(),
                "Layer sizes: 3,2\nPrediction accuracy: 0.0\n\nLayer 1 weights:\n1,2,3,4,5\nLayer 1 biases:\n0,0,\n");
        IOException e = assertThrows(IOException.class, () -> Network.loadNetworkParameters(file.getPath(), 0.001, 0));
        assertTrue(e.getMessage().contains("expected 6"), e.getMessage());
    }

    @Test
    void rejectsInvalidLayerSizes(){
        assertThrows(IllegalArgumentException.class, () -> new Network(0.001, 0, 10));
        assertThrows(IllegalArgumentException.class, () -> new Network(0.001, 0, 10, 0, 2));
    }

    // a deep network should be able to learn a small, simple dataset perfectly
    @Test
    void deepNetworkLearnsSmallDataset() throws IOException{
        int imageSize = 16, datasetSize = 200;
        Random random = new Random(7);
        byte[][] images = new byte[datasetSize][imageSize];
        int[] labels = new int[datasetSize];
        for(int n = 0; n < datasetSize; n++){
            labels[n] = n % 4;
            for(int p = 0; p < imageSize; p++){
                // class k lights up pixels [4k, 4k+4) brightly, the rest is noise
                boolean bright = p / 4 == labels[n];
                images[n][p] = (byte) (bright ? 200 + random.nextInt(56) : random.nextInt(80));
            }
        }
        MNISTImageData data = MNISTImageDataTest.writeAndLoad(tempDir, images, labels, 4, 4);

        Network network = new Network(0.01, 8, imageSize, 32, 16, 4);
        double firstLoss = network.trainEpisode(data, 16);
        double lastLoss = firstLoss;
        for(int episode = 0; episode < 30; episode++) lastLoss = network.trainEpisode(data, 16);

        assertTrue(lastLoss < firstLoss / 10, "loss went from " + firstLoss + " to " + lastLoss);
        assertEquals(1.0, network.test(data));
    }
}
