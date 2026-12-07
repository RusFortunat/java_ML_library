/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package network;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.util.Arrays;

/**
 * Saves a {@link Network} to a text file and loads it back.
 *
 * <p>File format:
 * <pre>
 *   Layer sizes: 784,256,10
 *   Prediction accuracy: 0.98
 *
 *   Layer 1 weights:
 *   w,w,w,...      (all weights of the layer on one line, row by row: one row per neuron)
 *   Layer 1 biases:
 *   b,b,b,...
 *   (the same two blocks for every following layer)
 * </pre>
 */
public final class ModelIO {
    private static final String SIZES_HEADER = "Layer sizes: ";

    private ModelIO(){ } // only static methods

    /**
     * Writes the network's layer sizes and parameters to {@code filename}.
     *
     * @param accuracy test accuracy to note in the header (informational only)
     */
    public static void save(Network network, double accuracy, String filename) throws IOException{
        DenseLayer[] layers = network.getLayers();
        try(FileWriter file = new FileWriter(filename)){
            file.write(SIZES_HEADER + joinSizes(network.getLayerSizes()) + "\n");
            file.write("Prediction accuracy: " + accuracy + "\n");
            for(int l = 0; l < layers.length; l++){
                file.write("\nLayer " + (l + 1) + " weights:\n");
                StringBuilder line = new StringBuilder();
                for(double[] row : layers[l].getWeights()){
                    for(double w : row) line.append(w).append(',');
                }
                file.write(line.append('\n').toString());

                file.write("Layer " + (l + 1) + " biases:\n");
                line.setLength(0);
                for(double b : layers[l].getBiases()) line.append(b).append(',');
                file.write(line.append('\n').toString());
            }
        }
    }

    /** Rebuilds a network from a file written by {@link #save}. */
    public static Network load(String filename) throws IOException{
        try(BufferedReader reader = new BufferedReader(new FileReader(filename))){
            String header = reader.readLine();
            if(header == null || !header.startsWith(SIZES_HEADER)){
                throw new IOException(filename + " doesn't start with a '" + SIZES_HEADER.trim() + "' line");
            }
            int[] sizes = Arrays.stream(header.substring(SIZES_HEADER.length()).split(","))
                    .map(String::trim).mapToInt(Integer::parseInt).toArray();
            Network network = new Network(sizes, 0); // the random initial weights are overwritten below

            DenseLayer[] layers = network.getLayers();
            for(int l = 0; l < layers.length; l++){
                DenseLayer layer = layers[l];
                double[] weights = readValues(reader, "Layer " + (l + 1) + " weights:",
                        layer.getOutputSize() * layer.getInputSize(), filename);
                for(int i = 0; i < layer.getOutputSize(); i++){
                    System.arraycopy(weights, i * layer.getInputSize(), layer.getWeights()[i], 0, layer.getInputSize());
                }
                double[] biases = readValues(reader, "Layer " + (l + 1) + " biases:", layer.getOutputSize(), filename);
                System.arraycopy(biases, 0, layer.getBiases(), 0, biases.length);
            }
            return network;
        }
    }

    // skips to the line with the given title and parses the comma-separated values on the line after it
    private static double[] readValues(BufferedReader reader, String title, int expectedCount, String filename) throws IOException{
        String line;
        while((line = reader.readLine()) != null && !line.trim().equals(title)) { }
        String values = (line == null) ? null : reader.readLine();
        if(values == null) throw new IOException(filename + ": missing '" + title + "'");
        String[] tokens = values.split(",");
        if(tokens.length != expectedCount){
            throw new IOException(filename + ": '" + title + "' has " + tokens.length + " values, expected " + expectedCount);
        }
        double[] result = new double[expectedCount];
        for(int i = 0; i < expectedCount; i++) result[i] = Double.parseDouble(tokens[i]);
        return result;
    }

    private static String joinSizes(int[] sizes){
        StringBuilder sb = new StringBuilder();
        for(int i = 0; i < sizes.length; i++){
            if(i > 0) sb.append(',');
            sb.append(sizes[i]);
        }
        return sb.toString();
    }
}
