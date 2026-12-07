/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import java.util.ArrayList;
import java.util.List;
import network.DenseLayer;
import network.Network;

/**
 * A range of rows (neurons) {@code from..to-1} of one layer's weight matrix.
 *
 * <p>Summing the workers' gradients and the optimizer update treat every row independently, so
 * {@link Trainer} and {@link AdamWOptimizer} cut all layers into such ranges and process them in parallel.
 */
final class RowRange {
    final int layer, from, to;

    RowRange(int layer, int from, int to){
        this.layer = layer;
        this.from = from;
        this.to = to;
    }

    /** Splits the rows of every layer of the network into (at most) {@code parts} contiguous ranges. */
    static RowRange[] split(Network network, int parts){
        DenseLayer[] layers = network.getLayers();
        List<RowRange> ranges = new ArrayList<>();
        for(int l = 0; l < layers.length; l++){
            int rows = layers[l].getOutputSize();
            int n = Math.min(parts, rows);
            for(int p = 0; p < n; p++){
                ranges.add(new RowRange(l, rows * p / n, rows * (p + 1) / n));
            }
        }
        return ranges.toArray(new RowRange[0]);
    }
}
