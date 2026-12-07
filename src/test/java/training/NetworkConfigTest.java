/**
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

/** Tests of the configuration checks. */
class NetworkConfigTest {

    @Test
    void defaultsAreValid(){
        assertDoesNotThrow(() -> new NetworkConfig().validate());
    }

    @Test
    void rejectsSettingsThatMakeNoSense(){
        NetworkConfig config = new NetworkConfig();
        config.dropoutRate = 1.0;
        assertThrows(IllegalArgumentException.class, config::validate);

        config = new NetworkConfig();
        config.minLearningRate = 0.1;
        config.maxLearningRate = 0.01;
        assertThrows(IllegalArgumentException.class, config::validate);

        config = new NetworkConfig();
        config.layerSizes = new int[]{784};
        assertThrows(IllegalArgumentException.class, config::validate);

        config = new NetworkConfig();
        config.numThreads = 0;
        assertThrows(IllegalArgumentException.class, config::validate);
    }
}
