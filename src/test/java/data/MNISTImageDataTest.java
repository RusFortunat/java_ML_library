/**
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package data;

import static data.MnistTestFiles.*;
import static org.junit.jupiter.api.Assertions.*;

import java.io.IOException;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** Tests of reading MNIST IDX files and of cutting out subsets. */
class MNISTImageDataTest {

    @TempDir
    Path tempDir;

    @Test
    void loadsPixelsScaledToUnitRangeAndLabels() throws IOException{
        byte[][] images = {
                {0, (byte) 255, (byte) 128, 1},
                {(byte) 255, 0, 0, 0},
        };
        MNISTImageData data = writeAndLoad(tempDir, images, new int[]{7, 3}, 2, 2);

        assertArrayEquals(new int[]{7, 3}, data.getLabels());
        assertArrayEquals(new double[]{0, 1, 128 / 255.0, 1 / 255.0}, data.getImages()[0], 1e-12);
        assertArrayEquals(new double[]{1, 0, 0, 0}, data.getImages()[1], 1e-12);
        assertEquals(2, data.getNRows());
        assertEquals(2, data.getNCols());
    }

    @Test
    void subsetTakesTheRequestedRange() throws IOException{
        byte[][] images = {{1}, {2}, {3}, {4}};
        MNISTImageData data = writeAndLoad(tempDir, images, new int[]{0, 1, 2, 3}, 1, 1);

        MNISTImageData subset = data.subset(1, 3);
        assertEquals(2, subset.size());
        assertArrayEquals(new int[]{1, 2}, subset.getLabels());
        assertEquals(2 / 255.0, subset.getImages()[0][0], 1e-12);
        assertEquals(1, subset.getNRows());
        assertThrows(IllegalArgumentException.class, () -> data.subset(2, 5));
    }

    @Test
    void rejectsWrongMagicNumber() throws IOException{
        String imagesPath = writeImages(tempDir, new byte[1][4], 2, 2, 1234);
        String labelsPath = writeLabels(tempDir, new int[1], 2049);
        MNISTImageData data = new MNISTImageData(imagesPath, labelsPath, 1, 4);
        assertThrows(IOException.class, data::loadImageData);
    }

    @Test
    void rejectsRequestingMoreImagesThanTheFileHas() throws IOException{
        String imagesPath = writeImages(tempDir, new byte[2][4], 2, 2, 2051);
        String labelsPath = writeLabels(tempDir, new int[2], 2049);
        MNISTImageData data = new MNISTImageData(imagesPath, labelsPath, 5, 4);
        assertThrows(IOException.class, data::loadImageData);
    }

    @Test
    void rejectsWrongImageSize() throws IOException{
        String imagesPath = writeImages(tempDir, new byte[1][9], 3, 3, 2051);
        String labelsPath = writeLabels(tempDir, new int[1], 2049);
        MNISTImageData data = new MNISTImageData(imagesPath, labelsPath, 1, 4);
        assertThrows(IOException.class, data::loadImageData);
    }
}
