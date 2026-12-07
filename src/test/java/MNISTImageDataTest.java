import static org.junit.jupiter.api.Assertions.*;

import java.io.DataOutputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class MNISTImageDataTest {

    @TempDir
    Path tempDir;

    // writes the images and labels as MNIST IDX files and loads them back
    static MNISTImageData writeAndLoad(Path dir, byte[][] images, int[] labels, int nRows, int nCols) throws IOException{
        String imagesPath = writeImages(dir, images, nRows, nCols, 2051);
        String labelsPath = writeLabels(dir, labels, 2049);
        MNISTImageData data = new MNISTImageData(imagesPath, labelsPath, images.length, nRows * nCols);
        data.loadImageData();
        return data;
    }

    static String writeImages(Path dir, byte[][] images, int nRows, int nCols, int magicNumber) throws IOException{
        String path = dir.resolve("images-idx3-ubyte").toString();
        try(DataOutputStream out = new DataOutputStream(new FileOutputStream(path))){
            out.writeInt(magicNumber);
            out.writeInt(images.length);
            out.writeInt(nRows);
            out.writeInt(nCols);
            for(byte[] image : images) out.write(image);
        }
        return path;
    }

    static String writeLabels(Path dir, int[] labels, int magicNumber) throws IOException{
        String path = dir.resolve("labels-idx1-ubyte").toString();
        try(DataOutputStream out = new DataOutputStream(new FileOutputStream(path))){
            out.writeInt(magicNumber);
            out.writeInt(labels.length);
            for(int label : labels) out.writeByte(label);
        }
        return path;
    }

    @Test
    void loadsPixelsScaledToUnitRangeAndLabels() throws IOException{
        byte[][] images = {
                {0, (byte) 255, (byte) 128, 1},
                {(byte) 255, 0, 0, 0},
        };
        int[] labels = {7, 3};
        MNISTImageData data = writeAndLoad(tempDir, images, labels, 2, 2);

        assertArrayEquals(new int[]{7, 3}, data.getLabels());
        assertArrayEquals(new double[]{0, 1, 128 / 255.0, 1 / 255.0}, data.getImages()[0], 1e-12);
        assertArrayEquals(new double[]{1, 0, 0, 0}, data.getImages()[1], 1e-12);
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
