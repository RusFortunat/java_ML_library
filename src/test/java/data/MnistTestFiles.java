/**
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package data;

import java.io.DataOutputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Random;

/** Test helper: writes small datasets as MNIST IDX files, so tests can load them like the real data. */
public final class MnistTestFiles {
    private MnistTestFiles(){ }

    /** Writes the images and labels as IDX files into {@code dir} and loads them back. */
    public static MNISTImageData writeAndLoad(Path dir, byte[][] images, int[] labels, int nRows, int nCols) throws IOException{
        String imagesPath = writeImages(dir, images, nRows, nCols, 2051);
        String labelsPath = writeLabels(dir, labels, 2049);
        MNISTImageData data = new MNISTImageData(imagesPath, labelsPath, images.length, nRows * nCols);
        data.loadImageData();
        return data;
    }

    /**
     * 200 tiny 4x4 "images" of 4 classes: class k has bright pixels in row k, the rest is noise.
     * Easy enough that a small network learns it perfectly in a few seconds.
     */
    public static MNISTImageData smallDataset(Path dir) throws IOException{
        int imageSize = 16, datasetSize = 200;
        Random random = new Random(7);
        byte[][] images = new byte[datasetSize][imageSize];
        int[] labels = new int[datasetSize];
        for(int n = 0; n < datasetSize; n++){
            labels[n] = n % 4;
            for(int p = 0; p < imageSize; p++){
                boolean bright = p / 4 == labels[n];
                images[n][p] = (byte) (bright ? 200 + random.nextInt(56) : random.nextInt(80));
            }
        }
        return writeAndLoad(dir, images, labels, 4, 4);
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
}
