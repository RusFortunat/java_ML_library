package data;

/**
 * Reader for the MNIST IDX files. The format is described at http://yann.lecun.com/exdb/mnist/
 * and I followed this example of reading it: https://github.com/turkdogan/mnist-data-reader
 *
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
import java.io.*;
import java.util.Arrays;

/**
 * A set of MNIST images and their labels, kept in memory.
 *
 * <p>Each image is a vector of nRows*nCols pixel values scaled to [0, 1]. Create it with the file
 * paths and call {@link #loadImageData()}; {@link #subset} cuts out a part of it, which Main
 * uses to split a validation set off the training set.
 */
public class MNISTImageData {
    private static final int IMAGES_MAGIC_NUMBER = 2051;
    private static final int LABELS_MAGIC_NUMBER = 2049;

    private final String imagesPath;
    private final String labelsPath;
    private final int datasetSize;
    private final int imageSize;
    private double[][] images; // first index for image number and second represents image itself casted onto vector
    private int[] labels;
    private int nRows; // image height and width, known after loading
    private int nCols;

    public MNISTImageData(String imagesPath, String labelsPath, int datasetSize, int imageSize){
        this.imagesPath = imagesPath;
        this.labelsPath = labelsPath;
        this.datasetSize = datasetSize;
        this.imageSize = imageSize;
        this.images = new double[datasetSize][imageSize];
        this.labels = new int[datasetSize];
    }

    // used by subset(): a dataset made of already loaded images
    private MNISTImageData(double[][] images, int[] labels, int nRows, int nCols){
        this.imagesPath = null;
        this.labelsPath = null;
        this.datasetSize = images.length;
        this.imageSize = nRows * nCols;
        this.images = images;
        this.labels = labels;
        this.nRows = nRows;
        this.nCols = nCols;
    }

    /** Reads the first datasetSize images and labels from the IDX files, checking that they match. */
    public void loadImageData() throws IOException{
        try(DataInputStream imageStream = new DataInputStream(new BufferedInputStream(new FileInputStream(imagesPath)));
            DataInputStream labelStream = new DataInputStream(new BufferedInputStream(new FileInputStream(labelsPath)))){

            int magicNumber = imageStream.readInt();
            int numberOfImages = imageStream.readInt();
            nRows = imageStream.readInt();
            nCols = imageStream.readInt();
            if(magicNumber != IMAGES_MAGIC_NUMBER){
                throw new IOException(imagesPath + " is not an MNIST images file (magic number " + magicNumber + ")");
            }
            if(nRows * nCols != imageSize){
                throw new IOException("Images are " + nRows + "x" + nCols + ", expected " + imageSize + " pixels");
            }

            int labelMagicNumber = labelStream.readInt();
            int numberOfLabels = labelStream.readInt();
            if(labelMagicNumber != LABELS_MAGIC_NUMBER){
                throw new IOException(labelsPath + " is not an MNIST labels file (magic number " + labelMagicNumber + ")");
            }
            if(numberOfImages < datasetSize || numberOfLabels < datasetSize){
                throw new IOException("Requested " + datasetSize + " images, but the files contain "
                        + numberOfImages + " images and " + numberOfLabels + " labels");
            }

            byte[] pixels = new byte[imageSize];
            for(int i = 0; i < datasetSize; i++) {
                labels[i] = labelStream.readUnsignedByte();
                imageStream.readFully(pixels);
                for(int p = 0; p < imageSize; p++){
                    images[i][p] = (pixels[p] & 0xFF) / 255.0;
                }
            }
        }
    }

    /**
     * Images {@code from..to-1} as a new dataset. The image arrays are shared, not copied.
     * Main uses it to split the training set: e.g. subset(0, 55000) for training and
     * subset(55000, 60000) as the validation set.
     */
    public MNISTImageData subset(int from, int to){
        if(from < 0 || to > images.length || from >= to){
            throw new IllegalArgumentException("Invalid range " + from + ".." + to + " of " + images.length + " images");
        }
        return new MNISTImageData(Arrays.copyOfRange(images, from, to), Arrays.copyOfRange(labels, from, to), nRows, nCols);
    }

    public double[][] getImages(){
        return images;
    }

    public int[] getLabels(){
        return labels;
    }

    public int size(){
        return images.length;
    }

    public int getNRows(){
        return nRows;
    }

    public int getNCols(){
        return nCols;
    }

    public void printImage(int image){
        System.out.println("Image: " + image + ", label: " + labels[image]);
        for(int row = 0; row < nRows; row++){
            for(int col = 0; col < nCols; col++){
                System.out.print(images[image][row*nCols + col] > 0.5 ? '#' : '.');
            }
            System.out.print("\n");
        }
        System.out.println("");
    }
}
