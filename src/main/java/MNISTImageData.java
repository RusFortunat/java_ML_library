/**
 * Reader for the MNIST IDX files. The format is described at http://yann.lecun.com/exdb/mnist/
 * and I followed this example of reading it: https://github.com/turkdogan/mnist-data-reader
 */
import java.io.*;

public class MNISTImageData {
    private static final int IMAGES_MAGIC_NUMBER = 2051;
    private static final int LABELS_MAGIC_NUMBER = 2049;

    private final String imagesPath;
    private final String labelsPath;
    private final int datasetSize;
    private final int imageSize;
    private final double[][] images; // first index for image number and second represents image itself casted onto vector
    private final int[] labels;

    public MNISTImageData(String imagesPath, String labelsPath, int datasetSize, int imageSize){
        this.imagesPath = imagesPath;
        this.labelsPath = labelsPath;
        this.datasetSize = datasetSize;
        this.imageSize = imageSize;
        this.images = new double[datasetSize][imageSize];
        this.labels = new int[datasetSize];
    }

    public void loadImageData() throws IOException{
        try(DataInputStream imageStream = new DataInputStream(new BufferedInputStream(new FileInputStream(imagesPath)));
            DataInputStream labelStream = new DataInputStream(new BufferedInputStream(new FileInputStream(labelsPath)))){

            int magicNumber = imageStream.readInt();
            int numberOfImages = imageStream.readInt();
            int nRows = imageStream.readInt();
            int nCols = imageStream.readInt();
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

    public double[][] getImages(){
        return images;
    }

    public int[] getLabels(){
        return labels;
    }

    public void printImage(int image, int nRows, int nCols){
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
