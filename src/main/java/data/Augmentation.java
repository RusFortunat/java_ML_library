package data;

/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
import java.util.Random;

/**
 * Data augmentation: random small shifts and rotations of the training images.
 *
 * <p>Every time the network sees a training image, it sees a slightly moved/rotated copy of it.
 * A handwritten "7" is still a "7" when written 2 pixels further to the left or a bit tilted, so
 * this effectively gives the network a much larger training set and stops it from memorizing
 * exact pixel positions (overfitting). It's only used during training, never on validation/test images.
 *
 * <p>Used by {@code training.Worker} during training; the ranges are set in Main via {@code training.NetworkConfig}.
 */
public final class Augmentation {
    private final int nRows;
    private final int nCols;
    private final int maxShift;            // pixels, in each direction
    private final double maxRotationRadians;

    /**
     * @param nRows              image height (28 for MNIST)
     * @param nCols              image width (28 for MNIST)
     * @param maxShift           shift by a random whole number of pixels in [-maxShift, maxShift],
     *                           separately along x and y
     * @param maxRotationDegrees rotate by a random angle in [-maxRotationDegrees, maxRotationDegrees]
     */
    public Augmentation(int nRows, int nCols, int maxShift, double maxRotationDegrees){
        this.nRows = nRows;
        this.nCols = nCols;
        this.maxShift = maxShift;
        this.maxRotationRadians = Math.toRadians(maxRotationDegrees);
    }

    /** True if this augmentation changes images at all. */
    public boolean isEnabled(){
        return maxShift > 0 || maxRotationRadians > 0;
    }

    /** Writes a randomly shifted and rotated copy of {@code image} into {@code out}. */
    public void randomTransform(double[] image, double[] out, Random random){
        int dx = maxShift > 0 ? random.nextInt(2 * maxShift + 1) - maxShift : 0;
        int dy = maxShift > 0 ? random.nextInt(2 * maxShift + 1) - maxShift : 0;
        double angle = maxRotationRadians > 0 ? (2 * random.nextDouble() - 1) * maxRotationRadians : 0;
        transform(image, out, nRows, nCols, angle, dx, dy);
    }

    /**
     * Rotates the image by {@code angle} (radians, around its center) and then shifts it by
     * ({@code dx}, {@code dy}) pixels. Pixels that come from outside the image are black (0).
     *
     * <p>It works backwards: for every pixel of the output it asks "where in the original image
     * does this pixel come from?", undoing the shift and the rotation, and reads the original
     * there with bilinear interpolation (a weighted average of the 4 nearest pixels).
     * With angle 0 and whole-number shifts this is an exact pixel shift.
     */
    public static void transform(double[] image, double[] out, int nRows, int nCols, double angle, int dx, int dy){
        double centerRow = (nRows - 1) / 2.0;
        double centerCol = (nCols - 1) / 2.0;
        double cos = Math.cos(angle);
        double sin = Math.sin(angle);
        for(int r = 0; r < nRows; r++){
            for(int c = 0; c < nCols; c++){
                // undo the shift, then undo the rotation (rotate by -angle around the center)
                double y = r - dy - centerRow;
                double x = c - dx - centerCol;
                double srcRow = cos * y - sin * x + centerRow;
                double srcCol = sin * y + cos * x + centerCol;
                out[r * nCols + c] = bilinear(image, nRows, nCols, srcRow, srcCol);
            }
        }
    }

    // value of the image at a fractional position, interpolated from the 4 surrounding pixels
    private static double bilinear(double[] image, int nRows, int nCols, double row, double col){
        int r0 = (int) Math.floor(row);
        int c0 = (int) Math.floor(col);
        double fr = row - r0;
        double fc = col - c0;
        return (1 - fr) * (1 - fc) * pixel(image, nRows, nCols, r0, c0)
                + (1 - fr) * fc * pixel(image, nRows, nCols, r0, c0 + 1)
                + fr * (1 - fc) * pixel(image, nRows, nCols, r0 + 1, c0)
                + fr * fc * pixel(image, nRows, nCols, r0 + 1, c0 + 1);
    }

    private static double pixel(double[] image, int nRows, int nCols, int r, int c){
        if(r < 0 || r >= nRows || c < 0 || c >= nCols) return 0; // outside the image: black
        return image[r * nCols + c];
    }
}
