/**
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package data;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Random;
import org.junit.jupiter.api.Test;

/** Tests of the image shifts and rotations used for data augmentation. */
class AugmentationTest {

    // 3x3 image with a single bright pixel at (row, col)
    private static double[] dot(int row, int col){
        double[] image = new double[9];
        image[row * 3 + col] = 1.0;
        return image;
    }

    @Test
    void noShiftNoRotationKeepsTheImage(){
        double[] image = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9};
        double[] out = new double[9];
        Augmentation.transform(image, out, 3, 3, 0.0, 0, 0);
        assertArrayEquals(image, out, 1e-12);
    }

    @Test
    void shiftMovesPixelsAndFillsWithBlack(){
        double[] out = new double[9];
        Augmentation.transform(dot(1, 1), out, 3, 3, 0.0, 1, 0); // one pixel to the right
        assertArrayEquals(dot(1, 2), out, 1e-12);

        Augmentation.transform(dot(0, 0), out, 3, 3, 0.0, 0, 1); // one pixel down
        assertArrayEquals(dot(1, 0), out, 1e-12);

        Augmentation.transform(dot(1, 2), out, 3, 3, 0.0, 1, 0); // pushed out of the image
        assertArrayEquals(new double[9], out, 1e-12);
    }

    @Test
    void quarterTurnRotatesAroundTheCenter(){
        double[] out = new double[9];
        Augmentation.transform(dot(0, 1), out, 3, 3, Math.PI / 2, 0, 0);
        double sum = 0;
        for(double v : out) sum += v;
        assertEquals(1.0, sum, 1e-9);           // the dot is still there, just moved
        assertEquals(0.0, out[1], 1e-9);        // not at its old place
        assertEquals(1.0, out[1 * 3 + 0] + out[1 * 3 + 2], 1e-9); // it went to the middle row, left or right
    }

    @Test
    void randomTransformStaysWithinTheRange(){
        Augmentation augmentation = new Augmentation(5, 5, 1, 0);
        double[] image = new double[25];
        image[2 * 5 + 2] = 1.0; // dot in the center
        double[] out = new double[25];
        Random random = new Random(1);
        for(int trial = 0; trial < 50; trial++){
            augmentation.randomTransform(image, out, random);
            for(int r = 0; r < 5; r++){
                for(int c = 0; c < 5; c++){
                    if(out[r * 5 + c] > 0){
                        assertTrue(Math.abs(r - 2) <= 1 && Math.abs(c - 2) <= 1, "moved too far: " + r + "," + c);
                    }
                }
            }
        }
        assertFalse(new Augmentation(5, 5, 0, 0).isEnabled());
        assertTrue(augmentation.isEnabled());
    }
}
