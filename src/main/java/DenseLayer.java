/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 */
import java.util.Arrays;
import java.util.Random;

// One fully-connected layer: output = activation(W * input + b).
// Hidden layers use ReLU; the output layer is linear (the network applies softmax on top of it).
// Each layer owns its parameters, their gradients and its Adam optimizer state.
public class DenseLayer {
    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;
    private static final double EPSILON = 1e-8;

    private final int inputSize;
    private final int outputSize;
    private final boolean isOutput; // output layer has no ReLU

    final double[][] weights; // [outputSize][inputSize]
    final double[] biases;
    private final double[][] gradWeights;
    private final double[] gradBiases;
    private final double[][] mWeights, vWeights; // Adam first and second moment estimates
    private final double[] mBiases, vBiases;

    private double[] lastInput;         // input of the last forward() call, needed for backprop
    private final double[] output;      // activations of the last forward() call
    private final double[] inputDelta;  // dLoss/dInput, passed back to the previous layer

    public DenseLayer(int inputSize, int outputSize, boolean isOutput, Random random){
        this.inputSize = inputSize;
        this.outputSize = outputSize;
        this.isOutput = isOutput;
        this.weights = new double[outputSize][inputSize];
        this.biases = new double[outputSize];
        this.gradWeights = new double[outputSize][inputSize];
        this.gradBiases = new double[outputSize];
        this.mWeights = new double[outputSize][inputSize];
        this.vWeights = new double[outputSize][inputSize];
        this.mBiases = new double[outputSize];
        this.vBiases = new double[outputSize];
        this.output = new double[outputSize];
        this.inputDelta = new double[inputSize];

        // He initialization: gaussian with std = sqrt(2 / fanIn), the standard choice for ReLU networks.
        // It keeps the scale of the activations roughly the same from layer to layer.
        double std = Math.sqrt(2.0 / inputSize);
        for(int i = 0; i < outputSize; i++){
            for(int j = 0; j < inputSize; j++){
                weights[i][j] = random.nextGaussian() * std;
            }
        }
    }

    // computes W * input + b, followed by ReLU for hidden layers; the returned array is reused between calls
    public double[] forward(double[] input){
        lastInput = input;
        for(int i = 0; i < outputSize; i++){
            double[] w = weights[i];
            double sum = biases[i];
            for(int j = 0; j < inputSize; j++){
                sum += w[j] * input[j];
            }
            output[i] = (isOutput || sum > 0) ? sum : 0;
        }
        return output;
    }

    // Takes dLoss/dOutput of this layer, accumulates the parameter gradients and returns dLoss/dInput.
    // Must be called right after forward(); the returned array is reused between calls.
    public double[] backward(double[] outputDelta){
        Arrays.fill(inputDelta, 0.0);
        for(int i = 0; i < outputSize; i++){
            if(!isOutput && output[i] <= 0) continue; // ReLU derivative is 0 here
            double delta = outputDelta[i];
            double[] w = weights[i];
            double[] grad = gradWeights[i];
            for(int j = 0; j < inputSize; j++){
                grad[j] += delta * lastInput[j];
                inputDelta[j] += delta * w[j];
            }
            gradBiases[i] += delta;
        }
        return inputDelta;
    }

    public void clearGradients(){
        for(double[] row : gradWeights) Arrays.fill(row, 0.0);
        Arrays.fill(gradBiases, 0.0);
    }

    // one Adam step; stepSize already includes the learning rate and the bias corrections
    public void update(double stepSize){
        for(int i = 0; i < outputSize; i++){
            adamUpdate(weights[i], gradWeights[i], mWeights[i], vWeights[i], stepSize);
        }
        adamUpdate(biases, gradBiases, mBiases, vBiases, stepSize);
    }

    private static void adamUpdate(double[] params, double[] grads, double[] m, double[] v, double stepSize){
        for(int j = 0; j < params.length; j++){
            double g = grads[j];
            m[j] = BETA1 * m[j] + (1 - BETA1) * g;
            v[j] = BETA2 * v[j] + (1 - BETA2) * g * g;
            params[j] -= stepSize * m[j] / (Math.sqrt(v[j]) + EPSILON);
        }
    }

    public int getInputSize(){
        return inputSize;
    }

    public int getOutputSize(){
        return outputSize;
    }

    // gradients are package-private, used by the unit tests
    double[][] getGradWeights(){
        return gradWeights;
    }

    double[] getGradBiases(){
        return gradBiases;
    }
}
