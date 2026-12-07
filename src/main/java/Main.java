/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 */
import java.io.File;
import java.io.IOException;

public class Main {

	// usage: java Main [path/to/mnist/folder]   (defaults to ./data)
	public static void main(String[] args) throws IOException {
		String dataDir = args.length > 0 ? args[0] : "data";

		// Neural Network parameters
		double learningRate = 0.001; // Adam's usual default
		double learningRateDecay = 0.85; // learning rate is multiplied by this after every episode
		int inputSize = 28*28; // images sizes
		int hiddenSize = 256;
		int outputSize = 10; // number of possible labels
		int batchSize = 64; // we split the whole data set into minibatches for efficient training
		int trainingEpisodes = 15; // number of passes over the whole training set
		long seed = 42; // fixed seed so the runs are reproducible

		Network imageClassifierNet = new Network(learningRate, inputSize, hiddenSize, outputSize, seed);

		MNISTImageData trainDataMNIST = new MNISTImageData(
				new File(dataDir, "train-images-idx3-ubyte").getPath(),
				new File(dataDir, "train-labels-idx1-ubyte").getPath(),
				60000, inputSize);
		trainDataMNIST.loadImageData();

		MNISTImageData testDataMNIST = new MNISTImageData(
				new File(dataDir, "t10k-images-idx3-ubyte").getPath(),
				new File(dataDir, "t10k-labels-idx1-ubyte").getPath(),
				10000, inputSize);
		testDataMNIST.loadImageData();

		for(int episode = 0; episode < trainingEpisodes; episode++){
			long start = System.currentTimeMillis();
			double loss = imageClassifierNet.trainEpisode(trainDataMNIST, batchSize);
			double accuracy = imageClassifierNet.test(testDataMNIST);
			System.out.printf("Episode: %2d, lr = %.6f, loss = %.5f, test accuracy = %.2f%% (%.1fs)%n",
					episode + 1, imageClassifierNet.getLearningRate(), loss, 100 * accuracy,
					(System.currentTimeMillis() - start) / 1000.0);
			imageClassifierNet.setLearningRate(imageClassifierNet.getLearningRate() * learningRateDecay);
		}

		double accuracy = imageClassifierNet.test(testDataMNIST);
		System.out.printf("Fraction of correctly predicted images: %.4f%n", accuracy);

		File modelsDir = new File("resources/models");
		modelsDir.mkdirs();
		imageClassifierNet.saveNetworkParameters(modelsDir.getPath() + "/net_params_size" + inputSize
				+ "_" + hiddenSize + "_" + outputSize + "_lr" + learningRate
				+ "_trainEps" + trainingEpisodes + ".txt");
	}
}
