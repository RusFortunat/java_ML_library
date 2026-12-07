/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 */
import java.io.File;
import java.io.IOException;

public class Main {

	// usage: java Main [path/to/mnist/folder]   (overrides dataDir below)
	public static void main(String[] args) throws IOException {
		// ---------------- configuration ----------------
		String dataDir = args.length > 0 ? args[0] : "data"; // folder with the four uncompressed MNIST files
		String modelsDir = "resources/models";               // where the trained network is saved
		int trainDatasetSize = 60000;
		int testDatasetSize = 10000;

		// network structure: input size, hidden layer sizes..., output size
		int[] layerSizes = {28*28, 512, 256, 10};

		double learningRate = 0.001;     // Adam's usual default
		double learningRateDecay = 0.85; // learning rate is multiplied by this after every episode
		int batchSize = 64;              // we split the whole data set into minibatches for efficient training
		int trainingEpisodes = 15;       // number of passes over the whole training set
		long seed = 42;                  // fixed seed so the runs are reproducible
		// -----------------------------------------------

		int inputSize = layerSizes[0];
		MNISTImageData trainDataMNIST = new MNISTImageData(
				new File(dataDir, "train-images-idx3-ubyte").getPath(),
				new File(dataDir, "train-labels-idx1-ubyte").getPath(),
				trainDatasetSize, inputSize);
		trainDataMNIST.loadImageData();

		MNISTImageData testDataMNIST = new MNISTImageData(
				new File(dataDir, "t10k-images-idx3-ubyte").getPath(),
				new File(dataDir, "t10k-labels-idx1-ubyte").getPath(),
				testDatasetSize, inputSize);
		testDataMNIST.loadImageData();

		Network imageClassifierNet = new Network(learningRate, seed, layerSizes);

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

		StringBuilder sizes = new StringBuilder();
		for(int size : layerSizes) sizes.append(sizes.length() > 0 ? "_" : "").append(size);
		new File(modelsDir).mkdirs();
		String modelFile = modelsDir + "/net_params_size" + sizes + "_lr" + learningRate
				+ "_trainEps" + trainingEpisodes + ".txt";
		imageClassifierNet.saveNetworkParameters(modelFile);
		System.out.println("Network parameters saved to " + modelFile);
	}
}
