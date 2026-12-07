/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
import data.MNISTImageData;
import java.io.File;
import java.io.IOException;
import network.ModelIO;
import network.Network;
import training.NetworkConfig;
import training.Trainer;

/**
 * Trains a network on MNIST and saves it. All settings are in the configuration block below.
 *
 * <p>What happens:
 * <ol>
 *   <li>the training images are split into a training set and a validation set; the validation
 *       set picks the best epoch, the test set is only used for the final score;</li>
 *   <li>{@link Trainer#train} trains the network epoch by epoch and keeps the parameters of the
 *       epoch with the best validation accuracy (stopping early if it doesn't improve any more);</li>
 *   <li>the result is scored on the test set and saved to modelsDir.</li>
 * </ol>
 *
 * <p>usage: {@code java Main [path/to/mnist/folder]} (overrides dataDir below)
 */
public class Main {

	public static void main(String[] args) throws IOException {
		// ======================== configuration ========================
		// data
		String dataDir = args.length > 0 ? args[0] : "data"; // folder with the four uncompressed MNIST files
		String modelsDir = "resources/models";               // where the trained network is saved
		int trainDatasetSize = 60000;
		int testDatasetSize = 10000;
		int validationSize = 5000;   // the last validationSize training images are held out for validation

		NetworkConfig config = new NetworkConfig();
		// network structure: input size, hidden layer sizes..., output size
		config.layerSizes = new int[]{28*28, 512, 256, 10};

		// optimizer and learning-rate schedule (warmup + cosine decay, see LearningRateSchedule)
		config.maxLearningRate = 0.001;   // reached at the end of the warmup
		config.minLearningRate = 1e-5;    // reached at the end of training
		config.warmupEpisodes = 1;
		config.batchSize = 128;           // number of images per optimizer step
		config.trainingEpisodes = 40;     // maximum number of passes over the training set
		config.earlyStoppingPatience = 10; // stop if validation accuracy hasn't improved for this many epochs (0 = never)

		// regularization (against overfitting)
		config.dropoutRate = 0.2;         // fraction of hidden neurons dropped at random during training (0 = off)
		config.weightDecay = 0.01;        // AdamW weight decay (0 = off)
		config.maxShiftPixels = 2;        // data augmentation: random shift of training images by up to this many pixels
		config.maxRotationDegrees = 10;   // data augmentation: random rotation of training images (0 = off)

		// other
		// threads: every thread keeps its own copy of all gradients, which are summed after each minibatch,
		// so beyond ~8 threads memory traffic outweighs the gain (on 24 cores: 4 threads 5.2s/epoch, 24 threads 14.4s).
		// Results are reproducible for a fixed number of threads.
		config.numThreads = Math.min(8, Runtime.getRuntime().availableProcessors());
		config.seed = 42;                 // fixed seed so the runs are reproducible
		// ===============================================================

		int inputSize = config.layerSizes[0];
		MNISTImageData fullTrainData = new MNISTImageData(
				new File(dataDir, "train-images-idx3-ubyte").getPath(),
				new File(dataDir, "train-labels-idx1-ubyte").getPath(),
				trainDatasetSize, inputSize);
		fullTrainData.loadImageData();
		MNISTImageData trainData = fullTrainData.subset(0, trainDatasetSize - validationSize);
		MNISTImageData validationData = fullTrainData.subset(trainDatasetSize - validationSize, trainDatasetSize);

		MNISTImageData testData = new MNISTImageData(
				new File(dataDir, "t10k-images-idx3-ubyte").getPath(),
				new File(dataDir, "t10k-labels-idx1-ubyte").getPath(),
				testDatasetSize, inputSize);
		testData.loadImageData();

		System.out.println("Config: " + config);
		System.out.printf("Training on %d images, validating on %d%n", trainData.size(), validationData.size());

		Network network = new Network(config.layerSizes, config.seed);
		try(Trainer trainer = new Trainer(network, config)){
			Trainer.Result result = trainer.train(trainData, validationData);
			double testAccuracy = trainer.evaluate(testData);
			System.out.printf("Best episode: %d (validation accuracy %.2f%%)%n",
					result.bestEpisode, 100 * result.bestValidationAccuracy);
			System.out.printf("Fraction of correctly predicted test images: %.4f%n", testAccuracy);

			StringBuilder sizes = new StringBuilder();
			for(int size : config.layerSizes) sizes.append(sizes.length() > 0 ? "_" : "").append(size);
			new File(modelsDir).mkdirs();
			String modelFile = modelsDir + "/net_params_size" + sizes + "_lr" + config.maxLearningRate
					+ "_trainEps" + config.trainingEpisodes + "_augmented.txt";
			ModelIO.save(network, testAccuracy, modelFile);
			System.out.println("Network parameters saved to " + modelFile);
		}
	}
}
