/**
 * @author RusFortunat, i.e., Ruslan Mukhamadiarov
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.IntConsumer;

/**
 * A small wrapper around a thread pool: runs a numbered set of tasks in parallel and waits for them.
 *
 * <p>With one thread it simply runs the tasks one after the other, without a pool. Close it when
 * done (Trainer does that in its own close()).
 */
public class ParallelRunner implements AutoCloseable {
    private final int numThreads;
    private final ExecutorService pool; // null when single-threaded

    public ParallelRunner(int numThreads){
        if(numThreads < 1) throw new IllegalArgumentException("Need at least one thread");
        this.numThreads = numThreads;
        this.pool = numThreads == 1 ? null : Executors.newFixedThreadPool(numThreads, runnable -> {
            Thread thread = new Thread(runnable, "training-worker");
            thread.setDaemon(true); // don't keep the program alive if close() is forgotten
            return thread;
        });
    }

    public int getNumThreads(){
        return numThreads;
    }

    /** Runs {@code task(0) .. task(taskCount-1)} on the pool and waits until all of them are done. */
    public void parallelFor(int taskCount, IntConsumer task){
        if(pool == null){
            for(int i = 0; i < taskCount; i++) task.accept(i);
            return;
        }
        List<Future<?>> futures = new ArrayList<>(taskCount);
        for(int i = 0; i < taskCount; i++){
            int taskIndex = i;
            futures.add(pool.submit(() -> task.accept(taskIndex)));
        }
        try{
            for(Future<?> future : futures) future.get();
        }catch(InterruptedException e){
            Thread.currentThread().interrupt();
            throw new RuntimeException("Interrupted while waiting for worker threads", e);
        }catch(ExecutionException e){
            throw new RuntimeException("A worker thread failed", e.getCause());
        }
    }

    /**
     * Start of part {@code part} when {@code total} items are cut into {@code parts} nearly equal,
     * contiguous parts; part p covers {@code partStart(total, parts, p) .. partStart(total, parts, p+1)-1}.
     */
    public static int partStart(int total, int parts, int part){
        return (int) ((long) total * part / parts);
    }

    @Override
    public void close(){
        if(pool != null) pool.shutdown();
    }
}
