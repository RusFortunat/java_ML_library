/**
 * @author Claude Opus 5.5 (Anthropic), https://www.anthropic.com/claude
 */
package training;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

/** Tests of the learning-rate schedules. */
class LearningRateScheduleTest {

    @Test
    void warmupGrowsLinearlyThenCosineDecaysToTheMinimum(){
        LearningRateSchedule schedule = LearningRateSchedule.warmupCosine(1.0, 0.1, 10, 110);
        assertEquals(0.1, schedule.learningRate(0), 1e-12);   // 1/10 of the way through the warmup
        assertEquals(0.5, schedule.learningRate(4), 1e-12);
        assertEquals(1.0, schedule.learningRate(10), 1e-12);  // peak right after the warmup
        assertEquals(0.55, schedule.learningRate(60), 1e-12); // halfway through the decay: (max + min) / 2
        assertEquals(0.1, schedule.learningRate(110), 1e-12); // minimum at the end
        assertEquals(0.1, schedule.learningRate(500), 1e-12); // and it stays there
        for(long step = 11; step <= 110; step++){
            assertTrue(schedule.learningRate(step) <= schedule.learningRate(step - 1), "not decreasing at " + step);
        }
    }

    @Test
    void exponentialDecayChangesOncePerEpoch(){
        LearningRateSchedule schedule = LearningRateSchedule.exponentialDecay(1.0, 0.5, 10);
        assertEquals(1.0, schedule.learningRate(9), 0.0);
        assertEquals(0.5, schedule.learningRate(10), 0.0);
        assertEquals(0.25, schedule.learningRate(25), 0.0);
    }

    @Test
    void constantNeverChanges(){
        LearningRateSchedule schedule = LearningRateSchedule.constant(0.003);
        assertEquals(0.003, schedule.learningRate(0), 0.0);
        assertEquals(0.003, schedule.learningRate(1_000_000), 0.0);
    }
}
