#pragma once

#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace PathTracer {

// Work that ends between two window frames, for the window's [FrameGap] line: a frame that comes more than
// FrameGapCollapse::kGapLogMs past the GPU time of a path frame that finished in the gap names what ended in that gap
// (a pipeline build, a denoise, a scene activation, a save). Any thread may record. The window takes the events once
// per frame. Only the newest kMaxEvents are kept, so a headless run, which never takes them, holds at most that many.
// Logging only: nothing waits on it or reads it back.
class FrameGapEvents {
public:
    static constexpr size_t kMaxEvents = 64;

    struct Event {
        std::string text;
        bool routine = false;
    };

    __attribute__((format(printf, 1, 2))) static void record(const char* format, ...) {
        va_list args;
        va_start(args, format);
        recordV(false, format, args);
        va_end(args);
    }

    // Routine background work (such as a normal worker denoise): still listed when a gap is logged, but does not
    // count as an ended event for collapsing a run of gaps.
    __attribute__((format(printf, 1, 2))) static void recordRoutine(const char* format, ...) {
        va_list args;
        va_start(args, format);
        recordV(true, format, args);
        va_end(args);
    }

    // Every event recorded since the last call, oldest first.
    static std::vector<Event> takeAll() {
        std::lock_guard<std::mutex> lock(mutex());
        std::deque<Event>& queue = events();
        std::vector<Event> taken(queue.begin(), queue.end());
        queue.clear();
        return taken;
    }

    // Background pipeline builds running now: the lazy integrate loops and the source-feature build. A build that
    // runs through a gap slows the frames without ending in it.
    static void backgroundBuildStarted() { running().fetch_add(1, std::memory_order_relaxed); }
    static void backgroundBuildEnded() { running().fetch_sub(1, std::memory_order_relaxed); }
    static int backgroundBuildsRunning() { return running().load(std::memory_order_relaxed); }

    // Counts one background build for as long as it lives (every exit, an early return included).
    class BackgroundBuild {
    public:
        BackgroundBuild() { backgroundBuildStarted(); }
        ~BackgroundBuild() { backgroundBuildEnded(); }
        BackgroundBuild(const BackgroundBuild&) = delete;
        BackgroundBuild& operator=(const BackgroundBuild&) = delete;
    };

private:
    __attribute__((format(printf, 2, 0))) static void recordV(bool routine, const char* format, va_list args) {
        char text[512];
        std::vsnprintf(text, sizeof(text), format, args);
        std::lock_guard<std::mutex> lock(mutex());
        std::deque<Event>& queue = events();
        queue.push_back(Event{std::string(text), routine});
        while (queue.size() > kMaxEvents) {
            queue.pop_front();
        }
    }

    // The mutex and the queue are never destroyed. A pipeline compile thread that nothing joins can end, and record,
    // while exit() destroys the function-local statics; a destroyed mutex would then throw and abort the app at quit.
    static std::mutex& mutex() {
        static std::mutex* m = new std::mutex;
        return *m;
    }
    static std::deque<Event>& events() {
        static std::deque<Event>* queue = new std::deque<Event>;
        return *queue;
    }
    static std::atomic<int>& running() {
        static std::atomic<int> count{0};
        return count;
    }
};

// Collapse state for the window's [FrameGap] log. A frame is a gap when its spacing exceeds kGapLogMs plus the GPU
// time of a path frame that completed in that gap, so steady GPU-bound frames are not logged as stalls. After
// kLinesPerRun full entries in a run, gaps with no notable ended events (nothing, or only routine events such as a
// normal worker denoise) collapse into one summary per kQuietSummarySeconds, keeping the count and the longest gap.
// A frame that is not a gap ends the run only when kRunEndSeconds have passed since the last gap (and never while a
// path frame is in flight), so a stall that recurs once per path frame, with normal frames between, stays one run. A
// flush also ends the run. The window flushes the pending summary when, for kRunEndSeconds, it accepts no frame and
// sees no path frame in flight; when a scene load or a switch to the procedural scene starts; and at shutdown. So no
// summary is dropped while the process runs to its normal end (a process killed by a signal skips the shutdown
// flush).
struct FrameGapCollapse {
    static constexpr double kGapLogMs = 100.0;
    static constexpr uint32_t kLinesPerRun = 10u;
    static constexpr double kQuietSummarySeconds = 10.0;
    static constexpr double kRunEndSeconds = 2.0;

    enum class Action {
        None,
        LogGap,
        Collapsed,
    };

    struct Summary {
        uint32_t count = 0u;
        double elapsedSeconds = 0.0;
        double longestGapMs = 0.0;
        bool hadRoutineEvents = false;
    };

    struct Decision {
        Action action = Action::None;
        bool hasSummary = false;
        Summary summary{};
        double thresholdMs = kGapLogMs;
    };

    uint32_t run = 0u;
    uint32_t quietCount = 0u;
    double quietMaxMs = 0.0;
    double quietSince = 0.0;
    bool quietHadRoutine = false;
    double lastGapSeconds = 0.0;
    double lastFrameSeconds = 0.0;
    double lastBusySeconds = 0.0;

    // Moves the pending summary, if any, into the decision. lastCountedGapSeconds is the time of the last gap it
    // counts, so the summary's elapsed time spans its gaps and not the frames or the idle time after them.
    void takeSummary(Decision& decision, double lastCountedGapSeconds) {
        if (quietCount == 0u) {
            return;
        }
        decision.hasSummary = true;
        decision.summary.count = quietCount;
        decision.summary.elapsedSeconds =
            (lastCountedGapSeconds > quietSince) ? (lastCountedGapSeconds - quietSince) : 0.0;
        decision.summary.longestGapMs = quietMaxMs;
        decision.summary.hadRoutineEvents = quietHadRoutine;
        quietCount = 0u;
        quietMaxMs = 0.0;
        quietHadRoutine = false;
    }

    Decision observe(double nowSeconds,
                     double gapMs,
                     double completedPathFrameGpuMs,
                     bool pathTraceInFlight,
                     const std::vector<FrameGapEvents::Event>& ended) {
        Decision decision;
        lastFrameSeconds = nowSeconds;
        const double expectedGpuMs = (completedPathFrameGpuMs > 0.0) ? completedPathFrameGpuMs : 0.0;
        decision.thresholdMs = expectedGpuMs + kGapLogMs;

        if (!(gapMs > decision.thresholdMs)) {
            // A frame that is not a gap ends the run only when kRunEndSeconds have passed since the last gap. An
            // interactive UI frame drawn while a path frame is still in flight (~16 ms after its commit) never ends
            // it; nor does the frame after a path frame completes when the window stalls once per path frame (the
            // 200 ms window stalls of the barcelona_pavilion_day runs of #344), so that pattern collapses instead of
            // logging every gap.
            if (!pathTraceInFlight && nowSeconds - lastGapSeconds > kRunEndSeconds) {
                takeSummary(decision, lastGapSeconds);
                run = 0u;
            }
            decision.action = Action::None;
            return decision;
        }

        bool hasNotableEnded = false;
        bool hasRoutineEnded = false;
        for (const FrameGapEvents::Event& event : ended) {
            if (event.routine) {
                hasRoutineEnded = true;
            } else {
                hasNotableEnded = true;
            }
        }

        ++run;
        const double previousGapSeconds = lastGapSeconds;
        lastGapSeconds = nowSeconds;
        if (run > kLinesPerRun && !hasNotableEnded) {
            if (quietCount == 0u) {
                quietSince = nowSeconds;
                quietHadRoutine = false;
            }
            ++quietCount;
            if (gapMs > quietMaxMs) {
                quietMaxMs = gapMs;
            }
            if (hasRoutineEnded) {
                quietHadRoutine = true;
            }
            if (nowSeconds - quietSince >= kQuietSummarySeconds) {
                takeSummary(decision, nowSeconds);
            }
            decision.action = Action::Collapsed;
            return decision;
        }

        takeSummary(decision, previousGapSeconds);
        decision.action = Action::LogGap;
        return decision;
    }

    // Ends the run and returns the pending summary, if any: a scene load or a switch to the procedural scene starts,
    // or the renderer shuts down.
    Decision flush() {
        Decision decision;
        takeSummary(decision, lastGapSeconds);
        run = 0u;
        return decision;
    }

    // drawFrame calls this first, before it may accept a frame. For more than kRunEndSeconds the window accepted no
    // frame and no call saw a path frame in flight (drawFrame returned early, for example while its pipelines were
    // unavailable): ends the run and returns the pending summary, if any. A path frame in flight means the window waits
    // for the GPU, not that it stopped, so idle time counts from the last call that saw one. The call that accepts the
    // frame after a slow path frame completes sees none in flight, but the call before it, a few ms earlier, did; so
    // path frames over kRunEndSeconds keep the run while each window stall lasts under kRunEndSeconds. A window stall
    // over kRunEndSeconds that spans the completion ends the run: drawFrame made no call for that long.
    Decision flushIfIdle(double nowSeconds, bool pathTraceInFlight) {
        if (pathTraceInFlight) {
            lastBusySeconds = nowSeconds;
            return Decision{};
        }
        const double lastActiveSeconds = (lastBusySeconds > lastFrameSeconds) ? lastBusySeconds : lastFrameSeconds;
        if (run == 0u || lastFrameSeconds == 0.0 || nowSeconds - lastActiveSeconds <= kRunEndSeconds) {
            return Decision{};
        }
        return flush();
    }
};

}  // namespace PathTracer
