// O69: window [FrameGap] logging threshold and collapse rules (include/renderer/FrameGapEvents.h).
// Verifies that:
// 1. Steady GPU-bound heavy frames (e.g. pavilion 250 ms, zero_day 450 ms) with interleaved interactive UI frames and
//    routine worker denoises are not logged as frame gaps.
// 2. Real stalls exceeding GPU + 100 ms (or > 100 ms when no path frame completed) are logged.
// 3. Routine worker-denoise events do not break the collapse of a run of gaps after kLinesPerRun, and the 10 s summary
//    keeps the count and the longest gap even when interactive UI frames interleave between slow path frames.
// 4. Notable events (pipeline builds, waits, scene activations, saves, denoise failures, new filters) still break the
//    collapse and flush any pending summary.
// 5. A frame that is not a gap ends the run only when kRunEndSeconds have passed since the last gap, so a stall that
//    recurs once per path frame with normal frames between (the loaded pavilion run of #344) collapses instead of
//    logging every gap. A flush also ends the run.
// 6. A pending summary is not lost: flush (scene load, procedural switch, shutdown) and flushIfIdle (for
//    kRunEndSeconds no accepted frame and no path frame in flight) return it and end the run. These test the two
//    functions; their call sites in src/MetalRenderer.mm are not reached here.
// 7. Path frames that take over kRunEndSeconds, with a window stall under kRunEndSeconds in each, collapse when the
//    calls come in drawFrame's order (flushIfIdle at every call, observe after it when the call accepts a frame).

#include "renderer/FrameGapEvents.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using PathTracer::FrameGapCollapse;
using PathTracer::FrameGapEvents;

int gFailures = 0;

void Check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++gFailures;
    }
}

void TestEventsQueue() {
    (void)FrameGapEvents::takeAll();
    FrameGapEvents::recordRoutine("worker denoise on the %s device in %.0f ms (%ux%u%s)", "Metal", 85.0, 2560u, 1440u,
                                  "");
    FrameGapEvents::record("worker denoise on the %s device in %.0f ms (%ux%u%s%s)", "Metal", 620.0, 2560u, 1440u,
                           ", new filter", "");
    FrameGapEvents::record("worker denoise on the %s device in %.0f ms (%ux%u%s%s)", "CPU", 12.0, 2560u, 1440u, "",
                           ", failed");
    const std::vector<FrameGapEvents::Event> taken = FrameGapEvents::takeAll();
    Check(taken.size() == 3u, "takeAll returns all 3 recorded events");
    if (taken.size() == 3u) {
        Check(taken[0].routine, "routine worker denoise has routine=true");
        Check(taken[0].text == "worker denoise on the Metal device in 85 ms (2560x1440)",
              "routine worker denoise text formatted");
        Check(!taken[1].routine, "new-filter worker denoise has routine=false");
        Check(taken[1].text == "worker denoise on the Metal device in 620 ms (2560x1440, new filter)",
              "new-filter worker denoise text formatted");
        Check(!taken[2].routine, "failed worker denoise has routine=false");
        Check(taken[2].text == "worker denoise on the CPU device in 12 ms (2560x1440, failed)",
              "failed worker denoise text formatted");
    }
    Check(FrameGapEvents::takeAll().empty(), "takeAll drains the queue");
}

void TestSteadyGpuBoundSceneLogsNothing() {
    FrameGapCollapse collapse{};
    const std::vector<FrameGapEvents::Event> routineDenoise = {
        FrameGapEvents::Event{"worker denoise on the Metal device in 140 ms (2560x1440)", true},
    };
    double t = 0.0;
    uint32_t logged = 0u;
    uint32_t summaries = 0u;
    // Simulate 60 s of steady zero_day frames (~450 ms GPU) interleaved with 16.7 ms interactive UI frames.
    for (uint32_t frame = 0u; frame < 130u; ++frame) {
        t += 0.450;
        const auto dPath = collapse.observe(t, 455.0, 450.0, false, (frame % 8u == 0u) ? routineDenoise
                                                                                       : std::vector<FrameGapEvents::Event>{});
        if (dPath.action == FrameGapCollapse::Action::LogGap) {
            ++logged;
        }
        if (dPath.hasSummary) {
            ++summaries;
        }
        t += 0.0167;
        const auto dUi = collapse.observe(t, 16.7, 0.0, true, {});
        if (dUi.action == FrameGapCollapse::Action::LogGap) {
            ++logged;
        }
        if (dUi.hasSummary) {
            ++summaries;
        }
    }
    Check(logged == 0u, "steady 450 ms GPU-bound frames produce zero gap logs");
    Check(summaries == 0u, "steady 450 ms GPU-bound frames produce zero summaries");

    // A single slow denoise stall right after steady frames (> 450 + 100 ms) still logs.
    t += 0.720;
    const auto dSlowDenoise = collapse.observe(t, 720.0, 450.0, false, routineDenoise);
    Check(dSlowDenoise.action == FrameGapCollapse::Action::LogGap,
          "slow denoise stall exceeding GPU + 100 ms after steady frames logs");
}

void TestStallWithoutPathFrameUses100MsThreshold() {
    FrameGapCollapse collapse{};
    // Scene load or pipeline wait during UI-only frames: no path frame completed (completedPathFrameGpuMs == 0).
    const std::vector<FrameGapEvents::Event> waitEvent = {
        FrameGapEvents::Event{"waited 0.3 s for integrate_hw (base pipelines, library 1)", false},
    };
    const auto dWait = collapse.observe(5.0, 260.0, 0.0, false, waitEvent);
    Check(dWait.action == FrameGapCollapse::Action::LogGap,
          "260 ms stall with no completed path frame logs (threshold 100 ms)");
    Check(std::fabs(dWait.thresholdMs - 100.0) < 1e-6, "threshold without path frame is 100 ms");
}

void TestCollapseWithRoutineDenoisesAndInterleavedUiFrames() {
    FrameGapCollapse collapse{};
    const std::vector<FrameGapEvents::Event> routineDenoise = {
        FrameGapEvents::Event{"worker denoise on the Metal device in 90 ms (2560x1440)", true},
    };
    const std::vector<FrameGapEvents::Event> empty{};

    double t = 100.0;
    uint32_t loggedFirstTen = 0u;
    // First 10 path frames with persistent 150 ms extra stall (gap 600 ms vs 450 ms GPU) all log,
    // even with 16.7 ms interactive UI frames between them.
    for (uint32_t i = 0u; i < FrameGapCollapse::kLinesPerRun; ++i) {
        t += 0.600;
        const auto dPath = collapse.observe(t, 600.0, 450.0, false, routineDenoise);
        if (dPath.action == FrameGapCollapse::Action::LogGap) {
            ++loggedFirstTen;
        }
        Check(!dPath.hasSummary, "no summary during first kLinesPerRun gaps");
        t += 0.0167;
        const auto dUi = collapse.observe(t, 16.7, 0.0, true, empty);
        Check(dUi.action == FrameGapCollapse::Action::None, "interactive UI frame is not a gap");
        Check(!dUi.hasSummary, "interactive UI frame does not flush summary");
    }
    Check(loggedFirstTen == FrameGapCollapse::kLinesPerRun, "first kLinesPerRun stalling path frames all log");

    // Next 20 stalling path frames (~12.3 s) with routine denoises must collapse into a 10 s summary
    // keeping count and longest gap.
    uint32_t collapsedLogs = 0u;
    uint32_t summaryCount = 0u;
    uint32_t summarizedFrames = 0u;
    double summaryLongestMs = 0.0;
    bool summarySawRoutine = false;
    for (uint32_t i = 0u; i < 20u; ++i) {
        const double gapMs = (i == 7u) ? 745.0 : 610.0;
        t += gapMs * 0.001;
        const auto dPath = collapse.observe(t, gapMs, 450.0, false, (i % 2u == 0u) ? routineDenoise : empty);
        if (dPath.action == FrameGapCollapse::Action::LogGap) {
            ++collapsedLogs;
        }
        if (dPath.hasSummary) {
            ++summaryCount;
            summarizedFrames += dPath.summary.count;
            if (dPath.summary.longestGapMs > summaryLongestMs) {
                summaryLongestMs = dPath.summary.longestGapMs;
            }
            summarySawRoutine = summarySawRoutine || dPath.summary.hadRoutineEvents;
        }
        t += 0.0167;
        const auto dUi = collapse.observe(t, 16.7, 0.0, true, empty);
        Check(!dUi.hasSummary, "interactive UI frame does not break collapsed summary window");
    }
    Check(collapsedLogs == 0u, "routine worker denoises do not break collapse");
    Check(summaryCount == 1u, "one 10 s summary emitted during ~12.3 s of collapsed stalls");
    Check(summarizedFrames >= 16u && summarizedFrames <= 18u, "10 s summary reports collapsed frame count");
    Check(std::fabs(summaryLongestMs - 745.0) < 1e-6, "10 s summary keeps longest gap (745 ms)");
    Check(summarySawRoutine, "10 s summary records that routine denoises occurred");

    // A notable event (pipeline wait) during the collapsed run flushes the remaining summary and logs the gap.
    const std::vector<FrameGapEvents::Event> pipelineWait = {
        FrameGapEvents::Event{"waited 1.2 s for integrate_sw (base pipelines, library 1)", false},
    };
    t += 1.200;
    const auto dNotable = collapse.observe(t, 1200.0, 0.0, false, pipelineWait);
    Check(dNotable.hasSummary, "notable event flushes pending collapsed gaps");
    Check(dNotable.summary.count == (20u - summarizedFrames), "flushed summary accounts for remaining collapsed gaps");
    Check(dNotable.action == FrameGapCollapse::Action::LogGap, "notable event breaks collapse and logs");

    // A failure event (failed worker denoise) also breaks collapse.
    const std::vector<FrameGapEvents::Event> denoiseFailure = {
        FrameGapEvents::Event{"worker denoise on the Metal device in 15 ms (2560x1440, failed)", false},
    };
    t += 0.620;
    const auto dFailure = collapse.observe(t, 620.0, 450.0, false, denoiseFailure);
    Check(dFailure.action == FrameGapCollapse::Action::LogGap, "denoise failure breaks collapse and logs");

    // Collapse resumes on the next routine-only gap. Normal path frames within kRunEndSeconds of that gap keep the
    // run; the first normal frame more than kRunEndSeconds after it flushes the summary and resets the run.
    t += 0.630;
    const auto dQuiet = collapse.observe(t, 630.0, 450.0, false, routineDenoise);
    Check(dQuiet.action == FrameGapCollapse::Action::Collapsed, "collapse resumes after notable event");
    uint32_t keptFrames = 0u;
    FrameGapCollapse::Decision dRecovered{};
    for (uint32_t i = 0u; i < 5u; ++i) {
        t += 0.450;
        const auto dNormal = collapse.observe(t, 450.0, 450.0, false, empty);
        Check(dNormal.action == FrameGapCollapse::Action::None, "recovered path frame is not a gap");
        if (dNormal.hasSummary) {
            dRecovered = dNormal;
            break;
        }
        ++keptFrames;
    }
    Check(keptFrames == 4u, "normal path frames within kRunEndSeconds of the last gap keep the run");
    Check(dRecovered.hasSummary && dRecovered.summary.count == 1u &&
              std::fabs(dRecovered.summary.longestGapMs - 630.0) < 1e-6,
          "recovered path frame flushes remaining collapsed summary with count and longest gap");
    Check(collapse.run == 0u, "recovered path frame resets gap run counter");
}

// The loaded pavilion window run of #344 (E_pav_w, 14 Dec 2026): the window thread stalls about 198 ms once per path
// frame while that path frame (GPU about 264 ms) is still in flight, so no path frame completes in the gap and the
// threshold is 100 ms. The path frame completes about 70 ms after the gap, in a normal frame with no path frame in
// flight. That frame used to end the run, so all 125 gaps of the 60 s run logged in full.
void TestRecurringStallPerPathFrameCollapses() {
    FrameGapCollapse collapse{};
    const std::vector<FrameGapEvents::Event> empty{};
    double t = 500.0;
    uint32_t gaps = 0u;
    uint32_t logged = 0u;
    uint32_t summaries = 0u;
    uint32_t summarized = 0u;
    double longestMs = 0.0;
    auto tally = [&](const FrameGapCollapse::Decision& d) {
        if (d.action == FrameGapCollapse::Action::LogGap) {
            ++logged;
        }
        if (d.hasSummary) {
            ++summaries;
            summarized += d.summary.count;
            longestMs = (d.summary.longestGapMs > longestMs) ? d.summary.longestGapMs : longestMs;
        }
    };
    while (t < 560.0) {
        t += 0.198;
        const auto dGap = collapse.observe(t, 198.0, 0.0, true, empty);
        Check(dGap.action != FrameGapCollapse::Action::None, "198 ms stall with no completed path frame is a gap");
        ++gaps;
        tally(dGap);
        t += 0.070;
        const auto dCompleted = collapse.observe(t, 70.0, 264.0, false, empty);
        Check(dCompleted.action == FrameGapCollapse::Action::None && !dCompleted.hasSummary && collapse.run > 0u,
              "the frame in which the path frame completes keeps the run");
        t += 0.004;
        const auto dNext = collapse.observe(t, 4.0, 0.0, false, empty);
        Check(dNext.action == FrameGapCollapse::Action::None && !dNext.hasSummary && collapse.run > 0u,
              "the frame that commits the next path frame keeps the run");
    }
    Check(gaps >= 200u, "60 s of a 272 ms cycle gives over 200 gaps");
    Check(logged == FrameGapCollapse::kLinesPerRun, "only the first kLinesPerRun recurring stalls log in full");
    Check(summaries >= 5u && summaries <= 6u, "about one summary per 10 s while the stalls recur");
    Check(std::fabs(longestMs - 198.0) < 1e-6, "summaries keep the longest gap (198 ms)");

    // The window then accepts no frame. Idle time counts from the last frame or from the last call that saw a path
    // frame in flight, whichever is later; the rest is flushed kRunEndSeconds after it.
    const uint32_t runBeforeIdle = collapse.run;
    Check(!collapse.flushIfIdle(t + 1.0, false).hasSummary && collapse.run == runBeforeIdle,
          "no idle flush within kRunEndSeconds of the last frame");
    Check(!collapse.flushIfIdle(t + 1.5, true).hasSummary && collapse.run == runBeforeIdle,
          "no idle flush while a path frame is in flight");
    Check(!collapse.flushIfIdle(t + 2.5, false).hasSummary && collapse.run == runBeforeIdle,
          "no idle flush within kRunEndSeconds of the last call that saw a path frame in flight");
    const auto dIdle = collapse.flushIfIdle(t + 3.6, false);
    Check(dIdle.hasSummary && dIdle.summary.count > 0u, "idle flush returns the pending summary");
    summarized += dIdle.summary.count;
    Check(logged + summarized == gaps, "every gap is logged in full or counted in a summary");
    Check(collapse.run == 0u, "idle flush ends the run");
    Check(!collapse.flushIfIdle(t + 4.0, false).hasSummary, "a second idle flush has nothing to return");
    const auto dAfterIdle = collapse.observe(t + 4.0, 4000.0, 0.0, false, empty);
    Check(dAfterIdle.action == FrameGapCollapse::Action::LogGap, "the first gap after an idle flush logs in full");
}

// A scene load or shutdown flushes the pending summary and ends the run.
void TestFlushOnSceneLoadAndShutdown() {
    FrameGapCollapse collapse{};
    const std::vector<FrameGapEvents::Event> empty{};
    Check(!collapse.flush().hasSummary, "flush with no run returns nothing");
    double t = 900.0;
    uint32_t logged = 0u;
    for (uint32_t i = 0u; i < FrameGapCollapse::kLinesPerRun + 3u; ++i) {
        t += 0.600;
        if (collapse.observe(t, 600.0, 450.0, false, empty).action == FrameGapCollapse::Action::LogGap) {
            ++logged;
        }
    }
    Check(logged == FrameGapCollapse::kLinesPerRun, "first kLinesPerRun gaps log, the rest collapse");
    const auto dFlush = collapse.flush();
    Check(dFlush.hasSummary && dFlush.summary.count == 3u && std::fabs(dFlush.summary.longestGapMs - 600.0) < 1e-6,
          "flush returns the 3 pending gaps with the longest gap");
    Check(std::fabs(dFlush.summary.elapsedSeconds - 1.2) < 1e-6, "flushed summary spans its gaps (1.2 s)");
    Check(collapse.run == 0u, "flush ends the run");
    Check(!collapse.flush().hasSummary, "a second flush has nothing to return");
    t += 0.600;
    Check(collapse.observe(t, 600.0, 450.0, false, empty).action == FrameGapCollapse::Action::LogGap,
          "the first gap after a flush logs in full");
}

// Path frames of 2.5 s with a 400 ms window stall in each: every accepted frame is a gap (2.9 s against a threshold
// of 2.6 s), and the window accepts no frame for over kRunEndSeconds before each. The calls come in drawFrame's order:
// flushIfIdle at every call (every 8 ms while the path frame is in flight, then 2.5 s to 2.9 s with none in flight),
// then, in the call that accepts the frame, flushIfIdle with none in flight and observe. The idle flush must not end
// the run there, or every gap would log in full (the review of e743beda, finding B1). The test simplifies drawFrame:
// it leaves out the UI frame that drawFrame accepts just after the path frame's commit (an observe with the path frame
// in flight, which only moves the last frame later), and drawFrame makes the calls from 2.5 s to 2.9 s only when it
// returns early (a stalled window thread makes none). Neither changes the result.
void TestSlowPathFramesWithStallsCollapse() {
    FrameGapCollapse collapse{};
    const std::vector<FrameGapEvents::Event> empty{};
    double t = 1200.0;
    uint32_t gaps = 0u;
    uint32_t logged = 0u;
    uint32_t summarized = 0u;
    uint32_t idleFlushes = 0u;
    for (uint32_t i = 0u; i < 60u; ++i) {
        const uint32_t runBefore = collapse.run;
        for (double c = 0.008; c < 2.5; c += 0.008) {
            idleFlushes += collapse.flushIfIdle(t + c, true).hasSummary ? 1u : 0u;
        }
        for (double c = 2.5; c < 2.9; c += 0.1) {
            idleFlushes += collapse.flushIfIdle(t + c, false).hasSummary ? 1u : 0u;
        }
        t += 2.9;
        idleFlushes += collapse.flushIfIdle(t, false).hasSummary ? 1u : 0u;
        Check(collapse.run == runBefore, "no idle flush ends the run between slow path frames");
        const auto d = collapse.observe(t, 2900.0, 2500.0, false, empty);
        Check(d.action != FrameGapCollapse::Action::None, "a 2.9 s frame with a 2.5 s path frame is a gap");
        ++gaps;
        if (d.action == FrameGapCollapse::Action::LogGap) {
            ++logged;
        }
        if (d.hasSummary) {
            summarized += d.summary.count;
        }
    }
    const auto dEnd = collapse.flush();
    summarized += dEnd.summary.count;
    Check(idleFlushes == 0u, "no idle flush returns a summary between slow path frames");
    Check(logged == FrameGapCollapse::kLinesPerRun, "slow path frames with a stall each log kLinesPerRun in full");
    Check(logged + summarized == gaps, "every slow-frame gap is logged in full or counted in a summary");
}

}  // namespace

int main() {
    TestEventsQueue();
    TestSteadyGpuBoundSceneLogsNothing();
    TestStallWithoutPathFrameUses100MsThreshold();
    TestCollapseWithRoutineDenoisesAndInterleavedUiFrames();
    TestRecurringStallPerPathFrameCollapses();
    TestFlushOnSceneLoadAndShutdown();
    TestSlowPathFramesWithStallsCollapse();
    std::printf("%s: frame_gap_log (%d failures)\n", gFailures == 0 ? "PASS" : "FAIL", gFailures);
    return gFailures == 0 ? 0 : 1;
}
