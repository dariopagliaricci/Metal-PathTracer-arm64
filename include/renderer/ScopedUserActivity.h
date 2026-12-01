#pragma once

#import <Foundation/Foundation.h>

#include <string>

namespace PathTracer {

// Holds an NSProcessInfo user-initiated activity while it lives. macOS naps a window app that is hidden, occluded or
// behind a locked screen (App Nap), and its background pipeline compiles then ran about 4x slower: a cold build of the
// source-feature pipelines took 137 s instead of 34 s. Pipeline builds the window waits on hold one.
// The activity also blocks idle system sleep, so it is scoped: the destructor ends it on every exit (success,
// failure, an early return), and both ends are logged. A process that quits ends its activities with it.
// Works with and without ARC (the files that include it differ).
class ScopedUserActivity {
public:
    explicit ScopedUserActivity(NSString* reason)
        : m_reason(reason ? [reason UTF8String] : ""), m_start(CFAbsoluteTimeGetCurrent()) {
        id token = [[NSProcessInfo processInfo]
            beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical)
                              reason:reason];
#if __has_feature(objc_arc)
        m_token = (__bridge_retained void*)token;
#else
        m_token = (void*)[token retain];
#endif
        NSLog(@"[Activity] Holding a user-initiated activity (no App Nap): %s", m_reason.c_str());
    }

    ~ScopedUserActivity() {
        if (!m_token) {
            return;
        }
#if __has_feature(objc_arc)
        id token = (__bridge_transfer id)m_token;
        [[NSProcessInfo processInfo] endActivity:token];
#else
        id token = (id)m_token;
        [[NSProcessInfo processInfo] endActivity:token];
        [token release];
#endif
        NSLog(@"[Activity] Released after %.1f s: %s", CFAbsoluteTimeGetCurrent() - m_start, m_reason.c_str());
    }

    ScopedUserActivity(const ScopedUserActivity&) = delete;
    ScopedUserActivity& operator=(const ScopedUserActivity&) = delete;

private:
    void* m_token = nullptr;
    std::string m_reason;
    CFAbsoluteTime m_start = 0.0;
};

}  // namespace PathTracer
