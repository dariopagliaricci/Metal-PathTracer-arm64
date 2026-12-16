#import <Cocoa/Cocoa.h>
#import <Carbon/Carbon.h>

#include "MetalRenderer.h"
#include "renderer/SpectralSensor.h"
#include "imgui.h"
#include "backends/imgui_impl_osx.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <string>

namespace {
constexpr int kInitialWidth = 1280;
constexpr int kInitialHeight = 720;

bool ConsumePathTracerKeyEvent(NSEvent* event, NSView* view) {
    if (!event || !view ||
        (event.type != NSEventTypeKeyDown && event.type != NSEventTypeKeyUp)) {
        return false;
    }
    if ((event.modifierFlags & NSEventModifierFlagCommand) != 0) {
        return false;
    }
    if (ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureKeyboard) {
        return false;
    }

    ImGui_ImplOSX_HandleEvent(event, view);
    return true;
}

std::string Lowercase(const std::string& value) {
    std::string lower;
    lower.reserve(value.size());
    for (char c : value) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return lower;
}

// The spectral flags of PathTracerHeadless (src/main_headless.mm), with the same names, aliases and values, as
// "--flag=value" or "--flag value". Returns 1 when arg is one of them and parses, -1 when it is one of them and does
// not (error says why), 0 when it is not a spectral flag.
int ParseSpectralFlag(int argc, const char** argv, int& i, MetalRendererOptions& options, std::string& error) {
    const std::string arg(argv[i]);
    const size_t equals = arg.find('=');
    const std::string name = arg.substr(0, equals);
    const bool hasInlineValue = equals != std::string::npos;
    const auto isName = [&](const char* camel, const char* dashed) { return name == camel || name == dashed; };
    const bool valueFlag = isName("--spectralMode", "--spectral-mode") ||
                           isName("--spectralMinNm", "--spectral-min-nm") ||
                           isName("--spectralMaxNm", "--spectral-max-nm") ||
                           isName("--spectralDispersionStrength", "--spectral-dispersion-strength") ||
                           isName("--spectralWavelengthsPerPath", "--spectral-wavelengths-per-path");
    if (isName("--spectralDebug", "--spectral-debug")) {
        const std::string value = hasInlineValue ? Lowercase(arg.substr(equals + 1)) : std::string();
        if (value.empty() || value == "1" || value == "true" || value == "yes") {
            options.spectralDebug = true;
        } else if (value == "0" || value == "false" || value == "no") {
            options.spectralDebug = false;
        } else {
            error = "Invalid value for --spectralDebug";
            return -1;
        }
        return 1;
    }
    if (!valueFlag) {
        return 0;
    }
    std::string value;
    if (hasInlineValue) {
        value = arg.substr(equals + 1);
    } else if (i + 1 < argc && argv[i + 1]) {
        value = argv[++i];
    } else {
        error = name + " requires a value";
        return -1;
    }
    if (isName("--spectralMode", "--spectral-mode")) {
        const std::string lower = Lowercase(value);
        if (lower == "off" || lower == "0" || lower == "disabled") {
            options.spectralHeroWavelength = false;
        } else if (lower == "hero" || lower == "hero_wavelength" || lower == "hero-wavelength" || lower == "1") {
            options.spectralHeroWavelength = true;
        } else {
            error = "Invalid value for --spectralMode (expected off or hero_wavelength)";
            return -1;
        }
        return 1;
    }
    if (isName("--spectralWavelengthsPerPath", "--spectral-wavelengths-per-path")) {
        if (value != "1" && value != "3") {
            error = "Invalid value for --spectralWavelengthsPerPath (expected 1 or 3)";
            return -1;
        }
        options.spectralWavelengthsPerPath = value == "1" ? 1u : 3u;
        return 1;
    }
    float number = 0.0f;
    if (!SpectralSensor::ParseFlagFloat(value, number)) {
        error = "Invalid float for " + name + " (expected one finite number)";
        return -1;
    }
    if (isName("--spectralMinNm", "--spectral-min-nm")) {
        options.spectralMinWavelengthNm = number;
    } else if (isName("--spectralMaxNm", "--spectral-max-nm")) {
        options.spectralMaxWavelengthNm = number;
    } else {
        options.spectralDispersionStrength = number;
    }
    return 1;
}
}

@interface PathTracerAppDelegate : NSObject<NSApplicationDelegate>
@property(nonatomic, assign) bool* shouldQuitFlag;
@property(nonatomic, assign) bool* pendingTerminationFlag;
- (void)handleQuitAppleEvent:(NSAppleEventDescriptor*)event
             withReplyEvent:(NSAppleEventDescriptor*)replyEvent;
@end

@implementation PathTracerAppDelegate
- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication*)sender {
    if (self.shouldQuitFlag) {
        *self.shouldQuitFlag = true;
    }
    if (self.pendingTerminationFlag) {
        *self.pendingTerminationFlag = true;
    }
    return NSTerminateLater;
}

- (void)handleQuitAppleEvent:(NSAppleEventDescriptor*)event
             withReplyEvent:(NSAppleEventDescriptor*)replyEvent {
    if (self.shouldQuitFlag) {
        *self.shouldQuitFlag = true;
    }
    if (self.pendingTerminationFlag) {
        *self.pendingTerminationFlag = true;
    }
}
@end

@interface PathTracerWindowDelegate : NSObject<NSWindowDelegate>
@property(nonatomic, assign) bool* shouldQuitFlag;
@end

@implementation PathTracerWindowDelegate
- (void)windowWillClose:(NSNotification*)notification {
    if (self.shouldQuitFlag) {
        *self.shouldQuitFlag = true;
    }
}
@end

int main(int argc, const char** argv) {
    bool presentationMode = false;
    std::string sceneIdentifier;
    MetalRendererOptions spectralFlags;
    for (int i = 1; i < argc; ++i) {
        if (!argv[i]) {
            continue;
        }
        std::string arg(argv[i]);
        std::string spectralError;
        const int spectral = ParseSpectralFlag(argc, argv, i, spectralFlags, spectralError);
        if (spectral < 0) {
            // A spectral flag that does not parse stops the launch, as in PathTracerHeadless: never a silent default.
            std::fprintf(stderr, "%s\n", spectralError.c_str());
            NSLog(@"[Spectral] %s; not starting", spectralError.c_str());
            return 1;
        }
        if (spectral > 0) {
            continue;
        }
        constexpr const char* kPresentationPrefix = "--presentation=";
        constexpr const char* kScenePrefix = "--scene=";
        if (arg.rfind(kPresentationPrefix, 0) == 0) {
            std::string value = arg.substr(std::strlen(kPresentationPrefix));
            if (value == "1" || value == "true" || value == "on") {
                presentationMode = true;
            } else if (value == "0" || value == "false" || value == "off") {
                presentationMode = false;
            }
        } else if (arg.rfind(kScenePrefix, 0) == 0) {
            sceneIdentifier = arg.substr(std::strlen(kScenePrefix));
        } else if (arg == "--scene" && i + 1 < argc && argv[i + 1]) {
            sceneIdentifier = argv[++i];
        }
    }
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSRect frame = NSMakeRect(100, 100, kInitialWidth, kInitialHeight);
        NSWindowStyleMask style = NSWindowStyleMaskTitled |
                                  NSWindowStyleMaskClosable |
                                  NSWindowStyleMaskMiniaturizable |
                                  NSWindowStyleMaskResizable;
        NSWindow* window = [[NSWindow alloc] initWithContentRect:frame
                                                       styleMask:style
                                                         backing:NSBackingStoreBuffered
                                                           defer:NO];
        [window center];

        MetalRendererOptions options;
        options.width = kInitialWidth;
        options.height = kInitialHeight;
        options.windowTitle = "Metal PathTracer";
        options.presentationMode = presentationMode;
        options.initialScene = sceneIdentifier;
        options.spectralHeroWavelength = spectralFlags.spectralHeroWavelength;
        options.spectralMinWavelengthNm = spectralFlags.spectralMinWavelengthNm;
        options.spectralMaxWavelengthNm = spectralFlags.spectralMaxWavelengthNm;
        options.spectralDispersionStrength = spectralFlags.spectralDispersionStrength;
        options.spectralWavelengthsPerPath = spectralFlags.spectralWavelengthsPerPath;
        options.spectralDebug = spectralFlags.spectralDebug;
        [window setTitle:[NSString stringWithUTF8String:options.windowTitle.c_str()]];

        __block bool shouldQuit = false;
        __strong PathTracerWindowDelegate* windowDelegate = [[PathTracerWindowDelegate alloc] init];
        windowDelegate.shouldQuitFlag = &shouldQuit;
        window.delegate = windowDelegate;

        __block bool terminationRequested = false;
        __strong PathTracerAppDelegate* appDelegate = [[PathTracerAppDelegate alloc] init];
        appDelegate.shouldQuitFlag = &shouldQuit;
        appDelegate.pendingTerminationFlag = &terminationRequested;
        [NSApp setDelegate:appDelegate];
        [NSApp finishLaunching];
        [[NSAppleEventManager sharedAppleEventManager] setEventHandler:appDelegate
                                                           andSelector:@selector(handleQuitAppleEvent:withReplyEvent:)
                                                         forEventClass:kCoreEventClass
                                                        andEventID:kAEQuitApplication];

        {
            MetalRenderer renderer;
            if (!renderer.init((__bridge void*)window, options)) {
                NSLog(@"Failed to initialize Metal renderer");
                renderer.shutdown();
                window.delegate = nil;
                windowDelegate.shouldQuitFlag = nullptr;
                appDelegate.shouldQuitFlag = nullptr;
                appDelegate.pendingTerminationFlag = nullptr;
                [NSApp setDelegate:nil];
                return -1;
            }

            [NSApp activateIgnoringOtherApps:YES];
            [window makeKeyAndOrderFront:nil];

            while (!shouldQuit) {
                @autoreleasepool {
                    NSView* contentView = window.contentView;
                    NSEvent* event = nil;
                    do {
                        event = [NSApp nextEventMatchingMask:NSEventMaskAny
                                                   untilDate:[NSDate dateWithTimeIntervalSinceNow:1.0 / 120.0]
                                                      inMode:NSDefaultRunLoopMode
                                                     dequeue:YES];
                        if (event) {
                            if (event.type == NSEventTypeKeyDown) {
                                if (event.keyCode == kVK_Escape && renderer.isPresentationEnabled()) {
                                    renderer.setPresentationEnabled(false);
                                    event = nil;
                                    continue;
                                }
                                if (event.keyCode == kVK_F1 && renderer.isPresentationEnabled()) {
                                    renderer.togglePresentationUIPanels();
                                    event = nil;
                                    continue;
                                }
                                if ((event.modifierFlags & NSEventModifierFlagCommand)) {
                                    NSString* chars = event.charactersIgnoringModifiers.lowercaseString;
                                    if ([chars isEqualToString:@"q"]) {
                                        shouldQuit = true;
                                        terminationRequested = true;
                                        event = nil;
                                        continue;
                                    }
                                }
                            }
                            if (ConsumePathTracerKeyEvent(event, contentView)) {
                                event = nil;
                                continue;
                            }
                            [NSApp sendEvent:event];
                        }
                    } while (event != nil);

                    renderer.drawFrame();
                }
            }

            windowDelegate.shouldQuitFlag = nullptr;
            renderer.shutdown();
        }

        if (terminationRequested) {
            [NSApp replyToApplicationShouldTerminate:YES];
            terminationRequested = false;
        }

        appDelegate.shouldQuitFlag = nullptr;
        appDelegate.pendingTerminationFlag = nullptr;
        [[NSAppleEventManager sharedAppleEventManager] removeEventHandlerForEventClass:kCoreEventClass
                                                                           andEventID:kAEQuitApplication];
        [NSApp setDelegate:nil];

        NSView* placeholderView = [[NSView alloc] initWithFrame:NSZeroRect];
        [window setContentView:placeholderView];
        window.delegate = nil;
        [window orderOut:nil];
    }
    return 0;
}
