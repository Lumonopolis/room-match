#ifdef __APPLE__

#import <Cocoa/Cocoa.h>
#include <cmath>
#include <cstdio>
#include "plugin_gui.hpp"

namespace {
constexpr CGFloat kWinW = 660.0;
constexpr CGFloat kWinH = 380.0;
}  // namespace

@interface RoomMatchCanvasView : NSView {
@public
    room_match::PluginUiBridge* bridge;
}
@end

@implementation RoomMatchCanvasView

- (BOOL)isFlipped {
    return YES;
}

- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    CGContextRef ctx = [[NSGraphicsContext currentContext] CGContext];
    if (!ctx) return;

    CGRect b = self.bounds;
    // Background panel
    CGContextSetRGBFillColor(ctx, 0.055, 0.068, 0.095, 1.0);
    CGContextFillRect(ctx, b);

    auto snap = bridge ? bridge->get_dsp_snapshot() : nullptr;

    // Two side-by-side plot boxes: LTAS/EQ (left 58%) and Subband RT60 (right 40%)
    CGFloat pad = 10.0;
    CGFloat w1 = (b.size.width - pad * 3.0) * 0.58;
    CGFloat w2 = b.size.width - pad * 3.0 - w1;
    CGRect r1 = CGRectMake(pad, pad, w1, b.size.height - pad * 2.0);
    CGRect r2 = CGRectMake(pad * 2.0 + w1, pad, w2, b.size.height - pad * 2.0);

    auto drawBox = [&](CGRect r, NSString* title) {
        CGContextSetRGBFillColor(ctx, 0.078, 0.096, 0.132, 1.0);
        CGContextFillRect(ctx, r);
        CGContextSetRGBStrokeColor(ctx, 0.16, 0.21, 0.29, 1.0);
        CGContextSetLineWidth(ctx, 1.0);
        CGContextStrokeRect(ctx, r);
        NSDictionary* attrs = @{
            NSFontAttributeName: [NSFont monospacedSystemFontOfSize:10.0 weight:NSFontWeightMedium],
            NSForegroundColorAttributeName: [NSColor colorWithRed:0.55 green:0.65 blue:0.78 alpha:1.0]
        };
        [title drawAtPoint:NSMakePoint(r.origin.x + 8, r.origin.y + 6) withAttributes:attrs];
    };

    drawBox(r1, @"ROOM LTAS & MATCH EQ");
    drawBox(r2, @"SUBBAND RT60 (s)");

    // Grid lines inside both plots
    CGContextSetRGBStrokeColor(ctx, 0.13, 0.17, 0.23, 0.8);
    CGContextSetLineWidth(ctx, 0.75);
    for (int g = 1; g <= 3; ++g) {
        CGFloat y1 = r1.origin.y + 24.0 + (r1.size.height - 34.0) * (g / 4.0);
        CGContextMoveToPoint(ctx, r1.origin.x + 6, y1);
        CGContextAddLineToPoint(ctx, r1.origin.x + r1.size.width - 6, y1);
        CGFloat y2 = r2.origin.y + 24.0 + (r2.size.height - 34.0) * (g / 4.0);
        CGContextMoveToPoint(ctx, r2.origin.x + 6, y2);
        CGContextAddLineToPoint(ctx, r2.origin.x + r2.size.width - 6, y2);
    }
    CGContextStrokePath(ctx);

    if (!snap || !snap->has_profile) {
        NSDictionary* hint = @{
            NSFontAttributeName: [NSFont systemFontOfSize:11.5 weight:NSFontWeightMedium],
            NSForegroundColorAttributeName: [NSColor colorWithRed:0.48 green:0.56 blue:0.66 alpha:1.0]
        };
        [@"Click Learn SC, Learn In, or Load Ref WAV" drawAtPoint:NSMakePoint(r1.origin.x + 18, r1.origin.y + r1.size.height * 0.5)
                                                   withAttributes:hint];
        return;
    }

    // Plot 1: Ref LTAS (cyan) + EQ Delta (amber)
    const auto& lf = snap->profile.ltas_freqs;
    const auto& ld = snap->profile.ltas_db;
    if (lf.size() >= 2 && lf.size() == ld.size()) {
        double mean_db = 0.0;
        for (double v : ld) mean_db += v;
        mean_db /= static_cast<double>(ld.size());
        double log_min = std::log2(60.0), log_max = std::log2(16000.0);

        CGContextSetRGBStrokeColor(ctx, 0.0, 0.85, 1.0, 0.95);
        CGContextSetLineWidth(ctx, 2.0);
        for (size_t i = 0; i < lf.size(); ++i) {
            double ux = (std::log2(std::max(lf[i], 60.0)) - log_min) / (log_max - log_min);
            double uy = 0.5 - (ld[i] - mean_db) / 48.0;
            uy = std::max(0.05, std::min(0.95, uy));
            CGFloat px = r1.origin.x + 8.0 + static_cast<CGFloat>(ux) * (r1.size.width - 16.0);
            CGFloat py = r1.origin.y + 24.0 + static_cast<CGFloat>(uy) * (r1.size.height - 32.0);
            if (i == 0) CGContextMoveToPoint(ctx, px, py);
            else CGContextAddLineToPoint(ctx, px, py);
        }
        CGContextStrokePath(ctx);
    }

    if (snap->has_eq && snap->eq_freqs.size() >= 2 && snap->eq_freqs.size() == snap->eq_delta_db.size()) {
        double log_min = std::log2(60.0), log_max = std::log2(16000.0);
        CGContextSetRGBStrokeColor(ctx, 1.0, 0.62, 0.26, 0.95);
        CGContextSetLineWidth(ctx, 1.75);
        for (size_t i = 0; i < snap->eq_freqs.size(); ++i) {
            double ux = (std::log2(std::max(snap->eq_freqs[i], 60.0)) - log_min) / (log_max - log_min);
            double uy = 0.5 - snap->eq_delta_db[i] / 36.0;
            uy = std::max(0.05, std::min(0.95, uy));
            CGFloat px = r1.origin.x + 8.0 + static_cast<CGFloat>(ux) * (r1.size.width - 16.0);
            CGFloat py = r1.origin.y + 24.0 + static_cast<CGFloat>(uy) * (r1.size.height - 32.0);
            if (i == 0) CGContextMoveToPoint(ctx, px, py);
            else CGContextAddLineToPoint(ctx, px, py);
        }
        CGContextStrokePath(ctx);
    }

    // Plot 2: Octave-band RT60 bars
    const auto& rf = snap->profile.rt60_freqs;
    const auto& rv = snap->profile.rt60_vals;
    if (!rf.empty() && rf.size() == rv.size()) {
        double max_rt = 1.2;
        for (double v : rv) max_rt = std::max(max_rt, v * 1.15);
        CGFloat plotW = r2.size.width - 20.0;
        CGFloat plotH = r2.size.height - 40.0;
        CGFloat barW = plotW / static_cast<CGFloat>(rf.size());
        for (size_t i = 0; i < rf.size(); ++i) {
            CGFloat h = static_cast<CGFloat>(rv[i] / max_rt) * plotH;
            CGRect br = CGRectMake(r2.origin.x + 10.0 + i * barW + 3.0,
                                   r2.origin.y + 24.0 + (plotH - h),
                                   std::max<CGFloat>(4.0, barW - 6.0), h);
            CGContextSetRGBFillColor(ctx, 0.0, 0.78, 0.96, 0.85);
            CGContextFillRect(ctx, br);
        }
    }
}

@end

@interface RoomMatchMainView : NSView {
@public
    room_match::PluginUiBridge* bridge;
    RoomMatchCanvasView* canvas;
    NSTextField* metricsLabel;
    NSTextField* statusLabel;
    NSButton* btnLearnSc;
    NSButton* btnLearnIn;
    NSButton* btnLoadRef;
    NSButton* btnWetOnly;
    NSButton* btnBypass;
    NSSlider* sliders[6];
    NSTextField* valLabels[6];
    NSTimer* timer;
}
- (void)refreshFromBridge;
- (void)stopTimer;
@end

@implementation RoomMatchMainView

- (BOOL)isFlipped {
    return YES;
}

- (instancetype)initWithFrame:(NSRect)frame bridge:(room_match::PluginUiBridge*)br {
    self = [super initWithFrame:frame];
    if (!self) return nil;
    bridge = br;
    self.wantsLayer = YES;
    self.layer.backgroundColor = [NSColor colorWithRed:0.039 green:0.047 blue:0.063 alpha:1.0].CGColor;

    // Header bar
    NSTextField* title = [NSTextField labelWithString:@"ROOM-MATCH"];
    title.frame = NSMakeRect(14, 10, 115, 22);
    title.font = [NSFont monospacedSystemFontOfSize:13.0 weight:NSFontWeightBold];
    title.textColor = [NSColor colorWithRed:0.0 green:0.85 blue:1.0 alpha:1.0];
    [self addSubview:title];

    metricsLabel = [NSTextField labelWithString:@"RT60 --  |  DRR --  |  C50 --  |  SNR --"];
    metricsLabel.frame = NSMakeRect(130, 12, 310, 20);
    metricsLabel.font = [NSFont monospacedSystemFontOfSize:11.0 weight:NSFontWeightMedium];
    metricsLabel.textColor = [NSColor colorWithRed:0.86 green:0.91 blue:0.97 alpha:1.0];
    [self addSubview:metricsLabel];

    auto makeBtn = [&](NSString* lbl, NSRect f, SEL act) -> NSButton* {
        NSButton* b = [NSButton buttonWithTitle:lbl target:self action:act];
        b.frame = f;
        b.bezelStyle = NSBezelStyleRounded;
        b.font = [NSFont systemFontOfSize:11.0 weight:NSFontWeightSemibold];
        [self addSubview:b];
        return b;
    };

    btnLearnSc = makeBtn(@"Learn SC", NSMakeRect(445, 8, 72, 24), @selector(onLearnSc:));
    btnLearnIn = makeBtn(@"Learn In", NSMakeRect(519, 8, 66, 24), @selector(onLearnIn:));
    btnLoadRef = makeBtn(@"Ref WAV", NSMakeRect(587, 8, 64, 24), @selector(onLoadRef:));

    // Canvas
    canvas = [[RoomMatchCanvasView alloc] initWithFrame:NSMakeRect(6, 40, kWinW - 12, 198)];
    canvas->bridge = bridge;
    [self addSubview:canvas];

    // Parameter sliders (6 continuous)
    struct SliderSpec { const char* name; uint32_t id; double lo; double hi; };
    const SliderSpec specs[6] = {
        {"De-Room", room_match::kParamDeRoom, 0.0, 1.0},
        {"Match EQ", room_match::kParamEq, 0.0, 1.5},
        {"Reverb", room_match::kParamReverb, 0.0, 1.5},
        {"Room Tone", room_match::kParamRoomTone, 0.0, 2.0},
        {"RT60 Scale", room_match::kParamRt60Scale, 0.5, 2.0},
        {"DRR Trim", room_match::kParamDrrTrim, -6.0, 6.0},
    };
    for (int i = 0; i < 6; ++i) {
        int col = i % 3;
        int row = i / 3;
        CGFloat x = 14.0 + col * 214.0;
        CGFloat y = 248.0 + row * 46.0;

        NSTextField* nm = [NSTextField labelWithString:[NSString stringWithUTF8String:specs[i].name]];
        nm.frame = NSMakeRect(x, y, 100, 16);
        nm.font = [NSFont systemFontOfSize:11.0 weight:NSFontWeightMedium];
        nm.textColor = [NSColor colorWithRed:0.65 green:0.73 blue:0.84 alpha:1.0];
        [self addSubview:nm];

        valLabels[i] = [NSTextField labelWithString:@"--"];
        valLabels[i].frame = NSMakeRect(x + 115, y, 80, 16);
        valLabels[i].alignment = NSTextAlignmentRight;
        valLabels[i].font = [NSFont monospacedSystemFontOfSize:11.0 weight:NSFontWeightMedium];
        valLabels[i].textColor = [NSColor colorWithRed:0.92 green:0.95 blue:0.99 alpha:1.0];
        [self addSubview:valLabels[i]];

        NSSlider* sl = [NSSlider sliderWithValue:specs[i].lo minValue:specs[i].lo maxValue:specs[i].hi
                                          target:self action:@selector(onSlider:)];
        sl.frame = NSMakeRect(x, y + 18, 196, 20);
        sl.tag = static_cast<NSInteger>(specs[i].id);
        sliders[i] = sl;
        [self addSubview:sl];
    }

    // Bottom status + toggles
    statusLabel = [NSTextField labelWithString:@"Ready"];
    statusLabel.frame = NSMakeRect(14, 346, 440, 20);
    statusLabel.font = [NSFont monospacedSystemFontOfSize:10.5 weight:NSFontWeightRegular];
    statusLabel.textColor = [NSColor colorWithRed:0.55 green:0.65 blue:0.78 alpha:1.0];
    [self addSubview:statusLabel];

    btnWetOnly = makeBtn(@"Wet Only", NSMakeRect(496, 342, 74, 24), @selector(onToggleWet:));
    btnBypass = makeBtn(@"Bypass", NSMakeRect(574, 342, 72, 24), @selector(onToggleBypass:));

    [self refreshFromBridge];
    timer = [NSTimer scheduledTimerWithTimeInterval:0.10 target:self selector:@selector(refreshFromBridge)
                                           userInfo:nil repeats:YES];
    return self;
}

- (void)stopTimer {
    if (timer) {
        [timer invalidate];
        timer = nil;
    }
    bridge = nullptr;
    if (canvas) canvas->bridge = nullptr;
}

- (void)dealloc {
    [self stopTimer];
}

- (void)onSlider:(NSSlider*)sender {
    if (!bridge) return;
    bridge->ui_set_param(static_cast<uint32_t>(sender.tag), sender.doubleValue);
    [self refreshFromBridge];
}

- (void)onLearnSc:(id)sender {
    (void)sender;
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    bridge->ui_set_param(room_match::kParamLearn, (p.learn_mode == 1.0) ? 0.0 : 1.0);
    [self refreshFromBridge];
}

- (void)onLearnIn:(id)sender {
    (void)sender;
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    bridge->ui_set_param(room_match::kParamLearn, (p.learn_mode == 2.0) ? 0.0 : 2.0);
    [self refreshFromBridge];
}

- (void)onLoadRef:(id)sender {
    (void)sender;
    if (!bridge) return;
    NSOpenPanel* panel = [NSOpenPanel openPanel];
    panel.canChooseFiles = YES;
    panel.canChooseDirectories = NO;
    panel.allowsMultipleSelection = NO;
    if ([panel runModal] == NSModalResponseOK && panel.URL) {
        const char* utf8 = panel.URL.path.UTF8String;
        if (utf8 && *utf8 != '\0') {
            bridge->ui_load_ref_wav(std::string(utf8));
            [self refreshFromBridge];
        }
    }
}

- (void)onToggleWet:(id)sender {
    (void)sender;
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    bridge->ui_set_param(room_match::kParamWetOnly, p.wet_only >= 0.5 ? 0.0 : 1.0);
    [self refreshFromBridge];
}

- (void)onToggleBypass:(id)sender {
    (void)sender;
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    bridge->ui_set_param(room_match::kParamBypass, p.bypass >= 0.5 ? 0.0 : 1.0);
    [self refreshFromBridge];
}

- (void)refreshFromBridge {
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    auto snap = bridge->get_dsp_snapshot();
    const uint32_t ids[6] = {
        room_match::kParamDeRoom, room_match::kParamEq, room_match::kParamReverb,
        room_match::kParamRoomTone, room_match::kParamRt60Scale, room_match::kParamDrrTrim
    };
    char buf[64];
    for (int i = 0; i < 6; ++i) {
        double v = p.get(ids[i]);
        sliders[i].doubleValue = v;
        if (i < 4) std::snprintf(buf, sizeof(buf), "%.0f%%", v * 100.0);
        else if (i == 4) std::snprintf(buf, sizeof(buf), "%.2fx", v);
        else std::snprintf(buf, sizeof(buf), "%+.1f dB", v);
        valLabels[i].stringValue = [NSString stringWithUTF8String:buf];
    }

    btnLearnSc.title = (p.learn_mode == 1.0) ? @"Listening..." : @"Learn SC";
    btnLearnIn.title = (p.learn_mode == 2.0) ? @"Listening..." : @"Learn In";
    btnWetOnly.title = (p.wet_only >= 0.5) ? @"Wet: ON" : @"Wet Only";
    btnBypass.title = (p.bypass >= 0.5) ? @"Bypassed" : @"Bypass";

    if (snap && snap->has_profile) {
        std::snprintf(buf, sizeof(buf), "RT60 %.2fs | DRR %+.1fdB | C50 %+.1fdB | SNR %.0fdB",
                      snap->profile.rt60_speech_mean, snap->profile.drr_db,
                      snap->profile.c50_db, snap->profile.ambient_snr_db);
        metricsLabel.stringValue = [NSString stringWithUTF8String:buf];
    } else {
        metricsLabel.stringValue = @"RT60 --  |  DRR --  |  C50 --  |  SNR --";
    }
    statusLabel.stringValue = [NSString stringWithUTF8String:bridge->ui_status_text().c_str()];
    [canvas setNeedsDisplay:YES];
}

@end

namespace room_match {

struct NativeGuiHandle {
    RoomMatchMainView* view = nil;
};

NativeGuiHandle* create_native_gui(PluginUiBridge* bridge) {
    auto* h = new NativeGuiHandle();
    h->view = [[RoomMatchMainView alloc] initWithFrame:NSMakeRect(0, 0, kWinW, kWinH) bridge:bridge];
    return h;
}

void destroy_native_gui(NativeGuiHandle* h) {
    if (!h) return;
    if (h->view) {
        [h->view stopTimer];
        [h->view removeFromSuperview];
        h->view = nil;
    }
    delete h;
}

bool native_gui_set_parent(NativeGuiHandle* h, const clap_window_t* window) {
    if (!h || !h->view || !window || !window->cocoa) return false;
    NSView* parent = (__bridge NSView*)window->cocoa;
    [parent addSubview:h->view];
    return true;
}

bool native_gui_show(NativeGuiHandle* h) {
    if (!h || !h->view) return false;
    h->view.hidden = NO;
    return true;
}

bool native_gui_hide(NativeGuiHandle* h) {
    if (!h || !h->view) return false;
    h->view.hidden = YES;
    return true;
}

bool native_gui_get_size(NativeGuiHandle*, uint32_t* width, uint32_t* height) {
    if (width) *width = static_cast<uint32_t>(kWinW);
    if (height) *height = static_cast<uint32_t>(kWinH);
    return true;
}

}  // namespace room_match

#endif  // __APPLE__
