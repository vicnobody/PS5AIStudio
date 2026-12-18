#ifndef CHIAKI_BRIDGE_H
#define CHIAKI_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ChiakiBridge ChiakiBridge;

typedef struct {
    uint32_t buttons;
    uint8_t l2_state;
    uint8_t r2_state;
    int16_t left_x;
    int16_t left_y;
    int16_t right_x;
    int16_t right_y;
} ChiakiBridgeControllerState;

typedef void (*ChiakiBridgeVideoCallback)(const uint8_t *buf, size_t size, void *user);
typedef void (*ChiakiBridgeAudioCallback)(const int16_t *pcm, size_t samples_per_channel, uint32_t channels, uint32_t sample_rate, void *user);
typedef void (*ChiakiBridgeEventCallback)(int event_type, int quit_reason, const char *message, void *user);

// Button bitmask constants matching ChiakiControllerButton
enum {
    CB_BTN_CROSS      = (1 << 0),
    CB_BTN_CIRCLE     = (1 << 1),
    CB_BTN_SQUARE     = (1 << 2),
    CB_BTN_TRIANGLE   = (1 << 3),
    CB_BTN_DPAD_LEFT  = (1 << 4),
    CB_BTN_DPAD_RIGHT = (1 << 5),
    CB_BTN_DPAD_UP    = (1 << 6),
    CB_BTN_DPAD_DOWN  = (1 << 7),
    CB_BTN_L1         = (1 << 8),
    CB_BTN_R1         = (1 << 9),
    CB_BTN_L3         = (1 << 10),
    CB_BTN_R3         = (1 << 11),
    CB_BTN_OPTIONS    = (1 << 12),
    CB_BTN_SHARE      = (1 << 13),
    CB_BTN_TOUCHPAD   = (1 << 14),
    CB_BTN_PS         = (1 << 15)
};

// Event types
enum {
    CB_EVENT_CONNECTED = 1,
    CB_EVENT_QUIT = 2,
    CB_EVENT_LOG = 3
};

bool chiaki_bridge_global_init(void);

ChiakiBridge *chiaki_bridge_create(
    const char *host,
    const char *regist_key,
    const uint8_t *morning_16bytes,
    bool is_ps5,
    int resolution_preset, // 1=360p, 2=540p, 3=720p, 4=1080p
    int fps_preset,        // 30 or 60
    ChiakiBridgeVideoCallback video_cb,
    ChiakiBridgeEventCallback event_cb,
    void *user_data
);

void chiaki_bridge_set_audio_cb(ChiakiBridge *bridge, ChiakiBridgeAudioCallback audio_cb);
bool chiaki_bridge_start(ChiakiBridge *bridge);
void chiaki_bridge_stop(ChiakiBridge *bridge);
void chiaki_bridge_destroy(ChiakiBridge *bridge);

bool chiaki_bridge_set_controller(ChiakiBridge *bridge, ChiakiBridgeControllerState state);
void chiaki_bridge_request_idr(ChiakiBridge *bridge);
bool chiaki_bridge_wakeup(const char *host, const char *regist_key, bool is_ps5);

#ifdef __cplusplus
}
#endif

#endif // CHIAKI_BRIDGE_H
