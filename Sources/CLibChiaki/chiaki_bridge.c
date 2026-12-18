#include "chiaki_bridge.h"

#include <chiaki/base64.h>
#include <chiaki/common.h>
#include <chiaki/controller.h>
#include <chiaki/discovery.h>
#include <chiaki/log.h>
#include <chiaki/opusdecoder.h>
#include <chiaki/session.h>

#include <stdlib.h>
#include <string.h>

struct ChiakiBridge {
    ChiakiSession session;
    ChiakiLog log;
    ChiakiOpusDecoder opus_decoder;
    bool opus_initialized;
    uint32_t audio_channels;
    uint32_t audio_rate;
    ChiakiBridgeVideoCallback video_cb;
    ChiakiBridgeAudioCallback audio_cb;
    ChiakiBridgeEventCallback event_cb;
    void *user_data;
    bool initialized;
    bool started;
};

static void bridge_audio_settings_cb(uint32_t channels, uint32_t rate, void *user) {
    ChiakiBridge *bridge = (ChiakiBridge *)user;
    if (!bridge) {
        return;
    }
    bridge->audio_channels = channels > 0 ? channels : 2;
    bridge->audio_rate = rate > 0 ? rate : 48000;
}

static void bridge_audio_frame_cb(int16_t *buf, size_t samples_count, void *user) {
    ChiakiBridge *bridge = (ChiakiBridge *)user;
    if (!bridge || !bridge->audio_cb || !buf || samples_count == 0) {
        return;
    }
    uint32_t ch = bridge->audio_channels > 0 ? bridge->audio_channels : 2;
    uint32_t rate = bridge->audio_rate > 0 ? bridge->audio_rate : 48000;
    bridge->audio_cb(buf, samples_count, ch, rate, bridge->user_data);
}

static void bridge_log_cb(ChiakiLogLevel level, const char *msg, void *user) {
    ChiakiBridge *bridge = (ChiakiBridge *)user;
    if (!bridge || !bridge->event_cb || !msg) {
        return;
    }
    if (level == CHIAKI_LOG_ERROR || level == CHIAKI_LOG_WARNING) {
        bridge->event_cb(CB_EVENT_LOG, (int)level, msg, bridge->user_data);
    }
}

static void bridge_event_cb(ChiakiEvent *event, void *user) {
    ChiakiBridge *bridge = (ChiakiBridge *)user;
    if (!bridge || !bridge->event_cb || !event) {
        return;
    }
    switch (event->type) {
    case CHIAKI_EVENT_CONNECTED:
        bridge->event_cb(CB_EVENT_CONNECTED, 0, "Connected to PS5", bridge->user_data);
        break;
    case CHIAKI_EVENT_QUIT: {
        const char *reason_str = chiaki_quit_reason_string(event->quit.reason);
        bridge->event_cb(CB_EVENT_QUIT, (int)event->quit.reason, reason_str ? reason_str : "Quit", bridge->user_data);
        break;
    }
    default:
        break;
    }
}

static bool bridge_video_cb(uint8_t *buf, size_t buf_size, int32_t frames_lost, bool frame_recovered, void *user) {
    (void)frames_lost;
    (void)frame_recovered;
    ChiakiBridge *bridge = (ChiakiBridge *)user;
    if (!bridge || !bridge->video_cb || !buf || buf_size == 0) {
        return true;
    }
    bridge->video_cb(buf, buf_size, bridge->user_data);
    return true;
}

bool chiaki_bridge_global_init(void) {
    return chiaki_lib_init() == CHIAKI_ERR_SUCCESS;
}

ChiakiBridge *chiaki_bridge_create(
    const char *host,
    const char *regist_key,
    const uint8_t *morning_16bytes,
    bool is_ps5,
    int resolution_preset,
    int fps_preset,
    ChiakiBridgeVideoCallback video_cb,
    ChiakiBridgeEventCallback event_cb,
    void *user_data
) {
    if (!host || !regist_key || !morning_16bytes) {
        return NULL;
    }

    ChiakiBridge *bridge = (ChiakiBridge *)calloc(1, sizeof(ChiakiBridge));
    if (!bridge) {
        return NULL;
    }

    bridge->video_cb = video_cb;
    bridge->event_cb = event_cb;
    bridge->user_data = user_data;

    chiaki_log_init(&bridge->log, CHIAKI_LOG_ERROR | CHIAKI_LOG_WARNING, bridge_log_cb, bridge);

    ChiakiConnectInfo info;
    memset(&info, 0, sizeof(info));
    info.ps5 = is_ps5;
    info.host = host;

    size_t key_len = strlen(regist_key);
    if (key_len > CHIAKI_SESSION_AUTH_SIZE) {
        key_len = CHIAKI_SESSION_AUTH_SIZE;
    }
    memcpy(info.regist_key, regist_key, key_len);
    memcpy(info.morning, morning_16bytes, 0x10);

    ChiakiVideoResolutionPreset res = CHIAKI_VIDEO_RESOLUTION_PRESET_720p;
    if (resolution_preset == 1) res = CHIAKI_VIDEO_RESOLUTION_PRESET_360p;
    else if (resolution_preset == 2) res = CHIAKI_VIDEO_RESOLUTION_PRESET_540p;
    else if (resolution_preset == 4) res = CHIAKI_VIDEO_RESOLUTION_PRESET_1080p;

    ChiakiVideoFPSPreset fps = (fps_preset == 30) ? CHIAKI_VIDEO_FPS_PRESET_30 : CHIAKI_VIDEO_FPS_PRESET_60;
    chiaki_connect_video_profile_preset(&info.video_profile, res, fps);
    info.video_profile.codec = CHIAKI_CODEC_H264;
    info.video_profile_auto_downgrade = true;
    info.enable_keyboard = false;
    info.enable_dualsense = true;
    info.auto_regist = false;
    info.packet_loss_max = 0.0;
    info.enable_idr_on_fec_failure = true;

    ChiakiErrorCode err = chiaki_session_init(&bridge->session, &info, &bridge->log);
    if (err != CHIAKI_ERR_SUCCESS) {
        free(bridge);
        return NULL;
    }

    chiaki_session_set_event_cb(&bridge->session, bridge_event_cb, bridge);
    chiaki_session_set_video_sample_cb(&bridge->session, bridge_video_cb, bridge);

    bridge->audio_channels = 2;
    bridge->audio_rate = 48000;
    chiaki_opus_decoder_init(&bridge->opus_decoder, &bridge->log);
    chiaki_opus_decoder_set_cb(&bridge->opus_decoder, bridge_audio_settings_cb, bridge_audio_frame_cb, bridge);
    ChiakiAudioSink audio_sink;
    chiaki_opus_decoder_get_sink(&bridge->opus_decoder, &audio_sink);
    chiaki_session_set_audio_sink(&bridge->session, &audio_sink);
    bridge->opus_initialized = true;

    bridge->initialized = true;
    return bridge;
}

void chiaki_bridge_set_audio_cb(ChiakiBridge *bridge, ChiakiBridgeAudioCallback audio_cb) {
    if (!bridge) {
        return;
    }
    bridge->audio_cb = audio_cb;
}

bool chiaki_bridge_start(ChiakiBridge *bridge) {
    if (!bridge || !bridge->initialized || bridge->started) {
        return false;
    }
    ChiakiErrorCode err = chiaki_session_start(&bridge->session);
    if (err != CHIAKI_ERR_SUCCESS) {
        return false;
    }
    bridge->started = true;
    return true;
}

void chiaki_bridge_stop(ChiakiBridge *bridge) {
    if (!bridge || !bridge->started) {
        return;
    }
    chiaki_session_stop(&bridge->session);
    chiaki_session_join(&bridge->session);
    bridge->started = false;
}

void chiaki_bridge_destroy(ChiakiBridge *bridge) {
    if (!bridge) {
        return;
    }
    if (bridge->started) {
        chiaki_bridge_stop(bridge);
    }
    if (bridge->initialized) {
        chiaki_session_fini(&bridge->session);
        bridge->initialized = false;
    }
    if (bridge->opus_initialized) {
        chiaki_opus_decoder_fini(&bridge->opus_decoder);
        bridge->opus_initialized = false;
    }
    free(bridge);
}

bool chiaki_bridge_set_controller(ChiakiBridge *bridge, ChiakiBridgeControllerState state) {
    if (!bridge || !bridge->started) {
        return false;
    }
    ChiakiControllerState c_state;
    chiaki_controller_state_set_idle(&c_state);
    c_state.buttons = state.buttons;
    c_state.l2_state = state.l2_state;
    c_state.r2_state = state.r2_state;
    c_state.left_x = state.left_x;
    c_state.left_y = state.left_y;
    c_state.right_x = state.right_x;
    c_state.right_y = state.right_y;
    return chiaki_session_set_controller_state(&bridge->session, &c_state) == CHIAKI_ERR_SUCCESS;
}

void chiaki_bridge_request_idr(ChiakiBridge *bridge) {
    if (!bridge || !bridge->started) {
        return;
    }
    chiaki_session_request_idr(&bridge->session);
}

bool chiaki_bridge_wakeup(const char *host, const char *regist_key, bool is_ps5) {
    if (!host || !regist_key || regist_key[0] == '\0') {
        return false;
    }
    ChiakiLog log;
    chiaki_log_init(&log, CHIAKI_LOG_ERROR | CHIAKI_LOG_WARNING, NULL, NULL);
    uint64_t cred = strtoull(regist_key, NULL, 16);
    ChiakiErrorCode err = chiaki_discovery_wakeup(&log, NULL, host, cred, is_ps5);
    return err == CHIAKI_ERR_SUCCESS;
}
