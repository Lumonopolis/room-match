#pragma once

#include <clap/clap.h>
#include "plugin_state.hpp"

namespace room_match {

struct NativeGuiHandle;

NativeGuiHandle* create_native_gui(PluginUiBridge* bridge);
void destroy_native_gui(NativeGuiHandle* h);
bool native_gui_set_parent(NativeGuiHandle* h, const clap_window_t* window);
bool native_gui_show(NativeGuiHandle* h);
bool native_gui_hide(NativeGuiHandle* h);
bool native_gui_get_size(NativeGuiHandle* h, uint32_t* width, uint32_t* height);

}  // namespace room_match
