#pragma once

#include <clap/clap.h>

extern "C" {
bool room_match_entry_init(const char* plugin_path);
void room_match_entry_deinit(void);
const void* room_match_entry_get_factory(const char* factory_id);
}
