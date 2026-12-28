#pragma once

#include <string>

// Places in a list go by number: "props.slalom.rows.1.0". Throws if there is none.
double game_number(const std::string& path);
std::string game_word(const std::string& path);
