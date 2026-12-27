#pragma once

// The season, from sub_description's game file: sizes, places on the props and points, so that no test has a copy.

#include <string>

// By the path in that file, with places in a list by number: "props.slalom.rows.1.0". Throws if there is no such thing.
double game_number(const std::string &path);
std::string game_word(const std::string &path);
