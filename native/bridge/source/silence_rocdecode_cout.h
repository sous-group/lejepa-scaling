#pragma once

// rocDecode's sample utility prints the complete stream description on every
// decoder creation and resolution reconfiguration. Production batches mix
// aspect ratios, so that would emit millions of lines. This header is forced
// into the private bridge build and redirects only source-level `std::cout`
// references in those utility translation units to a sink. Errors and the
// Python/Lightning process stdout/stderr remain untouched.

#include <iostream>
#include <streambuf>

namespace std {
class jepa_null_streambuf final : public streambuf {
protected:
    int overflow(int character) override {
        return traits_type::not_eof(character);
    }
};

inline jepa_null_streambuf jepa_null_buffer;
inline ostream jepa_null_cout(&jepa_null_buffer);
}  // namespace std

#define cout jepa_null_cout
