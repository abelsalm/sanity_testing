#ifndef SANITY_PARSE_DOUBLE_HPP
#define SANITY_PARSE_DOUBLE_HPP

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <string>

namespace sanity {

// Parses all of [beginning, ending) as a double, and returns false if it is not one number or is out of range. It
// accepts what std::from_chars does: no leading whitespace or '+', and no hexadecimal. libc++ has no std::from_chars
// for floating point before LLVM 20 (Bioconda builds for macOS with LLVM 19), so this uses strtod, on a copy because
// the field is not null-terminated. The program never calls setlocale, so strtod reads '.' as the decimal point.
// strtod also sets ERANGE for a subnormal result, which std::from_chars accepts, so only a result that overflowed to
// infinity or underflowed to zero counts as out of range.
inline bool parse_double(const char* beginning, const char* ending, double& value) {
    if (beginning == ending) return false;
    for (const char* cursor = beginning; cursor != ending; ++cursor) {
        const char character = *cursor;
        if (character == ' ' || character == '\t' || character == '\r' || character == '\n' ||
            character == '\f' || character == '\v' || character == 'x' || character == 'X' || character == '\0')
            return false;
    }
    if (*beginning == '+') return false;
    const std::string field(beginning, ending);
    char* parsed_ending = nullptr;
    errno = 0;
    value = std::strtod(field.c_str(), &parsed_ending);
    if (parsed_ending != field.c_str() + field.size()) return false;
    return errno != ERANGE || (value != 0 && !std::isinf(value));
}

} // namespace sanity

#endif
