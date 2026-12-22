#pragma once

// Go2-W low-level command layout and checksum for both control programs.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>

namespace go2w {
using Cmd = unitree_go::msg::dds_::LowCmd_;
static_assert(sizeof(Cmd)==812 && std::is_trivially_copyable<Cmd>::value);
static_assert(sizeof(float)==4 && __BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);

inline uint32_t checksum(const unsigned char* bytes) {
    uint32_t crc=~uint32_t(0);
    for (int i=0;i<202;++i) {
        uint32_t word;
        std::memcpy(&word,bytes+4*i,4);
        crc^=word;
        for(int j=0;j<32;++j)
            crc=(crc<<1)^((crc>>31) ? 0x04c11db7u : 0u);
    }
    return crc;
}

}  // namespace go2w
