// SPDX-License-Identifier: Apache-2.0
// Zero-dependency element dtype enum & host size/name helpers (shared by CPU-only ops & runtime).
#pragma once

#include <cstdint>
#include <stdexcept>

namespace g2m {

enum class DType : uint8_t { F32, BF16, F16, F8, F8_152, I32, I64, I16, I8, U8 };

inline uint64_t dtype_bytes(DType type) {
    switch (type) {
        case DType::F32: case DType::I32: return 4;
        case DType::BF16: case DType::F16: case DType::I16: return 2;
        case DType::F8: case DType::F8_152: case DType::I8: case DType::U8: return 1;
        case DType::I64: return 8;
    }
    throw std::invalid_argument("unknown dtype");
}

inline const char* dtype_name(DType type) noexcept {
    switch (type) {
        case DType::F32: return "f32";
        case DType::BF16: return "bf16";
        case DType::F16: return "f16";
        case DType::F8: return "f8";
        case DType::F8_152: return "f8_152";
        case DType::I32: return "i32";
        case DType::I64: return "i64";
        case DType::I16: return "i16";
        case DType::I8: return "i8";
        case DType::U8: return "u8";
    }
    return "?";
}

}  // namespace g2m
