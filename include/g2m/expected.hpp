// SPDX-License-Identifier: Apache-2.0
// Zero-dependency C++20 Expected<T, E> / Unexpected<E> and compact trivially-copyable Error.
// Designed for control-plane error propagation with zero heap allocation and zero virtual dispatch.
// Hot paths (per-token / per-step / inner emit loops) must not allocate dynamic error payloads.
#pragma once

#include <cassert>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <variant>

#if defined(__cpp_lib_expected) && __cpp_lib_expected >= 202202L && defined(G2M_USE_STD_EXPECTED)
#include <expected>
#endif

namespace g2m {

enum class ErrCode : uint32_t {
    Ok = 0,
    Io = 1,
    OutOfMemory = 2,
    InvalidArg = 3,
    OutOfBounds = 4,
    InvalidState = 5,
    NotFound = 6,
    Timeout = 7,
    Busy = 8,
    Overflow = 9,
    Unsupported = 10,
    Permission = 11,
    Parse = 12,
    OpsCompile = 13,
    OpsPlan = 14,
    OpsCache = 15,
    KvExhausted = 16,
    KvState = 17,
    KvAlignment = 18,
    CacheMiss = 19,
    CacheState = 20,
    ServeRejected = 21,
    ServeInternal = 22,
    Residency = 23,
    Internal = 24,
};

// Compact value-type error descriptor (16 B on 64-bit, <= 24 B guaranteed).
// `ctx` must refer to static-duration storage (e.g. a literal) so no heap allocation occurs.
struct Error {
    ErrCode code = ErrCode::Ok;
    int32_t sys_errno = 0;
    const char* ctx = nullptr;
};

static_assert(std::is_trivially_copyable_v<Error>, "g2m::Error must be trivially copyable");
static_assert(std::is_standard_layout_v<Error>, "g2m::Error must be standard layout");
static_assert(sizeof(Error) <= 24, "g2m::Error must fit within 24 bytes");

constexpr Error make_error(ErrCode code, const char* ctx = nullptr, int32_t sys_errno = 0) noexcept {
    return Error{code, sys_errno, ctx};
}

#if defined(__cpp_lib_expected) && __cpp_lib_expected >= 202202L && defined(G2M_USE_STD_EXPECTED)

// Opt-in C++23 standard library hook (unused under C++20 builds).
template <typename E>
using Unexpected = std::unexpected<E>;

template <typename T, typename E = Error>
using Expected = std::expected<T, E>;

template <typename E>
constexpr Unexpected<std::decay_t<E>> make_unexpected(E&& e) {
    return Unexpected<std::decay_t<E>>(std::forward<E>(e));
}

#else

template <typename E>
class Unexpected {
public:
    static_assert(!std::is_same_v<std::remove_cvref_t<E>, void>, "Unexpected<void> is ill-formed");

    constexpr explicit Unexpected(const E& e) noexcept(std::is_nothrow_copy_constructible_v<E>)
        : error_(e) {}
    constexpr explicit Unexpected(E&& e) noexcept(std::is_nothrow_move_constructible_v<E>)
        : error_(std::move(e)) {}

    template <typename Err = E>
        requires(!std::is_same_v<std::remove_cvref_t<Err>, Unexpected> &&
                 !std::is_same_v<std::remove_cvref_t<Err>, std::in_place_t> &&
                 std::is_constructible_v<E, Err>)
    constexpr explicit Unexpected(Err&& e) noexcept(std::is_nothrow_constructible_v<E, Err>)
        : error_(std::forward<Err>(e)) {}

    constexpr const E& error() const& noexcept { return error_; }
    constexpr E& error() & noexcept { return error_; }
    constexpr const E&& error() const&& noexcept { return std::move(error_); }
    constexpr E&& error() && noexcept { return std::move(error_); }

private:
    E error_;
};

template <typename E>
Unexpected(E) -> Unexpected<std::decay_t<E>>;

template <typename E>
constexpr Unexpected<std::decay_t<E>> make_unexpected(E&& e) {
    return Unexpected<std::decay_t<E>>(std::forward<E>(e));
}

namespace detail {
template <typename T>
struct IsUnexpected : std::false_type {};
template <typename E>
struct IsUnexpected<Unexpected<E>> : std::true_type {};
template <typename T>
inline constexpr bool is_unexpected_v = IsUnexpected<std::remove_cvref_t<T>>::value;
}  // namespace detail

template <typename T, typename E = Error>
class [[nodiscard]] Expected {
public:
    static_assert(!std::is_same_v<std::remove_cvref_t<E>, void>, "Expected error type cannot be void");
    static_assert(!std::is_reference_v<T>, "Expected value type cannot be a reference");

    using value_type = T;
    using error_type = E;

    constexpr Expected() noexcept(std::is_nothrow_default_constructible_v<T>)
        requires std::is_default_constructible_v<T>
        : storage_(std::in_place_index<0>) {}

    constexpr Expected(const Expected&) = default;
    constexpr Expected(Expected&&) = default;
    constexpr Expected& operator=(const Expected&) = default;
    constexpr Expected& operator=(Expected&&) = default;
    constexpr ~Expected() = default;

    template <typename... Args>
        requires std::is_constructible_v<T, Args...>
    constexpr explicit Expected(std::in_place_t, Args&&... args) noexcept(
        std::is_nothrow_constructible_v<T, Args...>)
        : storage_(std::in_place_index<0>, std::forward<Args>(args)...) {}

    template <typename U = T>
        requires(!std::is_same_v<std::remove_cvref_t<U>, Expected> &&
                 !std::is_same_v<std::remove_cvref_t<U>, std::in_place_t> &&
                 !detail::is_unexpected_v<U> &&
                 std::is_constructible_v<T, U>)
    constexpr explicit(!std::is_convertible_v<U, T>) Expected(U&& v) noexcept(
        std::is_nothrow_constructible_v<T, U>)
        : storage_(std::in_place_index<0>, std::forward<U>(v)) {}

    template <typename G>
        requires std::is_constructible_v<E, const G&>
    constexpr explicit(!std::is_convertible_v<const G&, E>) Expected(const Unexpected<G>& u) noexcept(
        std::is_nothrow_constructible_v<E, const G&>)
        : storage_(std::in_place_index<1>, u.error()) {}

    template <typename G>
        requires std::is_constructible_v<E, G>
    constexpr explicit(!std::is_convertible_v<G, E>) Expected(Unexpected<G>&& u) noexcept(
        std::is_nothrow_constructible_v<E, G>)
        : storage_(std::in_place_index<1>, std::move(u.error())) {}

    constexpr bool has_value() const noexcept { return storage_.index() == 0; }
    constexpr explicit operator bool() const noexcept { return has_value(); }

    constexpr T& value() & {
        assert(has_value());
        return std::get<0>(storage_);
    }
    constexpr const T& value() const& {
        assert(has_value());
        return std::get<0>(storage_);
    }
    constexpr T&& value() && {
        assert(has_value());
        return std::get<0>(std::move(storage_));
    }
    constexpr const T&& value() const&& {
        assert(has_value());
        return std::get<0>(std::move(storage_));
    }

    constexpr T& operator*() & noexcept {
        assert(has_value());
        return *std::get_if<0>(&storage_);
    }
    constexpr const T& operator*() const& noexcept {
        assert(has_value());
        return *std::get_if<0>(&storage_);
    }
    constexpr T&& operator*() && noexcept {
        assert(has_value());
        return std::move(*std::get_if<0>(&storage_));
    }
    constexpr const T&& operator*() const&& noexcept {
        assert(has_value());
        return std::move(*std::get_if<0>(&storage_));
    }

    constexpr T* operator->() noexcept {
        assert(has_value());
        return std::get_if<0>(&storage_);
    }
    constexpr const T* operator->() const noexcept {
        assert(has_value());
        return std::get_if<0>(&storage_);
    }

    constexpr E& error() & noexcept {
        assert(!has_value());
        return *std::get_if<1>(&storage_);
    }
    constexpr const E& error() const& noexcept {
        assert(!has_value());
        return *std::get_if<1>(&storage_);
    }
    constexpr E&& error() && noexcept {
        assert(!has_value());
        return std::move(*std::get_if<1>(&storage_));
    }
    constexpr const E&& error() const&& noexcept {
        assert(!has_value());
        return std::move(*std::get_if<1>(&storage_));
    }

    template <typename U>
    constexpr T value_or(U&& default_value) const& {
        return has_value() ? *std::get_if<0>(&storage_) : static_cast<T>(std::forward<U>(default_value));
    }
    template <typename U>
    constexpr T value_or(U&& default_value) && {
        return has_value() ? std::move(*std::get_if<0>(&storage_))
                           : static_cast<T>(std::forward<U>(default_value));
    }

private:
    std::variant<T, E> storage_;
};

template <typename E>
class [[nodiscard]] Expected<void, E> {
public:
    static_assert(!std::is_same_v<std::remove_cvref_t<E>, void>, "Expected error type cannot be void");

    using value_type = void;
    using error_type = E;

    constexpr Expected() noexcept : storage_(std::in_place_index<0>) {}
    constexpr explicit Expected(std::in_place_t) noexcept : storage_(std::in_place_index<0>) {}

    constexpr Expected(const Expected&) = default;
    constexpr Expected(Expected&&) = default;
    constexpr Expected& operator=(const Expected&) = default;
    constexpr Expected& operator=(Expected&&) = default;
    constexpr ~Expected() = default;

    template <typename G>
        requires std::is_constructible_v<E, const G&>
    constexpr explicit(!std::is_convertible_v<const G&, E>) Expected(const Unexpected<G>& u) noexcept(
        std::is_nothrow_constructible_v<E, const G&>)
        : storage_(std::in_place_index<1>, u.error()) {}

    template <typename G>
        requires std::is_constructible_v<E, G>
    constexpr explicit(!std::is_convertible_v<G, E>) Expected(Unexpected<G>&& u) noexcept(
        std::is_nothrow_constructible_v<E, G>)
        : storage_(std::in_place_index<1>, std::move(u.error())) {}

    constexpr bool has_value() const noexcept { return storage_.index() == 0; }
    constexpr explicit operator bool() const noexcept { return has_value(); }

    constexpr void value() const {
        assert(has_value());
        (void)std::get<0>(storage_);
    }
    constexpr void operator*() const noexcept { assert(has_value()); }

    constexpr E& error() & noexcept {
        assert(!has_value());
        return *std::get_if<1>(&storage_);
    }
    constexpr const E& error() const& noexcept {
        assert(!has_value());
        return *std::get_if<1>(&storage_);
    }
    constexpr E&& error() && noexcept {
        assert(!has_value());
        return std::move(*std::get_if<1>(&storage_));
    }
    constexpr const E&& error() const&& noexcept {
        assert(!has_value());
        return std::move(*std::get_if<1>(&storage_));
    }

private:
    std::variant<std::monostate, E> storage_;
};

#endif

}  // namespace g2m
