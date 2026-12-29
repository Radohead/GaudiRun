// g2m runtime: one Gaudi2 device per OS process, HBM/host buffers, Synapse streams & events.
#pragma once

#include "g2m/dtype.hpp"

#include <synapse_api.h>

#include <cstdint>
#include <memory>
#include <string>

namespace g2m {

void check(synStatus status, const char* operation);

synDataType sdk_type(DType type);

struct DeviceMemory { uint64_t live, peak; };
DeviceMemory device_memory();

namespace detail { struct DeviceState; }

struct DeviceInfo {
    std::string name, driver;
    uint32_t id = 0;
    uint32_t module_id = 0;
    uint64_t free_bytes = 0, total_bytes = 0;
};

// One acquired Gaudi2 per process. Pass module_id >= 0 to bind a specific HL-225 module,
// or module_id = -1 to acquire via HABANA_VISIBLE_MODULES / first available Gaudi2.
class Device {
public:
    explicit Device(int module_id = -1, bool init_hccl = true);
    DeviceInfo info() const;
    void synchronize() const;
    synDeviceId id() const;
    uint64_t shared_workspace(uint64_t bytes) const;
    const std::shared_ptr<detail::DeviceState>& state() const { return state_; }
private:
    std::shared_ptr<detail::DeviceState> state_;
};

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const Device& device, uint64_t bytes);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&&) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&&) noexcept;
    uint64_t address() const { return address_; }
    uint64_t size() const { return bytes_; }
    const std::shared_ptr<detail::DeviceState>& state() const { return state_; }
private:
    void reset() noexcept;
    std::shared_ptr<detail::DeviceState> state_;
    uint64_t address_ = 0, bytes_ = 0;
};

class HostBuffer {
public:
    HostBuffer(const Device& device, uint64_t bytes);
    ~HostBuffer();
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;
    void* data() const { return data_; }
    template <class T> T* as() const { return static_cast<T*>(data_); }
    uint64_t size() const { return bytes_; }
private:
    std::shared_ptr<detail::DeviceState> state_;
    void* data_ = nullptr;
    uint64_t bytes_ = 0;
};

class Event;
class Stream {
public:
    explicit Stream(const Device& device);
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    void synchronize() const;
    void wait(const Event& event) const;
    void upload(const HostBuffer& src, uint64_t src_offset, const DeviceBuffer& dst, uint64_t dst_offset,
                uint64_t bytes) const;
    void download(const DeviceBuffer& src, uint64_t src_offset, const HostBuffer& dst, uint64_t dst_offset,
                  uint64_t bytes) const;
    void copy(const DeviceBuffer& src, uint64_t src_offset, const DeviceBuffer& dst, uint64_t dst_offset,
              uint64_t bytes) const;
    // Batched disjoint DRAM->DRAM copy (1 synMemCopyAsyncMultiple + 1 synStreamSynchronize).
    // Caller MUST guarantee all [src[i]..src[i]+bytes[i]) and [dst[i]..dst[i]+bytes[i]) ranges are pairwise disjoint.
    void copy_d2d_multi(const uint64_t* src_addrs, const uint64_t* dst_addrs, const uint64_t* sizes,
                        size_t count) const;
    void zero(const DeviceBuffer& dst, uint64_t offset, uint64_t bytes) const;
    synStreamHandle handle() const { return handle_; }
    const std::shared_ptr<detail::DeviceState>& state() const { return state_; }
private:
    std::shared_ptr<detail::DeviceState> state_;
    synStreamHandle handle_ = nullptr;
};

class Event {
public:
    explicit Event(const Device& device);
    ~Event();
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record(const Stream& stream);
    void synchronize() const;
    bool ready() const;
    bool recorded() const { return recorded_; }
    static double elapsed_ms(const Event& start, const Event& end);
    synEventHandle handle() const { return handle_; }
private:
    std::shared_ptr<detail::DeviceState> state_;
    synEventHandle handle_ = nullptr;
    bool recorded_ = false;
};

}  // namespace g2m
