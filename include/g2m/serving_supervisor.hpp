// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic Prometheus text formatter & multi-rank POSIX process supervisor.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>

namespace g2m {

// Helper for emitting consistent Prometheus exposition format lines (deduplicated across backends).
class PrometheusTextWriter {
public:
    explicit PrometheusTextWriter(std::string& out) : out_(out) {}

    void add_u64(const char* name, const char* help, const char* type, uint64_t val) {
        out_ += "# HELP ";
        out_ += name;
        out_ += ' ';
        out_ += help;
        out_ += "\n# TYPE ";
        out_ += name;
        out_ += ' ';
        out_ += type;
        out_ += '\n';
        out_ += name;
        out_ += ' ';
        out_ += std::to_string(val);
        out_ += '\n';
    }

    void add_f64(const char* name, const char* help, const char* type, double val) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.6f", val);
        out_ += "# HELP ";
        out_ += name;
        out_ += ' ';
        out_ += help;
        out_ += "\n# TYPE ";
        out_ += name;
        out_ += ' ';
        out_ += type;
        out_ += '\n';
        out_ += name;
        out_ += ' ';
        out_ += buf;
        out_ += '\n';
    }

    void add_u64(const char* name, const char* type, uint64_t val) {
        out_ += "# TYPE ";
        out_ += name;
        out_ += ' ';
        out_ += type;
        out_ += '\n';
        out_ += name;
        out_ += ' ';
        out_ += std::to_string(val);
        out_ += '\n';
    }

    void add_f64(const char* name, const char* type, double val) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.6f", val);
        out_ += "# TYPE ";
        out_ += name;
        out_ += ' ';
        out_ += type;
        out_ += '\n';
        out_ += name;
        out_ += ' ';
        out_ += buf;
        out_ += '\n';
    }

private:
    std::string& out_;
};

struct SupervisorHooks {
    std::string log_prefix = "[g2m_server]";
    // Executed inside each forked child process (returns exit code for ::_exit).
    std::function<int(int rank)> run_child;
    // Called if fork() fails mid-loop to allow parent cleanup before returning 1.
    std::function<void()> on_fork_failed;
    // Called in the parent right after all children are forked and the signal handlers are
    // installed (before the reap loop starts). Used to arm parent-only background threads.
    std::function<void()> on_after_fork;
    // Called once when the first shutdown signal arrives (SIGINT/SIGTERM).
    std::function<void(int sig, bool rank0_alive)> on_signal;
    // Called when a child exits (return true if shutdown should begin immediately).
    std::function<void(int rank, int rc, bool any_alive, bool& shutdown_started)> on_child_exit;
    // Called when elapsed >= escal_ratio * timeout_ms (or 2nd signal arrives).
    // Returns true if rank `r` should receive a fallback SIGTERM.
    std::function<bool(int rank, bool rank0_alive)> on_escalate_sigterm;
    double escalate_ratio = 0.5;
    // Called periodically in the parent wait loop (~50 Hz) for lightweight telemetry publishing.
    std::function<void()> on_tick;
    // Called after all children are reaped when shutdown completed cleanly.
    std::function<void(double teardown_ms, bool forced_sigkill, int worst_rc)> on_done;
};

// Fork `world_size` children, manage SIGINT/SIGTERM graceful teardown with timeout SIGKILL escalation,
// and propagate unexpected worker crashes so rank 0 never hangs waiting at a barrier.
[[nodiscard]] int run_multi_rank_supervisor(int world_size, int shutdown_timeout_sec, const SupervisorHooks& hooks);

}  // namespace g2m
