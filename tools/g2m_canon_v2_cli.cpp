// SPDX-License-Identifier: Apache-2.0
// Lightweight pure-CPU CLI helper for automated Rust <-> C++ differential fuzzing of
// `utf8_canon_sha256_b256_v2` prefix hashing (zero SynapseAI dependency).
// Reads JSONL OpenAI request objects from stdin (or a file path arg) and emits
// one JSON summary line per request with `seed`, `block_count`, `blocks`, and `tail_markers`.

#include "g2m/canon_prefix_hash.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::ifstream file_in;
    std::istream* in = &std::cin;
    if (argc > 1 && std::string(argv[1]) != "-") {
        file_in.open(argv[1]);
        if (!file_in) {
            std::cerr << "g2m_canon_v2_cli: failed to open input file: " << argv[1] << "\n";
            return 2;
        }
        in = &file_in;
    }

    std::string line;
    size_t line_no = 0;
    while (std::getline(*in, line)) {
        ++line_no;
        size_t s = 0;
        while (s < line.size() && (line[s] == ' ' || line[s] == '\t' || line[s] == '\r' || line[s] == '\n')) ++s;
        if (s == line.size()) continue;
        nlohmann::ordered_json body;
        try {
            body = nlohmann::ordered_json::parse(line);
        } catch (const std::exception& e) {
            std::cerr << "g2m_canon_v2_cli: line " << line_no << ": invalid JSON: " << e.what() << "\n";
            return 2;
        }
        const auto summary = g2m::compute_canon_prefix_summary_v2(body, 0u, 256u, nullptr);
        nlohmann::json blocks = nlohmann::json::array();
        for (const auto& b : summary.full_bindings) {
            blocks.push_back(b.key.hex32());
        }
        nlohmann::ordered_json rec;
        rec["seed"] = summary.seed.hex32();
        rec["block_count"] = summary.full_bindings.size();
        rec["blocks"] = std::move(blocks);
        rec["tail_markers"] = summary.tail_markers;
        std::cout << rec.dump() << "\n";
    }
    return 0;
}
