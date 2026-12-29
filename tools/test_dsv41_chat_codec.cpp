// Offline byte-for-byte parity & streaming stress test for g2m::dsv41_codec
#include "g2m/dsv41_chat_codec.hpp"

#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace g2m::dsv41_codec;

static void test_streaming_chunk_sizes(const std::string& full_text,
                                       bool enable_thinking,
                                       const std::string& exp_reasoning,
                                       const std::string& exp_content,
                                       const std::vector<std::pair<std::string, std::string>>& exp_calls) {
    for (size_t step : {size_t(1), size_t(2), size_t(3), size_t(7), size_t(19), size_t(64), full_text.size()}) {
        std::string got_r, got_c;
        std::vector<ParsedToolCall> got_calls;
        Dsv41StreamParser parser(enable_thinking, /*parse_tools=*/true, /*req_id=*/42, {
            [&](const std::string& d) { got_r += d; return true; },
            [&](const std::string& d) { got_c += d; return true; },
            [&]([[maybe_unused]] size_t idx, const ParsedToolCall& tc) {
                assert(idx == got_calls.size());
                got_calls.push_back(tc);
                return true;
            },
            nullptr,
            nullptr,
        });
        for (size_t off = 0; off < full_text.size(); off += step) {
            parser.push(std::string_view(full_text).substr(off, std::min(step, full_text.size() - off)));
            if (parser.calls_closed()) break;
        }
        parser.finish();
        if (got_r != exp_reasoning) {
            std::fprintf(stderr, "FAIL reasoning step=%zu:\nGOT: [%s]\nEXP: [%s]\n", step, got_r.c_str(), exp_reasoning.c_str());
            std::exit(1);
        }
        if (got_c != exp_content) {
            std::fprintf(stderr, "FAIL content step=%zu:\nGOT: [%s]\nEXP: [%s]\n", step, got_c.c_str(), exp_content.c_str());
            std::exit(1);
        }
        if (got_calls.size() != exp_calls.size()) {
            std::fprintf(stderr, "FAIL calls count step=%zu: got=%zu exp=%zu\n", step, got_calls.size(), exp_calls.size());
            std::exit(1);
        }
        for (size_t i = 0; i < exp_calls.size(); ++i) {
            if (got_calls[i].name != exp_calls[i].first || got_calls[i].arguments_json != exp_calls[i].second) {
                std::fprintf(stderr, "FAIL call[%zu] step=%zu:\nGOT: %s %s\nEXP: %s %s\n",
                             i, step, got_calls[i].name.c_str(), got_calls[i].arguments_json.c_str(),
                             exp_calls[i].first.c_str(), exp_calls[i].second.c_str());
                std::exit(1);
            }
            // Must be valid JSON!
            assert(ojson::accept(got_calls[i].arguments_json));
        }
    }
}

int main(int argc, char** argv) {
    // Mode 1: if passed `--encode-case <json_file>`, read JSON {messages, tools, enable_thinking, reasoning_effort} and print encoded prompt to stdout!
    if (argc == 3 && std::string(argv[1]) == "--encode-case") {
        std::ifstream f(argv[2]);
        std::stringstream ss;
        ss << f.rdbuf();
        const ojson j = ojson::parse(ss.str());
        ChatEncodeOptions opt;
        opt.enable_thinking = j.value("enable_thinking", false);
        opt.reasoning_effort = j.value("reasoning_effort", 75);
        opt.drop_thinking = j.value("drop_thinking", true);
        const ojson* tools_p = (j.contains("tools") && !j["tools"].is_null()) ? &j["tools"] : nullptr;
        const ojson* rf_p = (j.contains("response_format") && !j["response_format"].is_null()) ? &j["response_format"] : nullptr;
        std::cout << encode_dsv41_chat(j.at("messages"), tools_p, rf_p, opt);
        return 0;
    }

    // Mode 2: built-in unit tests for DSML non-stream & stream decoding (including user's real bash command + duplicate calls block!)
    const std::string real_dsh_output =
        "先检查宿主机状态和 TrueNAS 端口。 </think>"
        "I'll pick up where the investigation left off.\n\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"bash\">\n"
        "<｜DSML｜ parameter name=\"command\" string=\"true\">date /t & time /t</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"bash\">\n"
        "<｜DSML｜ parameter name=\"command\" string=\"true\">curl -s -m 5 -w \"pve_8006=%{http_code}\\n\" -k https://198.51.100.10:8006/</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"timeout\" string=\"false\">10</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"tags\" string=\"false\">[\"net\", \"pve\"]</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>\n\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"bash\">\n"
        "<｜DSML｜ parameter name=\"command\" string=\"true\">DUPLICATE SHOULD BE IGNORED</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";

    const std::vector<std::pair<std::string, std::string>> exp_calls = {
        {"bash", "{\"command\": \"date /t & time /t\"}"},
        {"bash", "{\"command\": \"curl -s -m 5 -w \\\"pve_8006=%{http_code}\\\\n\\\" -k https://198.51.100.10:8006/\", \"timeout\": 10, \"tags\": [\"net\", \"pve\"]}"},
    };

    // Non-streaming check
    const auto parsed = parse_dsv41_completion(real_dsh_output, /*enable_thinking=*/true, /*parse_tools=*/true, 7);
    assert(parsed.reasoning_content == "先检查宿主机状态和 TrueNAS 端口。 ");
    assert(parsed.content == "I'll pick up where the investigation left off.");
    assert(parsed.tool_calls.size() == 2);
    assert(parsed.tool_calls[0].name == exp_calls[0].first);
    assert(parsed.tool_calls[0].arguments_json == exp_calls[0].second);
    assert(parsed.tool_calls[1].name == exp_calls[1].first);
    assert(parsed.tool_calls[1].arguments_json == exp_calls[1].second);

    // Streaming check across all chunk sizes (1B..full) including UTF-8 safety & duplicate block suppression!
    test_streaming_chunk_sizes(real_dsh_output, true,
                               "先检查宿主机状态和 TrueNAS 端口。 ",
                               "I'll pick up where the investigation left off.",
                               exp_calls);

    // Empty arguments tool call
    const std::string empty_arg_out =
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"get_time\">\n"
        "\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    test_streaming_chunk_sizes(empty_arg_out, false, "", "", {{"get_time", "{}"}});

    // Malformed / truncated block fallback (must preserve raw text, not silently drop!)
    {
        std::string got_c;
        Dsv41StreamParser p(false, true, 99, {
            [](const std::string&) { return true; },
            [&](const std::string& d) { got_c += d; return true; },
            [](size_t, const ParsedToolCall&) { return true; },
            nullptr,
            nullptr,
        });
        p.push("prefix\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"broken");
        p.finish();
        assert(got_c == "prefix<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"broken");
    }

    // Closed but unparseable calls block fallback (e.g. malformed invoke tag inside closed <｜DSML｜ calls>...</｜DSML｜ calls>)
    for (size_t step : {size_t(1), size_t(5), size_t(19), size_t(256)}) {
        const std::string bad_closed =
            "pre\n\n<｜DSML｜ calls>\n<｜DSML｜ parameter name=\"x\">val</｜DSML｜ parameter>\n</｜DSML｜ calls>tail";
        std::string got_c;
        size_t tc_cnt = 0;
        Dsv41StreamParser p(false, true, 100, {
            [](const std::string&) { return true; },
            [&](const std::string& d) { got_c += d; return true; },
            [&](size_t, const ParsedToolCall&) { ++tc_cnt; return true; },
            nullptr,
            nullptr,
        });
        for (size_t off = 0; off < bad_closed.size(); off += step) {
            p.push(std::string_view(bad_closed).substr(off, std::min(step, bad_closed.size() - off)));
        }
        p.finish();
        assert(tc_cnt == 0);
        assert(got_c == "pre<｜DSML｜ calls>\n<｜DSML｜ parameter name=\"x\">val</｜DSML｜ parameter>\n</｜DSML｜ calls>tail");
    }

    // Incremental tool_calls streaming (on_tool_call_start + multiple on_tool_call_args deltas) + literal DSML tags inside string param!
    {
        const std::string embedded_dsml =
            "Editing file.\n\n"
            "<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"write\">\n"
            "<｜DSML｜ parameter name=\"path\" string=\"true\">codec.hpp</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"content\" string=\"true\">const char* a = \"</｜DSML｜ invoke>\";\n"
            "const char* b = \"</｜DSML｜ calls>\";\n"
            "// 中文 UTF-8 测试内容重复填充确保触发多次增量切片流式输出！</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>";

        // Non-streaming must preserve embedded </｜DSML｜ invoke> & </｜DSML｜ calls> intact
        const auto np = parse_dsv41_completion(embedded_dsml, false, true, 77);
        assert(np.content == "Editing file.");
        assert(np.tool_calls.size() == 1);
        assert(np.tool_calls[0].name == "write");
        assert(ojson::accept(np.tool_calls[0].arguments_json));
        const auto np_args = ojson::parse(np.tool_calls[0].arguments_json);
        assert(np_args.at("path") == "codec.hpp");
        assert(np_args.at("content").get<std::string>().find("</｜DSML｜ invoke>") != std::string::npos);
        assert(np_args.at("content").get<std::string>().find("</｜DSML｜ calls>") != std::string::npos);

        // Streaming across chunk sizes 1..full must emit >5 incremental arg deltas and match non-streaming byte-for-byte!
        for (size_t step : {size_t(1), size_t(3), size_t(7), size_t(19), embedded_dsml.size()}) {
            std::string got_c, got_id, got_name, got_args;
            size_t start_cnt = 0, arg_chunks = 0;
            Dsv41StreamParser p(false, true, 77, {
                [](const std::string&) { return true; },
                [&](const std::string& d) { got_c += d; return true; },
                nullptr,
                [&]([[maybe_unused]] size_t idx, const std::string& id, const std::string& name) {
                    assert(idx == 0);
                    got_id = id;
                    got_name = name;
                    ++start_cnt;
                    return true;
                },
                [&]([[maybe_unused]] size_t idx, const std::string& delta) {
                    assert(idx == 0);
                    got_args += delta;
                    ++arg_chunks;
                    return true;
                },
            });
            for (size_t off = 0; off < embedded_dsml.size(); off += step) {
                p.push(std::string_view(embedded_dsml).substr(off, std::min(step, embedded_dsml.size() - off)));
                if (p.calls_closed()) break;
            }
            p.finish();
            assert(got_c == "Editing file.");
            assert(start_cnt == 1 && got_name == "write" && got_id == "call_g2m_77_0");
            if (step <= 7) assert(arg_chunks > 10);
            assert(got_args == np.tool_calls[0].arguments_json);
            assert(ojson::accept(got_args));
        }
    }

    // parallel_tool_calls=false (max_tool_calls=1) must emit only the first invoke and close immediately!
    {
        const auto p1 = parse_dsv41_completion(real_dsh_output, true, true, 88, /*max_tool_calls=*/1);
        assert(p1.tool_calls.size() == 1);
        assert(p1.tool_calls[0].arguments_json == exp_calls[0].second);
    }

    // Graceful recovery when model omits `</｜DSML｜ invoke>` right before `</｜DSML｜ calls>`
    {
        const std::string omitted_inv_close =
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"pwsh\">\n"
            "<｜DSML｜ parameter name=\"command\" string=\"true\">Get-Date</｜DSML｜ parameter>\n"
            "</｜DSML｜ calls>";
        const auto pr = parse_dsv41_completion(omitted_inv_close, false, true, 91);
        assert(pr.tool_calls.size() == 1);
        assert(pr.tool_calls[0].name == "pwsh");
        assert(pr.tool_calls[0].arguments_json == "{\"command\": \"Get-Date\"}");
    }

    // tool_choice prompt encoding: default auto+parallel adds 0 bytes; required/function/no-parallel adds directive
    {
        const ojson msgs = ojson::array({{{"role", "user"}, {"content", "hi"}}});
        ChatEncodeOptions base_opt;
        const std::string s_def = encode_dsv41_chat(msgs, nullptr, nullptr, base_opt);
        ChatEncodeOptions req_opt = base_opt;
        req_opt.tool_choice_mode = "required";
        const std::string s_req = encode_dsv41_chat(msgs, nullptr, nullptr, req_opt);
        assert(s_req.find("MUST invoke at least one") != std::string::npos);
        assert(s_def.find("[Instruction:") == std::string::npos);

        ChatEncodeOptions fn_opt = base_opt;
        fn_opt.tool_choice_mode = "function";
        fn_opt.forced_tool_name = "pwsh";
        fn_opt.parallel_tool_calls = false;
        const std::string s_fn = encode_dsv41_chat(msgs, nullptr, nullptr, fn_opt);
        assert(s_fn.find("tool named \"pwsh\"") != std::string::npos);
        assert(s_fn.find("at most ONE tool") != std::string::npos);
    }

    std::printf("test_dsv41_chat_codec: ALL BUILTIN TESTS PASS!\n");
    return 0;
}
