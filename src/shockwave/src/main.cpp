#include <atomic>
#include <memory>

#include <args.hxx>
#include <catch2/catch_session.hpp>
#include <fmt/core.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "utils.hpp"

#ifdef CUDA_ENABLED
// NOLINTNEXTLINE(*-avoid-non-const-global-variables)
static std::atomic<bool> prefers_cuda_ = false;

auto prefers_cuda() -> bool { return prefers_cuda_; }
#endif

auto main(int argc, char **argv) -> int {
    args::ArgumentParser parser("This is a test program.",
                                "This goes after the options.");
    args::HelpFlag help(parser, "help", "Display this help menu",
                        {'h', "help"});
    args::Command test(parser, "test", "Run the test suite");
    args::PositionalList<std::string> test_args(test, "test_args",
                                                "Test arguments");

    args::Flag debug(parser, "debug", "Enable debug logging", {"debug"});
#ifdef CUDA_ENABLED
    args::Flag cuda(parser, "cuda", "Use CUDA", {"cuda"});
#endif

    try {
        parser.ParseCLI(argc, argv);
    } catch (const args::Help &) {
        std::cout << parser;
        return 0;
    } catch (const args::ParseError &e) {
        std::cerr << e.what() << std::endl;
        std::cerr << parser;
        return 1;
    }

#ifdef CUDA_ENABLED
    if (cuda || (std::getenv("SPARTAN_CUDA") != nullptr &&
                 std::string(std::getenv("SPARTAN_CUDA")) == "1")) {
        prefers_cuda_ = true;
    }
#endif

    if (debug) {
        spdlog::set_automatic_registration(false);
        // Force color mode -- useful when piping to head or tail
        {
            const auto console_sink =
                std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
            console_sink->set_color_mode(spdlog::color_mode::always);
            const auto logger =
                std::make_shared<spdlog::logger>("", console_sink);
            spdlog::set_default_logger(logger);
        }
        spdlog::set_level(spdlog::level::debug);
    }

    if (test) {
        // Some hacks
        size_t catch2_argc = test_args->size() + 1;
        std::vector<const char *> catch2_argv(catch2_argc);
        catch2_argv[0] = argv[0];
        for (size_t i = 0; i < test_args->size(); ++i) {
            catch2_argv[i + 1] = test_args->at(i).c_str();
        }
        return Catch::Session().run(static_cast<int>(catch2_argc),
                                    catch2_argv.data());
    }
    return 0;
}