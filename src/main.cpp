// Unified CLI entrypoint for Gated DeltaNet 2PC (standalone mixers & 24-layer proxy).

#include "gdn2pc/runner.hpp"

namespace gdn2pc {
int entry(int argc, char** argv) {
    bool bench = false, test = false, unix_test = false, synthetic = false, unix_synthetic = false;
    std::string path;
    Source source{512, 1, -1, {}};
    int reps = 3, threads = 1;
    Mode mode = Mode::fused;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&] {
            check(i + 1 < argc, "missing command-line value");
            return std::string(argv[++i]);
        };
        if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: gdn2pc [ACTION] [OPTIONS]\n"
                      << "Actions (choose one):\n"
                      << "  --selftest | --selftest-unix          Run built-in multi-shape verification suite\n"
                      << "  --verify-synthetic | --verify-synthetic-unix  Verify one shape/mode against oracle\n"
                      << "  --verify-fixture FILE                 Verify exported checkpoint fixture\n"
                      << "  --bench                               Run timed benchmark repetitions\n"
                      << "Options:\n"
                      << "  --mode MODE     wy_serial | wy_fused_serial | wy_hybrid3 | wy_fused_hybrid3\n"
                      << "                  softmax_attn | e2e_hybrid | e2e_hybrid_h3 | e2e_all_attn\n"
                      << "  --T N           Sequence length (<= 8192)\n"
                      << "  --heads H       Number of heads (<= 16)\n"
                      << "  --layers L      Layer count for e2e_* modes (default 24)\n"
                      << "  --reps R        Benchmark repetitions (default 3)\n"
                      << "  --threads N     Worker threads per computing party\n"
                      << "  --dealer-threads N  Dealer worker threads\n"
                      << "  Synthetic WY controls: --log-intervals (serial), --local-sum (fused),\n"
                      << "    --compact-tree and --group-size 2|4|8 (tree schedules)\n"
                      << "  --gap-ars       Enable optional single-phase gap-bit ARS (|x+h| < 2^62)\n"
                      << "  --gpu           Enable CUDA acceleration (GPU binary only)\n"
                      << "  --rtt-ms X      Emulated per-exchange RTT in ms\n"
                      << "  --bw-mbps X     Emulated aggregate bandwidth in Mbit/s\n"
                      << "  --cache-gib G   Wire LRU cache limit in GiB\n"
                      << "  --pin-cpus      Pin P0/P1 to NUMA nodes 0/1\n";
            return 0;
        } else if (arg == "--selftest")
            test = true;
        else if (arg == "--selftest-unix")
            unix_test = true;
        else if (arg == "--scratch-dir")
            scratch_dir = value();
        else if (arg == "--rtt-ms")
            pacing.rtt_ms = decimal(value());
        else if (arg == "--bw-mbps")
            pacing.bw_mbps = decimal(value());
        else if (arg == "--bench")
            bench = true;
        else if (arg == "--verify-synthetic-unix")
            unix_synthetic = true;
        else if (arg == "--verify-synthetic")
            synthetic = true;
        else if (arg == "--verify-fixture")
            path = value();
        else if (arg == "--T")
            source.length = integer(value());
        else if (arg == "--heads")
            source.heads = integer(value());
        else if (arg == "--reps")
            reps = integer(value());
        else if (arg == "--threads")
            threads = integer(value());
        else if (arg == "--mode")
            mode = parse_mode(value());
        else if (arg == "--gpu")
            use_gpu = true;
        else if (arg == "--gpu-dcf")
            use_gpu_dcf = true;
        else if (arg == "--gpu-dealer")
            use_gpu_dealer = true;
        else if (arg == "--compact-tree")
            compact_tree = true;
        else if (arg == "--group-size")
            group_size = integer(value());
        else if (arg == "--log-intervals")
            log_intervals = true;
        else if (arg == "--local-sum")
            local_sum = true;
        else if (arg == "--gap-ars")
            use_gap_ars = true;
        else if (arg == "--no-shm")
            use_shm = false;
        else if (arg == "--pin-shm")
            pin_shm = true;
        else if (arg == "--pin-cpus")
            pin_cpus = true;
        else if (arg == "--dealer-threads")
            dealer_threads = integer(value());
        else if (arg == "--layers")
            e2e_layers = integer(value());
        else if (arg == "--cache-gib")
            cache_limit_bytes = static_cast<std::size_t>(integer(value())) << 30;
        else if (arg == "--gpu-device")
            gpu_device = std::stoi(value());
        else
            throw std::runtime_error("unknown command-line argument " + arg);
    }
#ifndef USE_CUDA
    check(!use_gpu && !use_gpu_dealer, "--gpu/--gpu-dealer requested but binary was compiled without -DUSE_CUDA");
#endif
    check(test + unix_test + bench + synthetic + unix_synthetic + !path.empty() == 1,
          "use --selftest, --selftest-unix, --verify-synthetic, --verify-fixture FILE, or --bench");
    check(source.length <= 8192 && source.heads <= 16, "T or head count exceeds supported shape");
    if (compact_tree || group_size != 8 || log_intervals || local_sum) {
        check(synthetic || unix_synthetic, "these comparisons require synthetic verification");
        check(group_size == 2 || group_size == 4 || group_size == 8, "group size must be 2, 4 or 8");
        check(!(compact_tree || group_size != 8) || mode == Mode::hybrid || mode == Mode::fused,
              "tree options require a grouped WY schedule");
        check(!log_intervals || mode == Mode::serial, "log comparison uses wy_serial");
        check(!local_sum || fused_boundary(mode), "local sum requires a fused WY schedule");
        check(!use_gap_ars && !use_gpu && !use_gpu_dealer, "comparisons use default CPU shifts");
    }
    if (synthetic || unix_synthetic) {
        verify_one(source, mode, threads, synthetic);
    } else if (test || unix_test) {
        selftest(threads, test);
    } else if (!path.empty()) {
        source = fixture(path);
        const bool tcp = true;
        const auto serial = verify_one(source, Mode::serial, threads, tcp);
        const auto fused_serial = verify_one(source, Mode::fused_serial, threads, tcp);
        compare_fused(source, Mode::fused_serial, serial, fused_serial);
        const auto unfused = verify_one(source, Mode::hybrid, threads, tcp);
        const auto fused = verify_one(source, Mode::fused, threads, tcp);
        compare_fused(source, Mode::fused, unfused, fused);
    } else {
        for (int rep = 1; rep <= reps; ++rep) {
            // A dedicated dealer/driver per repetition resets its RSS high-water mark.
            const auto pid = fork();
            check(pid >= 0, "fork for repetition failed");
            if (pid == 0) {
                try {
                    const auto result = execute(source, mode, false, threads);
                    print_run(source, mode, result, "bench", rep, threads);
                    _exit(0);
                } catch (const std::exception& error) {
                    std::cerr << error.what() << std::endl;
                    _exit(1);
                }
            }
            check(wait_for(pid) == 0, "benchmark repetition failed");
        }
    }
    return 0;
}
} // namespace gdn2pc

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::cout << std::setprecision(17);
    try {
        return gdn2pc::entry(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "gdn2pc: " << error.what() << std::endl;
        return 1;
    }
}
