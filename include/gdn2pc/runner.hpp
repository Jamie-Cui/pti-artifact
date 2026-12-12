#pragma once
// Multi-process Dealer + Party 0 + Party 1 execution harness, TCP/AF_UNIX setup, and reporting.

#include "gdn2pc/e2e_proxy.hpp"

namespace gdn2pc {

std::vector<Matrix> evaluate(Context& ctx, const Source& source, Mode mode, bool verify) {
    if (e2e_mode(mode)) {
        auto logits = evaluate_e2e(ctx, source.length, mode);
        std::vector<Matrix> result;
        if (verify && ctx.party())
            result.push_back(std::move(logits));
        return result;
    }
    Circuit g(ctx);
    std::vector<Wire> outputs;
    for (int h = 0; h < source.heads; ++h) {
        auto input = share_head(g, source, h);
        outputs.push_back(mode == Mode::softmax ? softmax(g, input) : wy(g, input, mode));
    }
    g.run();
    ctx.stats.scratch_extent_bytes = std::max<W>(ctx.stats.scratch_extent_bytes, g.cache.disk.end);
    std::vector<Matrix> result;
    if (verify && ctx.party())
        for (const auto& w : outputs)
            result.push_back(w.get());
    return result;
}
int tcp_endpoint(int id, int listener, const sockaddr_in& address) {
    int fd = -1;
    if (id == 0) {
        fd = accept(listener, nullptr, nullptr);
    } else {
        fd = socket(AF_INET, SOCK_STREAM, 0);
        check(fd >= 0, "TCP client socket creation failed");
        check(connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0,
              "TCP loopback connect failed");
    }
    check(fd >= 0, "TCP loopback accept failed");
    int enabled = 1;
    check(setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled)) == 0, "TCP_NODELAY failed");
    int buf_sz = 16 << 20;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    return fd;
}

struct Run {
    std::array<Stats, 2> parties{};
    double streaming_wall_s = 0, dealer_generation_s = 0;
    W dealer_scratch_bytes = 0;
    W dealer_rss_kb = 0, mismatches = 0, fixture_mismatches = 0;
    BoundaryErrors boundary_errors{};
    double max_abs_diff_fp64 = 0;
    Words output;
    bool tcp = true;
};

void set_threads(int threads) {
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif
}

int wait_for(pid_t pid) {
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR)
            return 1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

void pin_role_cpus(int id) {
#ifdef __linux__
    if (!pin_cpus)
        return;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(id) + "/cpulist");
    std::string line;
    int added = 0;
    if (f && std::getline(f, line)) {
        std::size_t pos = 0;
        while (pos < line.size()) {
            const auto comma = line.find(',', pos);
            const auto tok = line.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            const auto dash = tok.find('-');
            if (dash == std::string::npos) {
                const int c = std::stoi(tok);
                if (c >= 0 && c < CPU_SETSIZE) {
                    CPU_SET(c, &mask);
                    ++added;
                }
            } else {
                const int a = std::stoi(tok.substr(0, dash));
                const int b = std::stoi(tok.substr(dash + 1));
                for (int c = a; c <= b && c < CPU_SETSIZE; ++c) {
                    if (c >= 0) {
                        CPU_SET(c, &mask);
                        ++added;
                    }
                }
            }
            if (comma == std::string::npos)
                break;
            pos = comma + 1;
        }
    }
    if (added > 0) {
        sched_setaffinity(0, sizeof(mask), &mask);
        return;
    }
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (sched_getaffinity(0, sizeof(cur), &cur) != 0)
        return;
    std::vector<int> cpus;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &cur))
            cpus.push_back(c);
    if (cpus.size() < 4)
        return;
    const std::size_t half = cpus.size() / 2;
    const std::size_t lo = id == 0 ? 0 : half;
    const std::size_t hi = id == 0 ? half : cpus.size();
    for (std::size_t i = lo; i < hi; ++i)
        CPU_SET(cpus[i], &mask);
    sched_setaffinity(0, sizeof(mask), &mask);
#else
    (void)id;
#endif
}

Run execute(const Source& source, Mode mode, bool verify, int threads, bool tcp = true) {
    int listener = -1;
    sockaddr_in address{};
    if (tcp) {
        listener = socket(AF_INET, SOCK_STREAM, 0);
        check(listener >= 0, "TCP listen socket creation failed");
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t size = sizeof(address);
        if (bind(listener, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
            listen(listener, 1) != 0 ||
            getsockname(listener, reinterpret_cast<sockaddr*>(&address), &size) != 0) {
            const std::string error = std::string("TCP loopback setup failed: ") + std::strerror(errno);
            close(listener);
            throw std::runtime_error(error);
        }
    }

    std::array<std::array<int, 2>, 2> channels{{{{-1, -1}}, {{-1, -1}}}};
    std::array<int, 2> unix_peer{{-1, -1}};
    std::array<pid_t, 2> pids{{-1, -1}};
    std::array<ShmRing*, 2> shm_rings{{nullptr, nullptr}};
    bool dealer_pinned_shm = false;
    auto cleanup = [&] {
        for (auto* r : shm_rings)
            if (r)
                r->failed.store(true, std::memory_order_release);
        if (listener >= 0)
            close(listener);
        for (int fd : unix_peer)
            if (fd >= 0)
                close(fd);
        for (auto& pair : channels)
            for (int fd : pair)
                if (fd >= 0)
                    close(fd);
        for (const auto pid : pids)
            if (pid > 0)
                kill(pid, SIGTERM);
        for (const auto pid : pids)
            if (pid > 0)
                wait_for(pid);
#ifdef USE_CUDA
        if (dealer_pinned_shm) {
            for (auto* r : shm_rings)
                if (r)
                    day6_gpu::unregister_host(r->data);
            dealer_pinned_shm = false;
        }
#else
        (void)dealer_pinned_shm;
#endif
        for (auto*& r : shm_rings) {
            if (r) {
                ShmRing::destroy(r);
                r = nullptr;
            }
        }
    };

    Run result;
    result.tcp = tcp;
    const auto wall = Clock::now();
    try {
        for (auto& pair : channels)
            check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair.data()) == 0, "dealer socketpair failed");
        if (!tcp)
            check(socketpair(AF_UNIX, SOCK_STREAM, 0, unix_peer.data()) == 0, "test socketpair failed");
        if (use_shm) {
            shm_rings[0] = ShmRing::create();
            shm_rings[1] = ShmRing::create();
        }
        for (int id = 0; id < 2; ++id) {
            pids[id] = fork();
            check(pids[id] >= 0, "fork for a party failed");
            if (pids[id] == 0) {
                try {
                    close(channels[0][0]);
                    close(channels[1][0]);
                    close(channels[1 - id][1]);
                    const int link = tcp ? tcp_endpoint(id, listener, address) : unix_peer[id];
                    if (tcp)
                        close(listener);
                    else
                        close(unix_peer[1 - id]);
                    pin_role_cpus(id);
                    set_threads(threads);
                    bool party_pinned_shm = false;
#ifdef USE_CUDA
                    if (use_gpu) {
                        const int dev = gpu_device >= 0 ? gpu_device : id;
                        check(day6_gpu::init(dev), "GPU initialization failed in party process");
                        if (pin_shm && shm_rings[id])
                            party_pinned_shm =
                                day6_gpu::register_host(shm_rings[id]->data, sizeof(shm_rings[id]->data));
                    }
#else
                    (void)party_pinned_shm;
#endif
                    Context party{id == 0 ? Role::p0 : Role::p1, link, {channels[id][1], -1}, Prg{}, {},
                                  {shm_rings[id], nullptr}};
                    const auto start = Clock::now();
                    auto outputs = evaluate(party, source, mode, verify);
                    party.stats.total_s = since(start);
                    for (auto& out : outputs) {
                        for (std::size_t i = 0; i < out.size(); ++i)
                            out.z[i] = (party.first() ? out.z[i] : 0) - out.mask[i];
                        send_bytes(channels[id][1], out.z.data(), out.size() * sizeof(W));
                    }
                    party.stats.online_s = std::max(0.0, party.stats.total_s - party.stats.prep_s);
                    party.stats.peak_rss_kb = peak_rss();
                    send_object(channels[id][1], party.stats);
#ifdef USE_CUDA
                    if (party_pinned_shm && shm_rings[id])
                        day6_gpu::unregister_host(shm_rings[id]->data);
#endif
                    close(link);
                    close(channels[id][1]);
                    _exit(0);
                } catch (const std::exception& error) {
                    if (shm_rings[id])
                        shm_rings[id]->failed.store(true, std::memory_order_release);
                    std::cerr << "party" << id << ": " << error.what() << std::endl;
                    _exit(1);
                }
            }
        }
        if (tcp)
            close(listener);
        listener = -1;
        for (auto& fd : unix_peer)
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
        for (auto& pair : channels) {
            close(pair[1]);
            pair[1] = -1;
        }
        // Entropy is sampled after fork so neither party inherits the dealer seed.
        set_threads(dealer_threads > 0 ? dealer_threads : threads);
#ifdef USE_CUDA
        if (use_gpu_dealer) {
            const int ddev = gpu_device >= 0 ? gpu_device : 0;
            check(day6_gpu::init(ddev), "GPU initialization failed in dealer process");
            if (pin_shm && shm_rings[0] && shm_rings[1]) {
                const bool p0 = day6_gpu::register_host(shm_rings[0]->data, sizeof(shm_rings[0]->data));
                const bool p1 = day6_gpu::register_host(shm_rings[1]->data, sizeof(shm_rings[1]->data));
                dealer_pinned_shm = p0 && p1;
            }
        }
#endif
        Context dealer{Role::dealer, -1, {channels[0][0], channels[1][0]}, Prg(Prg::entropy()), {}, shm_rings};
        evaluate(dealer, source, mode, verify);
        if (verify) {
            if (e2e_mode(mode)) {
                Words a(E2E_VOCAB), b(E2E_VOCAB);
                recv_bytes(channels[0][0], a.data(), a.size() * sizeof(W));
                recv_bytes(channels[1][0], b.data(), b.size() * sizeof(W));
                for (std::size_t i = 0; i < a.size(); ++i)
                    a[i] += b[i];
                result.output = std::move(a);
            } else {
                for (int h = 0; h < source.heads; ++h) {
                    Words a(static_cast<std::size_t>(source.length) * D), b(a.size());
                    recv_bytes(channels[0][0], a.data(), a.size() * sizeof(W));
                    recv_bytes(channels[1][0], b.data(), b.size() * sizeof(W));
                    for (std::size_t i = 0; i < a.size(); ++i)
                        a[i] += b[i];
                    result.output.insert(result.output.end(), a.begin(), a.end());
                }
            }
        }
        for (int id = 0; id < 2; ++id)
            recv_object(channels[id][0], result.parties[id]);
        result.streaming_wall_s = since(wall);
        result.dealer_generation_s = dealer.stats.prep_s;
        result.dealer_rss_kb = peak_rss();
        result.dealer_scratch_bytes = dealer.stats.scratch_extent_bytes;
        for (auto& pid : pids) {
            const int status = wait_for(pid);
            pid = -1;
            check(status == 0, "party process failed");
        }
        const auto& a = result.parties[0];
        const auto& b = result.parties[1];
        check(a.tx_bytes == b.rx_bytes && b.tx_bytes == a.rx_bytes && a.rounds == b.rounds &&
                  a.ars_calls == b.ars_calls && a.beaver_muls == b.beaver_muls &&
                  a.dealer_bytes + b.dealer_bytes == dealer.stats.dealer_bytes,
              "party counters disagree");
        cleanup();
    } catch (...) {
        cleanup();
        throw;
    }
    if (verify) {
        if (e2e_mode(mode)) {
            const auto reference = clear_e2e_model(source.length, mode);
            for (std::size_t i = 0; i < reference.size(); ++i)
                result.mismatches += reference.z[i] != result.output[i];
        } else {
            Context clear{Role::reference, -1, {-1, -1}, Prg{}, {}, {nullptr, nullptr}};
            for (int h = 0; h < source.heads; ++h) {
                const auto input = source.input(clear, h);
                const auto reference =
                    mode == Mode::softmax ? clear_softmax(input) : clear_wy(input, mode, &result.boundary_errors);
                const auto offset = h * reference.size();
                for (std::size_t i = 0; i < reference.size(); ++i)
                    result.mismatches += reference.z[i] != result.output[offset + i];
                if (mode != Mode::softmax)
                    result.max_abs_diff_fp64 =
                        std::max(result.max_abs_diff_fp64, fp64_max_error(input, result.output.data() + offset));
                if (!source.path.empty() && mode != Mode::fused_serial) {
                    const int field = mode == Mode::serial ? 5 : mode == Mode::hybrid ? 6 : 7;
                    const auto expected = source.load_array(field, h);
                    for (std::size_t i = 0; i < expected.size(); ++i)
                        result.fixture_mismatches += expected[i] != result.output[offset + i];
                }
            }
        }
    }
    return result;
}

void print_party(const Stats& s) {
    std::cout << "{\"tx_bytes\":" << s.tx_bytes << ",\"rx_bytes\":" << s.rx_bytes
              << ",\"rounds\":" << s.rounds << ",\"ars_calls\":" << s.ars_calls
              << ",\"ars_batches\":" << s.ars_batches << ",\"beaver_muls\":" << s.beaver_muls
              << ",\"raw_open_elements\":" << s.raw_open_elements << ",\"thin_elements\":" << s.thin_elements
              << ",\"dealer_bytes\":" << s.dealer_bytes << ",\"peak_rss_kb\":" << s.peak_rss_kb
              << ",\"online_s\":" << s.online_s << ",\"prep_s\":" << s.prep_s
              << ",\"exchange_s\":" << s.exchange_s << ",\"scratch_extent_bytes\":" << s.scratch_extent_bytes
              << ",\"pacing_wait_s\":" << s.pacing_wait_s << ",\"total_s\":" << s.total_s << "}";
}

void print_run(const Source& source, Mode mode, const Run& run, const char* kind, int rep, int threads) {
    const auto& a = run.parties[0];
    const auto& b = run.parties[1];
    const W wire = a.tx_bytes + a.rx_bytes;
    const double wait = std::max(a.pacing_wait_s, b.pacing_wait_s);
    const bool verified = std::strcmp(kind, "verify") == 0;
    std::cout << "{\"kind\":\"" << kind << "\",\"transport\":\""
              << (run.tcp ? "TCP 127.0.0.1" : "AF_UNIX socketpair") << "\",\"T\":" << source.length
              << ",\"heads\":" << source.heads << ",\"mode\":\"" << name(mode) << "\",\"rep\":" << rep
              << ",\"threads_per_process\":" << threads
#ifdef _OPENMP
              << ",\"openmp\":true"
#else
              << ",\"openmp\":false"
#endif
              << ",\"gpu\":" << (use_gpu ? "true" : "false")
              << ",\"gpu_dealer\":" << (use_gpu_dealer ? "true" : "false")
              << ",\"gpu_dcf\":" << (use_gpu_dcf ? "true" : "false")
              << ",\"compact_tree\":" << (compact_tree ? "true" : "false")
              << ",\"local_sum\":" << (local_sum ? "true" : "false")
              << ",\"group_size\":" << group_size
              << ",\"log_intervals\":" << (log_intervals ? "true" : "false")
              << ",\"gap_ars\":" << (use_gap_ars ? "true" : "false")
              << ",\"shm_ipc\":" << (use_shm ? "true" : "false")
              << ",\"layers\":" << (e2e_mode(mode) ? e2e_layers : 1)
              << ",\"layer\":" << source.layer << ",\"tx_bytes\":" << a.tx_bytes
              << ",\"rx_bytes\":" << a.rx_bytes << ",\"rounds\":" << a.rounds
              << ",\"ars_calls\":" << a.ars_calls << ",\"beaver_muls\":" << a.beaver_muls
              << ",\"logical_serialized_dealer_bytes\":" << a.dealer_bytes + b.dealer_bytes
              << ",\"dealer_bytes\":" << a.dealer_bytes + b.dealer_bytes
              << ",\"online_s\":" << std::max(a.online_s, b.online_s)
              << ",\"prep_s\":" << std::max(a.prep_s, b.prep_s) << ",\"total_s\":" << run.streaming_wall_s
              << ",\"dealer_generation_s\":" << run.dealer_generation_s
              << ",\"dealer_peak_rss_kb\":" << run.dealer_rss_kb
              << ",\"dealer_scratch_extent_bytes\":" << run.dealer_scratch_bytes
              << ",\"peak_rss_kb\":" << std::max({a.peak_rss_kb, b.peak_rss_kb, run.dealer_rss_kb})
              << ",\"mismatches\":" << (verified ? std::to_string(run.mismatches) : "null")
              << ",\"fixture_mismatches\":"
              << (verified && !source.path.empty() && mode != Mode::fused_serial ? std::to_string(run.fixture_mismatches) : "null")
              << ",\"pacing\":{\"rtt_ms\":" << pacing.rtt_ms << ",\"bw_mbps\":" << pacing.bw_mbps << "}"
              << ",\"pacing_wait_s\":" << wait << ",\"raw_compute_and_ipc_s\":" << run.streaming_wall_s - wait
              << ",\"network_model_s\":" << pacing.model(a.rounds, wire) << ",\"party0\":";
    print_party(a);
    std::cout << ",\"party1\":";
    print_party(b);
    if (verified && mode != Mode::softmax && !e2e_mode(mode))
        std::cout << ",\"max_abs_diff_fp64\":" << run.max_abs_diff_fp64;
    if (verified && serial_schedule(mode) && !e2e_mode(mode)) {
        const auto& e = run.boundary_errors;
        check(e.elements == a.thin_elements, "oracle boundary count differs from online circuit");
        std::cout << ",\"boundary_errors\":{\"elements\":" << e.elements
                  << ",\"strictly_better\":" << e.strictly_better
                  << ",\"separate_max_raw\":" << e.separate_max
                  << ",\"fused_max_raw\":" << e.fused_max << "}";
    }
    std::cout << "}" << std::endl;
}

int thin_boundaries(int chunks) {
    // For b=d_k all non-leaf summaries are dense. Count leaf applies
    // from public tree structure, independently of the protocol counters.
    const auto merges = [](auto self, int n, bool summarize) -> int {
        if (n <= 1)
            return 0;
        return (summarize && n - n / 2 == 1) + self(self, n / 2, true) + self(self, n - n / 2, summarize);
    };
    const auto visits = [](auto self, int n, bool zero) -> int {
        if (n <= 1)
            return 0;
        return (n / 2 == 1 && !zero) + self(self, n / 2, zero) + self(self, n - n / 2, false);
    };
    int count = 0;
    for (int i = 0; i < chunks; i += 8) {
        const int n = std::min(8, chunks - i);
        const bool more = i + n < chunks;
        count += merges(merges, n, more) + visits(visits, n, i == 0) + (more && n == 1 && i != 0);
    }
    return count;
}

void compare_fused(const Source& source, Mode fused_mode, const Run& unfused, const Run& fused) {
    const auto& a = unfused.parties[0];
    const auto& b = fused.parties[0];
    const int chunks = (source.length + B - 1) / B;
    const int boundaries = serial_schedule(fused_mode) ? std::max(0, chunks - 2) : thin_boundaries(chunks);
    const W elements = static_cast<W>(boundaries) * D * D * source.heads;
    // Day 1b linked bilinear output (128 bits) plus ARS bits at f=16
    // (228 bits for 2-phase trunc+extend, 130 bits for 1-phase gap ARS).
    // Every thin output has D*D elements, so the bit batches are byte-aligned.
    const W bits_per_output = use_gap_ars ? W{2 * (64 + 1 + 64)} : W{2 * (64 + 1 + (64 - F) + 1 + 64)};
    const W actual = a.tx_bytes + a.rx_bytes - b.tx_bytes - b.rx_bytes;
    check(a.thin_elements == elements && b.thin_elements == elements &&
              a.ars_calls == b.ars_calls + elements &&
              a.raw_open_elements == b.raw_open_elements + elements && a.beaver_muls == b.beaver_muls &&
              a.rounds == b.rounds && actual == elements * bits_per_output / 8,
          "unexpected fusion wire/ARS delta");
    W max_diff = 0;
    for (std::size_t i = 0; i < fused.output.size(); ++i)
        max_diff = std::max(max_diff, distance(fused.output[i], unfused.output[i]));
    std::cout << "{\"kind\":\"fusion\",\"transport\":\""
              << (fused.tcp ? "TCP 127.0.0.1" : "AF_UNIX socketpair") << "\",\"T\":" << source.length
              << ",\"heads\":" << source.heads
              << ",\"mode\":\"" << name(fused_mode) << "\",\"thin_boundaries_per_head\":" << boundaries
              << ",\"saved_wire_bytes\":" << actual
              << ",\"expected_wire_bytes\":" << elements * bits_per_output / 8
              << ",\"saved_ars_calls\":" << elements
              << ",\"rounds_saved\":0,\"max_abs_output_diff_ring\":" << max_diff
              << ",\"max_abs_output_diff\":" << static_cast<double>(max_diff) / One << "}" << std::endl;
}

Run verify_one(const Source& source, Mode mode, int threads, bool tcp = true) {
    // Keep the caller free of OpenMP teams before forking subsequent runs.
    std::array<int, 2> ipc{};
    check(socketpair(AF_UNIX, SOCK_STREAM, 0, ipc.data()) == 0, "verification socketpair failed");
    const auto pid = fork();
    if (pid < 0) {
        close(ipc[0]);
        close(ipc[1]);
        throw std::runtime_error("fork for verification failed");
    }
    if (pid == 0) {
        close(ipc[0]);
        try {
            const auto run = execute(source, mode, true, threads, tcp);
            send_object(ipc[1], run.parties);
            send_object(ipc[1], run.streaming_wall_s);
            send_object(ipc[1], run.dealer_generation_s);
            send_object(ipc[1], run.dealer_rss_kb);
            send_object(ipc[1], run.dealer_scratch_bytes);
            send_object(ipc[1], run.boundary_errors);
            send_object(ipc[1], run.max_abs_diff_fp64);
            send_object(ipc[1], run.mismatches);
            send_object(ipc[1], run.fixture_mismatches);
            send_bytes(ipc[1], run.output.data(), run.output.size() * sizeof(W));
            close(ipc[1]);
            _exit(0);
        } catch (const std::exception& error) {
            std::cerr << error.what() << std::endl;
            _exit(1);
        }
    }
    close(ipc[1]);
    Run run;
    run.tcp = tcp;
    run.output.resize(e2e_mode(mode) ? static_cast<std::size_t>(E2E_VOCAB)
                                     : static_cast<std::size_t>(source.heads) * source.length * D);
    try {
        recv_object(ipc[0], run.parties);
        recv_object(ipc[0], run.streaming_wall_s);
        recv_object(ipc[0], run.dealer_generation_s);
        recv_object(ipc[0], run.dealer_rss_kb);
        recv_object(ipc[0], run.dealer_scratch_bytes);
        recv_object(ipc[0], run.boundary_errors);
        recv_object(ipc[0], run.max_abs_diff_fp64);
        recv_object(ipc[0], run.mismatches);
        recv_object(ipc[0], run.fixture_mismatches);
        recv_bytes(ipc[0], run.output.data(), run.output.size() * sizeof(W));
    } catch (...) {
        close(ipc[0]);
        wait_for(pid);
        throw;
    }
    close(ipc[0]);
    check(wait_for(pid) == 0, "verification driver failed");
    print_run(source, mode, run, "verify", 0, threads);
    check(run.mismatches == 0 && run.fixture_mismatches == 0, "ring-element verification failed");
    return run;
}

void selftest(int threads, bool tcp) {
    check(thin_boundaries(64) == 62, "8K Day 1b thin boundary count");
    check(nearest(One / 2) == 1 && nearest(W{0} - One / 2) == 0 && nearest(W{0} - One / 2 - 1) == ~W{0} &&
              nearest((W{1} << 63) - One / 2) == W{0} - (W{1} << 47),
          "nearest-ring edges");
    for (int h : {1, 4}) {
        for (int t : {64, 192, 256, 385, 512}) {
            const Source src{t, h, -1, {}};
            const auto serial = verify_one(src, Mode::serial, threads, tcp);
            const auto fused_serial = verify_one(src, Mode::fused_serial, threads, tcp);
            compare_fused(src, Mode::fused_serial, serial, fused_serial);
            auto u = verify_one(src, Mode::hybrid, threads, tcp);
            auto f = verify_one(src, Mode::fused, threads, tcp);
            compare_fused(src, Mode::fused, u, f);
            verify_one(src, Mode::softmax, threads, tcp);
        }
    }
    std::cout << "{\"kind\":\"selftest\",\"transport\":\"" << (tcp ? "TCP 127.0.0.1" : "AF_UNIX socketpair")
              << "\",\"passed\":true}" << std::endl;
}

Mode parse_mode(const std::string& text) {
    for (const auto mode : {Mode::serial, Mode::fused_serial, Mode::hybrid, Mode::fused, Mode::softmax,
                            Mode::e2e_hybrid, Mode::e2e_hybrid_h3, Mode::e2e_all_attn})
        if (text == name(mode))
            return mode;
    throw std::runtime_error("unknown --mode");
}
int integer(const std::string& s) {
    std::size_t n = 0;
    const int value = std::stoi(s, &n);
    check(n == s.size() && value > 0, "expected a positive integer");
    return value;
}

double decimal(const std::string& arg) {
    std::size_t n = 0;
    double v = std::stod(arg, &n);
    check(n == arg.size() && std::isfinite(v) && v >= 0, "invalid pacing parameter");
    return v;
}

} // namespace gdn2pc
