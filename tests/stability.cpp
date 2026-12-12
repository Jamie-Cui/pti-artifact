// Deterministic, clear numerical diagnostic for the serial form of Theorem 5.
// No archived inputs. FP64 residuals are estimates, not interval certificates.
#include "gdn2pc/oracle.hpp"

namespace gdn2pc {
using State = std::vector<double>;

State decoded(const Matrix& x) {
    State out(x.size());
    std::transform(x.z.begin(), x.z.end(), out.begin(), decode);
    return out;
}

double frobenius(const State& a, const State& b) {
    double total = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        total += d * d;
    }
    return std::sqrt(total);
}

// Advance a real-valued recurrence from a supplied initial state.
double advance(const Inputs& in, int start, State& state) {
    double rho = 1;
    for (int t = start; t < start + B; ++t) {
        double alpha = decode(in.alpha.z[t]), beta = decode(in.beta.z[t]);
        rho *= alpha;
        std::array<double, D> key{}, delta{};
        double norm2 = 0;
        for (int i = 0; i < D; ++i) {
            key[i] = decode(in.k.z[t * D + i]);
            norm2 += key[i] * key[i];
            delta[i] = decode(in.v.z[t * D + i]);
        }
        check(alpha >= 0 && alpha <= 1 && beta * norm2 >= 0 && beta * norm2 <= 2, "contraction condition");
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j)
                delta[j] -= key[i] * (state[i * D + j] *= alpha);
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j)
                state[i * D + j] += key[i] * beta * delta[j];
    }
    return rho;
}

void diagnose(bool fused) {
    Context ctx{Role::reference, -1, {-1, -1}, Prg{}, {}, {nullptr, nullptr}};
    const Source src{2048, 1, -1, {}};
    auto in = src.input(ctx, 0);
    Matrix carried(D, D, false);
    State reference(D * D);
    double envelope = 0, max_bound = 0, max_error = 0, max_local = 0;
    std::cout << (fused ? "fused serial" : "separate serial") << "\nchunk rho local envelope error\n";
    for (int start = 0; start + B < src.length; start += B) {
        auto anchored = decoded(carried);
        const double rho = advance(in, start, anchored);
        advance(in, start, reference);
        auto b = clear_chunk(in, start);
        carried = clear_apply({b.p, b.w, b.bias, b.gamma}, carried, fused);
        const auto next = decoded(carried);
        const double local = frobenius(next, anchored);
        const double error = frobenius(next, reference);
        envelope = rho * envelope + local;
        check(std::isfinite(envelope) && error <= envelope + 1e-10, "state error exceeded estimate");
        if (rho == 0)
            check(std::abs(local - error) < 1e-10, "zero decay did not erase previous error");
        max_bound = std::max(max_bound, envelope);
        max_error = std::max(max_error, error);
        max_local = std::max(max_local, local);
        std::cout << start / B + 1 << ' ' << rho << ' ' << local << ' ' << envelope << ' ' << error << '\n';
    }
    std::cout << "max local / envelope / error: " << max_local << ' ' << max_bound << ' ' << max_error << '\n';
}
} // namespace gdn2pc

int main() {
    gdn2pc::diagnose(false);
    gdn2pc::diagnose(true);
}
