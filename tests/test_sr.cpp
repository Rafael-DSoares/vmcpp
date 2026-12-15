// Stochastic reconfiguration (sr.hpp) against exact enumeration on 4x4 (12870 S^z = 0 configurations).
//
// Model: the Heisenberg antiferromagnet on the bipartite square-lattice bonds (a1, a2) of the 4x4
// triangular cluster (a nodeless toy state on the frustrated triangular model has no finite optimum).
// A test-only ansatz, Marshall sign times an S^z Jastrow with P = 2 parameters (nn and nnn shells):
//     psi(x) = M(x) exp( sum_r v_r C_r(x) ),   C_r(x) = sum_{<ij> in shell r} sigma_i sigma_j / 4,
//     M(x) = (-1)^(number of up spins on sublattice x + y even)
// so O_r(x) = C_r(x). It implements the full WF interface of vmc.hpp.
//
//  1. log_derivs == finite differences of ln psi; State is rebuilt after set_params (reset_state).
//  2. One SR step with eta = 0: sampled E, S, f agree with their exact |psi|^2 averages.
//  3. SR from v = 0 converges to the exact minimum of E(v_1, v_2) (found by exact SR iterations).
//  4. DSL (P = 0) goes through the SR machinery: dalpha empty, E = exact DSL energy.
//  5. write_sr_log writes the header and one row per iteration.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "vmc/vmc.hpp"

using namespace vmc;

static int n_fail = 0;
static void check(bool ok, const char *what, double val)
{
    std::printf("  [%s] %-58s %.3e\n", ok ? " ok " : "FAIL", what, val);
    if (!ok)
        ++n_fail;
}

// ------------------------------------------------------------------ model and toy ansatz
// bonds along a1 and a2 only: a square lattice (bipartite for L1, L2 even)
static std::vector<Bond> square_bonds(const TriangularLattice &lat)
{
    std::vector<Bond> out;
    for (const Bond &b : lat.nn_bonds())
        if (b.dir == 0 || b.dir == 1)
            out.push_back(b);
    return out;
}

static Heisenberg square_heisenberg(const TriangularLattice &lat)
{
    Heisenberg H;
    H.num_sites = lat.num_sites();
    for (const Bond &b : square_bonds(lat))
        H.terms.push_back({b.i, b.j, 1.0});
    return H;
}

class ToyJastrow
{
private:
    int64_t N_;
    std::vector<std::vector<Bond>> shells_;          // bonds of shell r
    std::vector<std::vector<std::vector<int64_t>>> nb_; // nb_[r][i]: neighbours of i in shell r
    Vec<double> v_;
    std::vector<int> sub_; // sublattice (x + y) % 2 of the square bonds

    Vec<double> C(const Config &cfg) const
    {
        Vec<double> c = Vec<double>::Zero(num_params());
        for (size_t r = 0; r < shells_.size(); ++r)
            for (const Bond &b : shells_[r])
                c(r) += 0.25 * cfg.sigma(b.i) * cfg.sigma(b.j);
        return c;
    }

public:
    using scalar = double;
    struct State
    {
        double logpsi = 0; // ln psi(x) at the parameters it was built with (checks reset_state)
    };

    ToyJastrow(const TriangularLattice &lat, const Vec<double> &v)
        : N_(lat.num_sites()), shells_{square_bonds(lat), lat.nnn_bonds()}, v_(v), sub_(N_)
    {
        for (int64_t i = 0; i < N_; ++i)
            sub_[i] = (lat.x(i) + lat.y(i)) % 2;
        nb_.assign(shells_.size(), std::vector<std::vector<int64_t>>(N_));
        for (size_t r = 0; r < shells_.size(); ++r)
            for (const Bond &b : shells_[r])
            {
                nb_[r][b.i].push_back(b.j);
                nb_[r][b.j].push_back(b.i);
            }
    }

    Config initial_config(Random &rng) const
    {
        Config cfg;
        cfg.sigma = SpinVec::Constant(N_, -1);
        for (int64_t n_up = 0; n_up < N_ / 2;)
        {
            const int64_t i = rng.uniform_int(N_);
            if (cfg.sigma(i) < 0)
            {
                cfg.sigma(i) = 1;
                ++n_up;
            }
        }
        return cfg;
    }
    State init_state(const Config &cfg) const { return {v_.dot(C(cfg))}; } // ln |psi|
    double log_ratio(const Config &cfg, const Move &m) const
    {
        const int64_t i = m.i, j = m.j;
        const double d = cfg.sigma(j) - cfg.sigma(i); // sigma_i' - sigma_i = -(sigma_j' - sigma_j)
        double lr = 0;
        for (size_t r = 0; r < shells_.size(); ++r)
        {
            double s = 0;
            for (int64_t k : nb_[r][i])
                if (k != j)
                    s += d * cfg.sigma(k);
            for (int64_t k : nb_[r][j])
                if (k != i)
                    s -= d * cfg.sigma(k);
            lr += v_(r) * 0.25 * s;
        }
        return lr;
    }
    // Marshall sign: an exchange between the two sublattices changes it
    double ratio(const State &, const Config &cfg, const Move &m) const
    {
        return (sub_[m.i] != sub_[m.j] ? -1.0 : 1.0) * std::exp(log_ratio(cfg, m));
    }
    void update(State &st, const Config &cfg, const Move &m) const { st.logpsi += log_ratio(cfg, m); }

    int64_t num_params() const { return static_cast<int64_t>(shells_.size()); }
    Vec<double> params() const { return v_; }
    void set_params(const Vec<double> &v) { v_ = v; }
    Vec<double> log_derivs(const State &, const Config &cfg) const { return C(cfg); }

    std::string tag() const { return "ToyJastrow"; }
    Meta meta() const { return {{"wf", "ToyJastrow"}, {"num_params", "2"}, {"params", to_str(v_(0)) + " " + to_str(v_(1))}}; }
};

// ------------------------------------------------------------------ exact enumeration
struct Exact
{
    double E;
    Mat<double> S;
    Vec<double> f;
};

static std::vector<Config> sz0_configs(int64_t N)
{
    std::vector<Config> out;
    std::vector<int> bits(N, 0);
    std::fill(bits.begin() + N / 2, bits.end(), 1);
    do
    {
        Config c;
        c.sigma.resize(N);
        for (int64_t i = 0; i < N; ++i)
            c.sigma(i) = bits[i] ? 1 : -1;
        out.push_back(c);
    } while (std::next_permutation(bits.begin(), bits.end()));
    return out;
}

// exact <E>, S, f for a real wave function with known ln |psi| (State::logpsi)
template <class WF>
static Exact exact(const WF &wf, const Heisenberg &H, const std::vector<Config> &cfgs)
{
    const int64_t P = wf.num_params();
    std::vector<double> lp(cfgs.size());
    for (size_t x = 0; x < cfgs.size(); ++x)
        lp[x] = wf.init_state(cfgs[x]).logpsi;
    const double lmax = *std::max_element(lp.begin(), lp.end());

    double Z = 0, E = 0;
    Vec<double> O = Vec<double>::Zero(P), OE = Vec<double>::Zero(P);
    Mat<double> OO = Mat<double>::Zero(P, P);
    for (size_t x = 0; x < cfgs.size(); ++x)
    {
        const auto st = wf.init_state(cfgs[x]);
        const double w = std::exp(2 * (lp[x] - lmax));
        const double e = heisenberg_local_energy(H, wf, st, cfgs[x]);
        const Vec<double> o = wf.log_derivs(st, cfgs[x]);
        Z += w;
        E += w * e;
        O += w * o;
        OE += w * o * e;
        OO += w * o * o.transpose();
    }
    E /= Z;
    O /= Z;
    OE /= Z;
    OO /= Z;
    return {E, OO - O * O.transpose(), -(OE - O * E)};
}

int main()
{
    const TriangularLattice lat(4, 4);
    const int64_t N = lat.num_sites();
    const Heisenberg H = square_heisenberg(lat);                       // toy model
    const Heisenberg Htri = j1j2j3(lat, 1.0, 0.0, 0.0);    // for the DSL check
    const std::vector<Config> cfgs = sz0_configs(N);
    std::printf("4x4 square-lattice Heisenberg (a1, a2 bonds), %zu configurations\n", cfgs.size());

    // ---- 1. log_derivs, reset_state
    {
        std::printf("Interface of the toy ansatz\n");
        ToyJastrow wf(lat, Vec<double>{{-0.3, 0.1}});
        double err = 0;
        const double h = 1e-5;
        for (size_t x = 0; x < cfgs.size(); x += 97)
        {
            const Vec<double> O = wf.log_derivs(wf.init_state(cfgs[x]), cfgs[x]);
            for (int k = 0; k < 2; ++k)
            {
                Vec<double> vp = wf.params(), vm = wf.params();
                vp(k) += h;
                vm(k) -= h;
                ToyJastrow wp(lat, vp), wm(lat, vm);
                const double fd = (wp.init_state(cfgs[x]).logpsi - wm.init_state(cfgs[x]).logpsi) / (2 * h);
                err = std::max(err, std::abs(fd - O(k)));
            }
        }
        check(err < 1e-8, "log_derivs == finite differences of ln psi", err);

        Sampler<ToyJastrow> s(wf, 2, /*refresh_every=*/0, /*max_tries=*/100, 1);
        s.run([](const auto &, const auto &, const Config &) { return Vec<double>::Zero(1); }, 20, 1, 1);
        wf.set_params(Vec<double>{{0.2, -0.4}});
        s.reset_state();
        double d = 0;
        for (int c = 0; c < 2; ++c)
            d = std::max(d, std::abs(s.walker(c).state().logpsi - wf.init_state(s.walker(c).config()).logpsi));
        check(d < 1e-12, "reset_state rebuilds the State with the new parameters", d);
    }

    // ---- 2. SR statistics at fixed parameters
    {
        std::printf("SR statistics at v = (-0.3, 0.1), one step with eta = 0\n");
        ToyJastrow wf(lat, Vec<double>{{-0.3, 0.1}});
        const Exact ex = exact(wf, H, cfgs);
        SROptions opt;
        opt.eta = 0;
        opt.n_therm_first = 200;
        opt.n_bins = 20;
        opt.bin = 100;
        SR<ToyJastrow> sr(wf, H, 16, 11, opt);
        sr.step();
        std::printf("  E = %.6f +- %.6f (exact %.6f)\n", sr.E(), sr.E_err(), ex.E);
        std::printf("  S = [%.5f %.5f; %.5f %.5f]  exact [%.5f %.5f; %.5f %.5f]\n", sr.S()(0, 0), sr.S()(0, 1),
                    sr.S()(1, 0), sr.S()(1, 1), ex.S(0, 0), ex.S(0, 1), ex.S(1, 0), ex.S(1, 1));
        std::printf("  f = [%.5f %.5f]  exact [%.5f %.5f]\n", sr.f()(0), sr.f()(1), ex.f(0), ex.f(1));
        check(std::abs(sr.E() - ex.E) < 4 * sr.E_err(), "E within 4 sigma", std::abs(sr.E() - ex.E) / sr.E_err());
        const double dS = (sr.S() - ex.S).cwiseAbs().maxCoeff() / ex.S.cwiseAbs().maxCoeff();
        const double df = (sr.f() - ex.f).cwiseAbs().maxCoeff() / ex.f.cwiseAbs().maxCoeff();
        check(dS < 0.05, "S within 5% (relative to max |S_kl|)", dS);
        check(df < 0.1, "f within 10% (relative to max |f_k|)", df);
        check(sr.dalpha().size() == 2 && sr.dalpha().norm() == 0.0, "eta = 0: parameters unchanged",
              sr.dalpha().norm());
    }

    // ---- 3. convergence to the exact minimum
    {
        std::printf("SR convergence from v = (0, 0)\n");
        // exact minimum: SR iterations with exact S and f
        ToyJastrow wx(lat, Vec<double>::Zero(2));
        Exact ex = exact(wx, H, cfgs);
        for (int it = 0; it < 2000 && ex.f.norm() > 1e-10; ++it)
        {
            wx.set_params(wx.params() + 0.2 * (ex.S + 1e-8 * Mat<double>::Identity(2, 2)).ldlt().solve(ex.f));
            ex = exact(wx, H, cfgs);
        }
        const Vec<double> vstar = wx.params();
        std::printf("  exact minimum: v = (%.5f, %.5f), E/N = %.8f, |f| = %.1e\n", vstar(0), vstar(1), ex.E / N,
                    ex.f.norm());

        ToyJastrow wf(lat, Vec<double>::Zero(2));
        SROptions opt;
        opt.eta = 0.1;
        opt.n_therm_first = 200;
        opt.n_therm_iter = 5;
        opt.n_bins = 4;
        opt.bin = 25;
        SR<ToyJastrow> sr(wf, H, 16, 5, opt);
        sr.run(300);
        sr.set_average(150);
        const Vec<double> v = wf.params();
        const double e_avg = exact(wf, H, cfgs).E / N;
        std::printf("  SR (averaged over the last 150 of 300): v = (%.5f, %.5f), exact E/N there = %.8f\n", v(0),
                    v(1), e_avg);
        check((v - vstar).cwiseAbs().maxCoeff() < 0.02, "|v_SR - v*| < 0.02", (v - vstar).cwiseAbs().maxCoeff());
        check(e_avg - ex.E / N < 1e-5, "E(v_SR) - E(v*) < 1e-5 per site", e_avg - ex.E / N);

        // ---- 5. trajectory file
        std::printf("SR log file\n");
        const std::string dir = (std::filesystem::temp_directory_path() / "my_vmc_test_sr").string();
        std::filesystem::remove_all(dir);
        RunInfo run;
        run.L1 = run.L2 = 4;
        run.seed = 5;
        run.n_chains = 16;
        run.sr = true;
        run.dir = dir;
        run.name = "srlog";
        const std::string path = run_filename(wf, run);
        write_sr_log(path, wf, run, opt, sr.history());
        std::ifstream in(path);
        long n_rows = 0, n_cols = 0;
        bool n_iter_ok = false;
        for (std::string line; std::getline(in, line);)
        {
            if (line == "# n_iter = 300")
                n_iter_ok = true;
            if (line.empty() || line[0] == '#')
                continue;
            ++n_rows;
            n_cols = std::count(line.begin(), line.end(), ' ') + 1;
        }
        check(path.find("_sr_s5.dat") != std::string::npos && n_iter_ok && n_rows == 300 && n_cols == 7,
              "file *_sr_s5.dat, 300 rows of 7 columns, n_iter in header", double(n_rows));
        std::filesystem::remove_all(dir);
    }

    // ---- 4. DSL (P = 0) through SR
    {
        std::printf("DSL (no parameters) through SR\n");
        DSL<double> wf(lat, dsl_closed_shell_bc(lat));
        SROptions opt;
        opt.n_therm_first = 200;
        opt.n_bins = 20;
        opt.bin = 50;
        SR<DSL<double>> sr(wf, Htri, 16, 3, opt);
        sr.step();
        const double e = sr.E() / N, err = sr.E_err() / N;
        std::printf("  E/N = %.6f +- %.6f (exact -0.5216065631)\n", e, err);
        check(sr.dalpha().size() == 0 && sr.history().cols() == 4, "dalpha empty, history has 4 columns", 0.0);
        check(std::abs(e + 0.5216065631) < 4 * err, "E within 4 sigma of the exact DSL energy",
              std::abs(e + 0.5216065631) / err);
    }

    std::printf("\n%s (%d failure%s)\n", n_fail ? "FAILED" : "ALL PASSED", n_fail, n_fail == 1 ? "" : "s");
    return n_fail ? 1 : 0;
}
