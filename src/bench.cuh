#pragma once
// Host-side measurement helpers: repetition timing with std::chrono, median
// and interquartile range, and the results CSV (docs/MEASUREMENT.md, sections
// 2 and 6). Host only.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <string>
#include <vector>

struct TimingSummary {
    double median = 0, q1 = 0, q3 = 0, min = 0, max = 0;
    double iqr() const { return q3 - q1; }
};

// Quantile by linear interpolation between the two nearest ranks.
inline double quantile_sorted(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    const double pos = q * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    return sorted[lo] + (pos - static_cast<double>(lo)) * (sorted[hi] - sorted[lo]);
}

inline TimingSummary summarize(std::vector<double> v) {
    TimingSummary s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.min = v.front();
    s.max = v.back();
    s.q1 = quantile_sorted(v, 0.25);
    s.median = quantile_sorted(v, 0.50);
    s.q3 = quantile_sorted(v, 0.75);
    return s;
}

// Runs fn() `warmup` times untimed, then `reps` times timed. Returns one
// wall-clock duration in milliseconds per timed repetition.
template <class Fn>
inline std::vector<double> time_repetitions(Fn&& fn, int warmup, int reps) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ms;
    ms.reserve(reps > 0 ? reps : 0);
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return ms;
}

// The Windows profiling build (scripts/win_profile.sh) compiles this file with MSVC.
#ifdef _WIN32
#define IPBF_POPEN  _popen
#define IPBF_PCLOSE _pclose
#define IPBF_NO_STDERR " 2>nul"
#else
#define IPBF_POPEN  popen
#define IPBF_PCLOSE pclose
#define IPBF_NO_STDERR " 2>/dev/null"
#endif

// First line printed by a shell command, without the trailing newline ("" on failure).
inline std::string first_line_of(const char* command) {
    std::string out;
    if (FILE* p = IPBF_POPEN(command, "r")) {
        char buf[256];
        if (fgets(buf, sizeof buf, p)) out = buf;
        IPBF_PCLOSE(p);
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
    return out;
}

// One row of results/*.csv. Numeric fields left at their default are written empty.
struct CsvRow {
    static constexpr double NA = std::numeric_limits<double>::quiet_NaN();
    std::string experiment, version, workload;
    size_t batch_size = 0;
    int    threads_per_block = -1;
    double bits_per_item = NA, load_factor = NA;
    size_t num_entries = 0, filter_bytes = 0;
    int    rep = -1;
    double h2d_ms = NA, kernel_ms = NA, d2h_ms = NA, total_ms = NA;
    double mlookups_s = NA, eff_gbs = NA, fp_rate = NA, probes_per_lookup = NA;
};

// Appends rows to a CSV file, writing the header when the file is new or empty.
class CsvWriter {
public:
    explicit CsvWriter(const std::string& path) {
        f_ = fopen(path.c_str(), "a");
        if (!f_) { fprintf(stderr, "Could not open %s for writing\n", path.c_str()); exit(1); }
        fseek(f_, 0, SEEK_END);
        if (ftell(f_) == 0) {
            fputs("experiment,version,workload,batch_size,threads_per_block,bits_per_item,load_factor,"
                  "num_entries,filter_bytes,rep,h2d_ms,kernel_ms,d2h_ms,total_ms,mlookups_s,eff_gbs,"
                  "fp_rate,probes_per_lookup,git_commit,driver,timestamp\n", f_);
        }
        // Short commit hash, with "-dirty" when tracked files outside results/
        // have uncommitted changes, so a row is never attributed to code it was
        // not built from. results/ is excluded because this file is tracked and
        // appending to it must not mark the next run as dirty.
        git_commit_ = first_line_of("git rev-parse --short=7 HEAD" IPBF_NO_STDERR);
        if (!git_commit_.empty() &&
            !first_line_of("git status --porcelain --untracked-files=no -- \":(top)\" \":(top,exclude)results\""
                           IPBF_NO_STDERR).empty())
            git_commit_ += "-dirty";
        driver_ = first_line_of("nvidia-smi --query-gpu=driver_version --format=csv,noheader" IPBF_NO_STDERR);
        char ts[32];
        const std::time_t now = std::time(nullptr);
        std::strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", std::localtime(&now));
        timestamp_ = ts;
    }
    ~CsvWriter() { if (f_) fclose(f_); }
    CsvWriter(const CsvWriter&) = delete;
    CsvWriter& operator=(const CsvWriter&) = delete;

    void write(const CsvRow& r) {
        fprintf(f_, "%s,%s,%s,%zu,", r.experiment.c_str(), r.version.c_str(), r.workload.c_str(), r.batch_size);
        integer(r.threads_per_block);
        number(r.bits_per_item);
        number(r.load_factor);
        fprintf(f_, "%zu,%zu,", r.num_entries, r.filter_bytes);
        integer(r.rep);
        number(r.h2d_ms); number(r.kernel_ms); number(r.d2h_ms); number(r.total_ms);
        number(r.mlookups_s); number(r.eff_gbs); number(r.fp_rate); number(r.probes_per_lookup);
        fprintf(f_, "%s,%s,%s\n", git_commit_.c_str(), driver_.c_str(), timestamp_.c_str());
    }

private:
    void number(double v) { if (std::isnan(v)) fputc(',', f_); else fprintf(f_, "%.6g,", v); }
    void integer(int v)   { if (v < 0) fputc(',', f_); else fprintf(f_, "%d,", v); }

    FILE* f_ = nullptr;
    std::string git_commit_, driver_, timestamp_;
};
