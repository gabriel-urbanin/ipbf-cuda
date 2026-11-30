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

// Identifies the code a result was produced by: the short hash of the last
// commit that changed src/ or the Makefile, plus "-dirty" when either has
// uncommitted changes (new files included). Commits that only touch docs,
// scripts or results do not change the tag, so a long sweep keeps one tag.
inline std::string git_commit_tag() {
    std::string tag = first_line_of("git log -1 --format=%h --abbrev=7 -- \":(top)src\" \":(top)Makefile\""
                                    IPBF_NO_STDERR);
    if (!tag.empty() &&
        !first_line_of("git status --porcelain --untracked-files=all -- \":(top)src\" \":(top)Makefile\""
                       IPBF_NO_STDERR).empty())
        tag += "-dirty";
    return tag;
}

inline std::string timestamp_now() {
    char ts[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", std::localtime(&now));
    return ts;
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
        git_commit_ = git_commit_tag();
        driver_ = first_line_of("nvidia-smi --query-gpu=driver_version --format=csv,noheader" IPBF_NO_STDERR);
        timestamp_ = timestamp_now();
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

// Long-format companion file ("facts") for everything that is not one number
// per run: the software counters, per-filter sizes, occupancy. One row per
// value, identified by the run configuration, a fact name and, when they
// apply, a round and a filter (or stage) index. Schema in docs/MEASUREMENT.md.
class FactsWriter {
public:
    // Takes the run configuration from a CsvRow so both files agree.
    FactsWriter(const std::string& path, const CsvRow& run) : run_(run) {
        f_ = fopen(path.c_str(), "a");
        if (!f_) { fprintf(stderr, "Could not open %s for writing\n", path.c_str()); exit(1); }
        fseek(f_, 0, SEEK_END);
        if (ftell(f_) == 0) {
            fputs("experiment,version,workload,batch_size,threads_per_block,bits_per_item,load_factor,"
                  "num_entries,fact,round,filter,value,git_commit,timestamp\n", f_);
        }
        git_commit_ = git_commit_tag();
        timestamp_ = timestamp_now();
    }
    ~FactsWriter() { if (f_) fclose(f_); }
    FactsWriter(const FactsWriter&) = delete;
    FactsWriter& operator=(const FactsWriter&) = delete;

    void set_version(const std::string& version, int threads_per_block = -1) {
        run_.version = version;
        run_.threads_per_block = threads_per_block;
    }

    // round / filter < 0 means "does not apply" and is written empty.
    void write(const char* fact, int round, int filter, double value) {
        fprintf(f_, "%s,%s,%s,%zu,", run_.experiment.c_str(), run_.version.c_str(), run_.workload.c_str(),
                run_.batch_size);
        if (run_.threads_per_block < 0) fputc(',', f_); else fprintf(f_, "%d,", run_.threads_per_block);
        if (std::isnan(run_.bits_per_item)) fputc(',', f_); else fprintf(f_, "%.6g,", run_.bits_per_item);
        if (std::isnan(run_.load_factor)) fputc(',', f_); else fprintf(f_, "%.6g,", run_.load_factor);
        fprintf(f_, "%zu,%s,", run_.num_entries, fact);
        if (round < 0) fputc(',', f_); else fprintf(f_, "%d,", round);
        if (filter < 0) fputc(',', f_); else fprintf(f_, "%d,", filter);
        fprintf(f_, "%.15g,%s,%s\n", value, git_commit_.c_str(), timestamp_.c_str());
    }

private:
    FILE* f_ = nullptr;
    CsvRow run_;
    std::string git_commit_, timestamp_;
};
