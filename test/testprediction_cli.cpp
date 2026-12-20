/*
 * SPDX-FileCopyrightText: 2026 ZCubed Contributors
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <fcitx-utils/log.h>
#include "libime/core/datrie.h"
#include "libime/core/prediction.h"
#include "libime/core/userlanguagemodel.h"

namespace {

namespace fs = std::filesystem;

struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(const std::string &prefix) {
        dir = fs::temp_directory_path() /
              (prefix + "_" + std::to_string(static_cast<long>(::getpid())));
        fs::remove_all(dir);
        fs::create_directories(dir);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

void writeBinaryFile(const fs::path &path, std::string_view content) {
    std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
    FCITX_ASSERT(out.is_open());
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    FCITX_ASSERT(out.good());
}

std::string readBinaryFile(const fs::path &path) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    FCITX_ASSERT(in.is_open());
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
}

int runProcess(const std::string &exe, const std::vector<std::string> &args,
               std::string *stderrOut = nullptr) {
    int errPipe[2] = {-1, -1};
    if (stderrOut != nullptr) {
        FCITX_ASSERT(::pipe(errPipe) == 0);
    }

    const pid_t pid = ::fork();
    FCITX_ASSERT(pid >= 0);
    if (pid == 0) {
        const int devNull = ::open("/dev/null", O_WRONLY);
        if (devNull >= 0) {
            ::dup2(devNull, STDOUT_FILENO);
            if (stderrOut == nullptr) {
                ::dup2(devNull, STDERR_FILENO);
            }
            ::close(devNull);
        }
        if (stderrOut != nullptr) {
            ::close(errPipe[0]);
            ::dup2(errPipe[1], STDERR_FILENO);
            ::close(errPipe[1]);
        }

        std::vector<std::string> mutableArgs;
        mutableArgs.reserve(args.size() + 1);
        mutableArgs.push_back(exe);
        for (const auto &a : args) {
            mutableArgs.push_back(a);
        }
        std::vector<char *> argvPtrs;
        argvPtrs.reserve(mutableArgs.size() + 1);
        for (auto &a : mutableArgs) {
            argvPtrs.push_back(a.data());
        }
        argvPtrs.push_back(nullptr);
        ::execv(exe.c_str(), argvPtrs.data());
        ::_exit(127);
    }

    if (stderrOut != nullptr) {
        ::close(errPipe[1]);
        stderrOut->clear();
        char buf[512];
        ssize_t n = 0;
        while ((n = ::read(errPipe[0], buf, sizeof(buf))) > 0) {
            stderrOut->append(buf, static_cast<size_t>(n));
        }
        ::close(errPipe[0]);
    }

    int status = 0;
    FCITX_ASSERT(::waitpid(pid, &status, 0) == pid);
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    return -1;
}

struct ArpaSpec {
    std::vector<std::string> unigrams;
    std::vector<std::string> bigrams;
    std::vector<std::string> trigrams;
};

std::string serializeArpa(const ArpaSpec &spec) {
    std::ostringstream oss;
    oss << "\\data\\\n"
        << "ngram 1=" << spec.unigrams.size() << '\n'
        << "ngram 2=" << spec.bigrams.size() << '\n'
        << "ngram 3=" << spec.trigrams.size() << "\n\n"
        << "\\1-grams:\n";
    for (const auto &u : spec.unigrams) {
        oss << u << '\n';
    }
    oss << "\n\\2-grams:\n";
    for (const auto &b : spec.bigrams) {
        oss << b << '\n';
    }
    oss << "\n\\3-grams:\n";
    for (const auto &t : spec.trigrams) {
        oss << t << '\n';
    }
    oss << "\n\\end\\\n";
    return oss.str();
}

std::map<std::string, std::vector<std::string>>
loadGroupedPredictionsByRank(const fs::path &predictFile) {
    std::ifstream in(predictFile, std::ios::in | std::ios::binary);
    FCITX_ASSERT(in.is_open());
    libime::DATrie<float> trie;
    trie.load(in);

    std::map<std::string, std::vector<std::pair<std::string, float>>> raw;
    trie.foreach([&trie, &raw](float value, size_t len, uint64_t pos) {
        std::string key;
        trie.suffix(key, len, pos);
        FCITX_ASSERT(key.find("<unk>") == std::string::npos);
        FCITX_ASSERT(key.find("<s>") == std::string::npos);
        FCITX_ASSERT(key.find("</s>") == std::string::npos);
        const size_t sep = key.find('|');
        FCITX_ASSERT(sep != std::string::npos);
        raw[key.substr(0, sep)].emplace_back(key.substr(sep + 1), value);
        return true;
    });

    std::map<std::string, std::vector<std::string>> ranked;
    for (auto &[ctx, list] : raw) {
        std::ranges::sort(list, [](const auto &lhs, const auto &rhs) {
            if (lhs.second != rhs.second) {
                return lhs.second > rhs.second;
            }
            return lhs.first < rhs.first;
        });
        auto &dest = ranked[ctx];
        for (const auto &item : list) {
            dest.push_back(item.first);
        }
    }
    return ranked;
}

ArpaSpec buildBaseLmArpa() {
    ArpaSpec spec;
    spec.unigrams = {
        "-6.5000\t<unk>",
        "-99.0000\t<s>\t-0.3000",
        "-1.2000\t</s>",
        "-5.9000\t对不起\t-0.2000",
        "-5.8000\t恭喜\t-0.2000",
        "-4.2000\t但是\t-0.2000",
        "-2.5000\t今天\t-0.3000",
        "-2.1000\t我\t-0.2000",
        "-2.2000\t你\t-0.2000",
        "-3.1000\t大家\t-0.1000",
        "-3.4000\t老板\t-0.1000",
        "-3.6000\t发财\t-0.1000",
        "-3.8000\t新婚\t-0.1000",
        "-2.9000\t天气\t-0.1000",
        "-2.6000\t去\t-0.1000",
        "-2.7000\t很\t-0.1000",
        "-2.8000\t好\t-0.1000",
        "-3.0000\t吃\t-0.1000",
    };

    spec.bigrams = {
        "-1.1000\t<s> 今天\t-0.2000",
        "-0.5000\t今天 </s>",
        // Low-unigram spoken prefix "对不起" (p1 = -5.90): all 6 valid 2-grams
        // have joint score s <= -7.00 < default filter (-6.77815).
        "-1.1000\t对不起 我\t-0.1000",
        "-1.5000\t对不起 大家\t-0.1000",
        "-1.9000\t对不起 你\t-0.1000",
        "-2.3000\t对不起 老板\t-0.1000",
        "-2.7000\t对不起 今天\t-0.1000",
        "-3.1000\t对不起 去\t-0.1000",
        "-0.4000\t对不起 <unk>",
        "-0.3000\t对不起 </s>",
        "-0.5000\t<unk> 我",
        // Low-unigram spoken prefix "恭喜" (p1 = -5.80): all 4 valid 2-grams
        // have joint score s <= -7.00 < default filter (-6.77815).
        "-1.2000\t恭喜 发财\t-0.1000",
        "-1.6000\t恭喜 你\t-0.1000",
        "-2.0000\t恭喜 新婚\t-0.1000",
        "-2.4000\t恭喜 大家\t-0.1000",
        // Mid-unigram spoken prefix "但是" (p1 = -4.20): 1 entry above filter,
        // 3 entries below filter.
        "-1.5000\t但是 我\t-0.1000",
        "-2.8000\t但是 你\t-0.1000",
        "-3.2000\t但是 今天\t-0.1000",
        "-3.6000\t但是 大家\t-0.1000",
        // High-unigram non-quota prefix "今天" (p1 = -2.50): 5 entries above
        // filter to test fallback -s 3 truncation.
        "-1.0000\t今天 天气\t-0.1000",
        "-1.4000\t今天 去\t-0.1000",
        "-1.8000\t今天 很\t-0.1000",
        "-2.2000\t今天 好\t-0.1000",
        "-2.6000\t今天 吃\t-0.1000",
    };

    spec.trigrams = {
        "-0.9000\t<s> 今天 天气",
        "-0.9500\t<s> 今天 去",
        "-1.0000\t<s> 今天 很",
        "-1.0500\t<s> 今天 好",
        "-1.1000\t<s> 今天 吃",
        "-0.6000\t对不起 我 去",
        "-0.7000\t今天 天气 好",
        "-0.7500\t今天 天气 很",
        "-0.8000\t今天 去 吃",
        "-0.8500\t今天 很 好",
        "-1.1500\t但是 我 去",
        "-1.2000\t但是 你 去",
        "-1.2500\t但是 今天 好",
        "-1.3000\t但是 大家 好",
        "-1.3500\t恭喜 发财 好",
        "-1.4000\t恭喜 你 好",
        "-1.4500\t恭喜 新婚 好",
        "-1.5000\t恭喜 大家 好",
    };
    return spec;
}

} // namespace

int main() {
    TempDirGuard tmp("libime_testprediction_cli");
    const fs::path lmArpaPath = tmp.dir / "sample_lm.arpa";
    const fs::path predictArpaPath = tmp.dir / "sample_predict.arpa";
    const fs::path lmPath = tmp.dir / "sample.lm";

    const ArpaSpec baseSpec = buildBaseLmArpa();
    writeBinaryFile(lmArpaPath, serializeArpa(baseSpec));

    // Build QuantArrayTrieModel binary LM (-a 22 -q 4 trie) required by
    // libime::StaticLanguageModelFile.
    FCITX_ASSERT(runProcess(LIBIME_SLM_BUILD_BINARY_BIN,
                            {"-s", "-a", "22", "-q", "4", "trie",
                             lmArpaPath.string(), lmPath.string()}) == 0);

    // Build ARPA for libime_prediction containing additional OOV w1/w2 entries
    // not present in sample.lm to verify model.isUnknown() filtering under -Q.
    ArpaSpec predictSpec = baseSpec;
    predictSpec.bigrams.push_back("-0.2000\t对不起 词表外生僻词");
    predictSpec.bigrams.push_back("-0.2000\t词表外前词 我");
    writeBinaryFile(predictArpaPath, serializeArpa(predictSpec));

    // 1. Baseline without -Q: deterministic output and standard -f / -s 3 rules.
    const fs::path basePred1 = tmp.dir / "base1.predict";
    const fs::path basePred2 = tmp.dir / "base2.predict";
    FCITX_ASSERT(runProcess(LIBIME_PREDICTION_BIN,
                            {"-s", "3", lmPath.string(),
                             predictArpaPath.string(),
                             basePred1.string()}) == 0);
    FCITX_ASSERT(runProcess(LIBIME_PREDICTION_BIN,
                            {"-s", "3", lmPath.string(),
                             predictArpaPath.string(),
                             basePred2.string()}) == 0);
    const std::string baseBytes1 = readBinaryFile(basePred1);
    const std::string baseBytes2 = readBinaryFile(basePred2);
    FCITX_ASSERT(!baseBytes1.empty());
    FCITX_ASSERT(baseBytes1 == baseBytes2);

    const auto baseGrouped = loadGroupedPredictionsByRank(basePred1);
    FCITX_ASSERT(!baseGrouped.contains("对不起"));
    FCITX_ASSERT(!baseGrouped.contains("恭喜"));
    FCITX_ASSERT(!baseGrouped.contains("词表外前词"));
    FCITX_ASSERT(baseGrouped.at("但是") ==
                 (std::vector<std::string>{"我"}));
    FCITX_ASSERT(baseGrouped.at("今天") ==
                 (std::vector<std::string>{"天气", "去", "很"}));

    // 2. Empty/comment-only -Q file must produce byte-identical output to no -Q.
    const fs::path emptyQuotaFile = tmp.dir / "empty_quota.tsv";
    const fs::path emptyQuotaPred = tmp.dir / "empty_quota.predict";
    writeBinaryFile(emptyQuotaFile,
                    "\n  \n# Leading comment\n   # Indented comment\r\n\r\n");
    FCITX_ASSERT(runProcess(LIBIME_PREDICTION_BIN,
                            {"-s", "3", "-Q", emptyQuotaFile.string(),
                             lmPath.string(), predictArpaPath.string(),
                             emptyQuotaPred.string()}) == 0);
    FCITX_ASSERT(readBinaryFile(emptyQuotaPred) == baseBytes1);

    // 3. Per-prefix quota admission, <unk>/EOS/OOV rejection, and per-prefix
    //    truncation vs fallback -s 3 truncation.
    const fs::path quotaFile = tmp.dir / "quota.tsv";
    const fs::path quotaPred = tmp.dir / "sample.lm.predict";
    writeBinaryFile(quotaFile,
                    "# Spoken prefix quotas\n"
                    "\n"
                    "对不起\t5\n"
                    "  # Comment with CRLF below\r\n"
                    "恭喜\t2\r\n"
                    "但是\t12\n"
                    "词表外前词\t5\n"
                    "   \n");
    FCITX_ASSERT(runProcess(LIBIME_PREDICTION_BIN,
                            {"-s", "3", "-Q", quotaFile.string(),
                             lmPath.string(), predictArpaPath.string(),
                             quotaPred.string()}) == 0);

    const auto quotaGrouped = loadGroupedPredictionsByRank(quotaPred);
    // "对不起" bypasses -f, rejects <unk>, </s>, and OOV "词表外生僻词",
    // and truncates 6 valid candidates to its custom quota of 5.
    FCITX_ASSERT(quotaGrouped.at("对不起") ==
                 (std::vector<std::string>{"我", "大家", "你", "老板", "今天"}));
    // "恭喜" bypasses -f and truncates 4 valid candidates to quota of 2.
    FCITX_ASSERT(quotaGrouped.at("恭喜") ==
                 (std::vector<std::string>{"发财", "你"}));
    // "但是" admits all 4 valid candidates (4 <= quota 12).
    FCITX_ASSERT(quotaGrouped.at("但是") ==
                 (std::vector<std::string>{"我", "你", "今天", "大家"}));
    // Unlisted "今天" falls back to -s 3.
    FCITX_ASSERT(quotaGrouped.at("今天") ==
                 (std::vector<std::string>{"天气", "去", "很"}));
    // OOV prefix "词表外前词" is rejected even though listed in quota.tsv.
    FCITX_ASSERT(!quotaGrouped.contains("词表外前词"));

    // Verify end-to-end runtime Prediction lookup against sample.lm.predict.
    {
        libime::UserLanguageModel ulm(lmPath.c_str());
        libime::Prediction pred;
        pred.setUserLanguageModel(&ulm);
        FCITX_ASSERT(pred.predict(std::vector<std::string>{"对不起"}, 5) ==
                     (std::vector<std::string>{"我", "大家", "你", "老板",
                                               "今天"}));
        FCITX_ASSERT(pred.predict(std::vector<std::string>{"恭喜"}, 5) ==
                     (std::vector<std::string>{"发财", "你"}));
        FCITX_ASSERT(pred.predict(std::vector<std::string>{"今天"}, 5) ==
                     (std::vector<std::string>{"天气", "去", "很"}));
    }

    // 4. Error handling & validation for invalid -Q arguments and malformed lines.
    const fs::path badOut = tmp.dir / "bad.predict";
    auto expectQuotaFailure = [&](const fs::path &qPath) {
        std::string errMsg;
        const int rc = runProcess(
            LIBIME_PREDICTION_BIN,
            {"-s", "3", "-Q", qPath.string(), lmPath.string(),
             predictArpaPath.string(), badOut.string()},
            &errMsg);
        FCITX_ASSERT(rc != 0);
        FCITX_ASSERT(!errMsg.empty());
    };

    // Non-existent file and directory path.
    expectQuotaFailure(tmp.dir / "does_not_exist.tsv");
    expectQuotaFailure(tmp.dir);

    const std::vector<std::string> invalidContents = {
        "对不起 5\n",                                   // missing tab
        "对不起\t5\t10\n",                              // extra tab column
        "\t5\n",                                        // empty prefix
        "\t\n",                                         // bare tab
        " 对不起\t5\n",                                 // leading space in prefix
        "对不起 \t5\n",                                 // trailing space in prefix
        "<unk>\t5\n",                                   // forbidden <unk> prefix
        "<s>\t5\n",                                     // forbidden <s> prefix
        "</s>\t5\n",                                    // forbidden </s> prefix
        "前|词\t5\n",                                   // forbidden '|' delimiter
        "对不起\t\n",                                   // missing count
        "对不起\t0\n",                                  // zero count
        "对不起\t00\n",                                 // multi-digit zero count
        "对不起\t-3\n",                                 // negative count
        "对不起\tabc\n",                                // non-numeric count
        "对不起\t5abc\n",                               // trailing garbage
        "对不起\t3.5\n",                                // floating-point count
        "对不起\t9999999999999999999999999999999\n",    // integer overflow
    };

    for (size_t i = 0; i < invalidContents.size(); ++i) {
        const fs::path badQuota =
            tmp.dir / ("bad_quota_" + std::to_string(i) + ".tsv");
        writeBinaryFile(badQuota, invalidContents[i]);
        expectQuotaFailure(badQuota);
    }

    return 0;
}
