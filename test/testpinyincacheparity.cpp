/*
 * SPDX-FileCopyrightText: 2026 ZCubed Contributors
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>
#include <fcitx-utils/log.h>
#include "libime/core/decoder.h"
#include "libime/core/historybigram.h"
#include "libime/core/languagemodel.h"
#include "libime/core/lattice.h"
#include "libime/core/lrucache.h"
#include "libime/core/segmentgraph.h"
#include "libime/core/userlanguagemodel.h"
#include "libime/pinyin/pinyincorrectionprofile.h"
#include "libime/pinyin/pinyincontext.h"
#include "libime/pinyin/pinyindecoder.h"
#include "libime/pinyin/pinyindictionary.h"
#include "libime/pinyin/pinyinencoder.h"
#include "libime/pinyin/pinyinime.h"
#include "libime/pinyin/pinyinmatchstate.h"
#include "libime/pinyin/shuangpinprofile.h"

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

int runProcess(const std::string &exe, const std::vector<std::string> &args) {
    const pid_t pid = ::fork();
    FCITX_ASSERT(pid >= 0);
    if (pid == 0) {
        const int devNull = ::open("/dev/null", O_WRONLY);
        if (devNull >= 0) {
            ::dup2(devNull, STDOUT_FILENO);
            ::dup2(devNull, STDERR_FILENO);
            ::close(devNull);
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
    int status = 0;
    FCITX_ASSERT(::waitpid(pid, &status, 0) == pid);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

struct CandidateSnapshot {
    std::string text;
    std::string fullPinyin;
    float score = 0.0F;

    bool operator==(const CandidateSnapshot &other) const {
        return text == other.text && fullPinyin == other.fullPinyin &&
               std::fabs(score - other.score) <= 1e-5F;
    }
};

std::vector<CandidateSnapshot>
snapshotCandidates(const libime::PinyinContext &ctx) {
    std::vector<CandidateSnapshot> out;
    const auto &cands = ctx.candidates();
    out.reserve(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        out.push_back(CandidateSnapshot{
            .text = cands[i].toString(),
            .fullPinyin = ctx.candidateFullPinyin(i),
            .score = cands[i].score(),
        });
    }
    FCITX_ASSERT(ctx.candidateSet().size() <= cands.size());
    for (const auto &item : out) {
        FCITX_ASSERT(ctx.candidateSet().contains(item.text));
    }
    return out;
}

void assertSnapshotsIdentical(const std::vector<CandidateSnapshot> &lhs,
                              const std::vector<CandidateSnapshot> &rhs) {
    FCITX_ASSERT(lhs.size() == rhs.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
        FCITX_ASSERT(lhs[i] == rhs[i]);
    }
}

void testLruCacheSetCapacity() {
    libime::LRUCache<std::string, int> cache;
    FCITX_ASSERT(cache.capacity() == 80);

    cache.setCapacity(4);
    FCITX_ASSERT(cache.capacity() == 4);
    for (int i = 0; i < 6; ++i) {
        cache.insert("k" + std::to_string(i), i);
    }
    FCITX_ASSERT(cache.size() == 4);
    FCITX_ASSERT(cache.find("k0") == nullptr);
    FCITX_ASSERT(cache.find("k1") == nullptr);
    // Refresh k2 to MRU, then shrink capacity to 2 -> k2 and k5 must survive.
    FCITX_ASSERT(cache.find("k2") != nullptr);
    FCITX_ASSERT(cache.find("k5") != nullptr);
    cache.setCapacity(2);
    FCITX_ASSERT(cache.capacity() == 2);
    FCITX_ASSERT(cache.size() == 2);
    FCITX_ASSERT(cache.find("k2") != nullptr);
    FCITX_ASSERT(cache.find("k5") != nullptr);
    FCITX_ASSERT(cache.find("k3") == nullptr);
    FCITX_ASSERT(cache.find("k4") == nullptr);

    // Zero capacity clamps safely to 1 without underflowing on insert.
    cache.setCapacity(0);
    FCITX_ASSERT(cache.capacity() == 1);
    FCITX_ASSERT(cache.size() == 1);
    cache.insert("only", 42);
    FCITX_ASSERT(cache.size() == 1);
    FCITX_ASSERT(cache.find("only") != nullptr && *cache.find("only") == 42);
}

void testStringToInitialViewParity() {
    using libime::PinyinEncoder;
    FCITX_ASSERT(PinyinEncoder::stringToInitialView("") ==
                 PinyinEncoder::stringToInitial(""));
    const std::string chars = "abcdefghijklmnopqrstuvwxyzAZ09'_";
    for (char a : chars) {
        const std::string s1(1, a);
        FCITX_ASSERT(PinyinEncoder::stringToInitialView(s1) ==
                     PinyinEncoder::stringToInitial(s1));
        for (char b : chars) {
            const std::string s2{a, b};
            FCITX_ASSERT(PinyinEncoder::stringToInitialView(s2) ==
                         PinyinEncoder::stringToInitial(s2));
        }
    }
    for (std::string_view s3 : {"zhh", "chh", "shh", "ang", "nih"}) {
        FCITX_ASSERT(PinyinEncoder::stringToInitialView(s3) ==
                     PinyinEncoder::stringToInitial(std::string(s3)));
    }
}

void testL0aNoBogusIuvDeadEdgeAndIncrementalMerge() {
    libime::PinyinCorrectionProfile qwerty(
        libime::BuiltinPinyinCorrectionProfile::Qwerty);
    const libime::PinyinFuzzyFlags flags{
        libime::PinyinFuzzyFlag::Inner,
        libime::PinyinFuzzyFlag::InnerShort,
        libime::PinyinFuzzyFlag::PartialFinal,
        libime::PinyinFuzzyFlag::Correction,
        libime::PinyinFuzzyFlag::EditTypo,
        libime::PinyinFuzzyFlag::Transpose,
    };

    // Sentence #8 prefix: "jinianqianbeiyisanyuan" has reachable 'i' at idx=3.
    // Under multi-pass flagsToTry, secondary !Correction pass must NOT attach a
    // bogus 3 -> end dead edge, so extending by one character only invalidates
    // the tail instead of discarding idx >= 3.
    const std::string s1 = "jinianqianbeiyisanyuandezhuanjia";
    const std::string s2 = "jinianqianbeiyisanyuandezhuanjiay";
    auto g1 = libime::PinyinEncoder::parseUserPinyin(s1, &qwerty, flags);
    if (!g1.nodes(3).empty()) {
        for (const auto &next : g1.node(3).nexts()) {
            FCITX_ASSERT(next.index() < g1.size());
        }
    }
    auto g2 = libime::PinyinEncoder::parseUserPinyin(s2, &qwerty, flags);
    std::unordered_set<size_t> discardedIndices;
    g1.merge(g2, [&](const std::unordered_set<const libime::SegmentGraphNode *>
                         &discarded) {
        for (const auto *n : discarded) {
            discardedIndices.insert(n->index());
        }
    });
    // Early prefix nodes (0..20, including idx=3) must survive incremental merge!
    for (size_t idx = 0; idx <= 20; ++idx) {
        FCITX_ASSERT(!discardedIndices.contains(idx));
    }
    FCITX_ASSERT(g1.checkGraph());

    // When Correction and Letter are OFF (single pass), unparseable 'i/u/v'
    // tail must still span [iter, end) to match upstream testpinyinencoder:59
    // check("biiiiiilp", None, {"bi", "iiiiilp"}).
    auto gNoCorr = libime::PinyinEncoder::parseUserPinyin(
        "biiiiiilp", nullptr, libime::PinyinFuzzyFlag::None);
    FCITX_ASSERT(gNoCorr.checkGraph());
    FCITX_ASSERT(!gNoCorr.nodes(0).empty() && !gNoCorr.nodes(2).empty());
    FCITX_ASSERT(gNoCorr.node(2).nextSize() == 1);
    FCITX_ASSERT(gNoCorr.node(2).nexts().front().index() == 9);

    // Unmatchable leading 'u'/'v' under Correction ("uz...", "vx...") must emit
    // a 1-byte fallback step on passIdx == 0 without any bogus tail edge.
    auto gUz = libime::PinyinEncoder::parseUserPinyin("uznihao", &qwerty, flags);
    FCITX_ASSERT(gUz.checkGraph());
    for (const auto &next : gUz.node(0).nexts()) {
        FCITX_ASSERT(next.index() < gUz.size());
    }
}

void testL0bSegmentGraphOrderIndependentCheck() {
    // Two graphs with identical front() (2 -> 6) and identical remaining edge
    // sets ({2 -> 4, 2 -> 5}) added in different orders must not trigger a
    // false mismatch at idx=2 on merge() (mirrors sentence #9 idx=27).
    libime::SegmentGraph g1("abcdefgh");
    g1.addNext(0, 2);
    g1.addNext(2, 6);
    g1.addNext(2, 5);
    g1.addNext(2, 4);
    g1.addNext(4, 8);
    g1.addNext(5, 8);
    g1.addNext(6, 8);

    libime::SegmentGraph g2("abcdefghi");
    g2.addNext(0, 2);
    g2.addNext(2, 6);
    g2.addNext(2, 4);
    g2.addNext(2, 5);
    g2.addNext(4, 8);
    g2.addNext(5, 8);
    g2.addNext(6, 8);
    g2.addNext(8, 9);

    const auto *origNode2 = &g1.node(2);
    const auto *origNode4 = &g1.node(4);
    std::unordered_set<const libime::SegmentGraphNode *> discarded;
    g1.merge(g2, [&](const std::unordered_set<const libime::SegmentGraphNode *>
                         &nodes) { discarded = nodes; });
    FCITX_ASSERT(!discarded.contains(origNode2));
    FCITX_ASSERT(!discarded.contains(origNode4));
    FCITX_ASSERT(&g1.node(2) == origNode2);
    FCITX_ASSERT(&g1.node(4) == origNode4);
    FCITX_ASSERT(g1.node(2).nexts().front().index() == 6);
    FCITX_ASSERT(g1.checkGraph());

    // Conversely, if front() changes (2 -> 6 vs 2 -> 4), check() MUST detect
    // the mismatch at idx=2 to preserve encodeOneUserPinyin / distanceToEnd.
    libime::SegmentGraph g3("abcdefghi");
    g3.addNext(0, 2);
    g3.addNext(2, 4);
    g3.addNext(2, 5);
    g3.addNext(2, 6);
    g3.addNext(4, 8);
    g3.addNext(5, 8);
    g3.addNext(6, 8);
    g3.addNext(8, 9);
    std::unordered_set<const libime::SegmentGraphNode *> discardedFrontDiff;
    g1.merge(g3, [&](const std::unordered_set<const libime::SegmentGraphNode *>
                         &nodes) { discardedFrontDiff = nodes; });
    FCITX_ASSERT(discardedFrontDiff.contains(origNode2));
    FCITX_ASSERT(g1.node(2).nexts().front().index() == 4);
}

void buildTestLanguageModel(const fs::path &dir, fs::path &outLmPath) {
    const fs::path arpaPath = dir / "test_cache.arpa";
    outLmPath = dir / "test_cache.lm";

    const std::vector<std::string> vocab = {
        "你",     "好",     "你好",   "泥好",   "拟好",   "霓好",   "吗",
        "西",     "安",     "西安",   "先",     "仙",     "装",     "庄",
        "状",     "中",     "国",     "中国",   "我",     "知",     "道",
        "知道",   "今",     "天",     "今天",   "天",     "气",     "天气",
        "真",     "不错",   "独特",   "赌特",   "机",     "年",     "前",
    };

    std::unordered_set<std::string> uniqueWords;
    std::vector<std::string> unigrams = {
        "-6.5000\t<unk>",
        "-99.0000\t<s>\t-0.3000",
        "-1.2000\t</s>",
    };
    int idx = 0;
    for (const auto &w : vocab) {
        if (uniqueWords.insert(w).second) {
            std::ostringstream u;
            u << (-2.0500 - static_cast<double>(idx) * 0.07) << '\t' << w
              << "\t" << (-0.1000 - static_cast<double>(idx) * 0.01);
            unigrams.push_back(u.str());
            ++idx;
        }
    }

    const std::vector<std::string> trigramTriples = {
        "<s> 你好 吗",    "<s> 我 知道",    "我 知道 今天",   "知道 今天 天气",
        "今天 天气 真",   "天气 真 不错",   "<s> 今天 天气",  "<s> 西安 今天",
        "西安 今天 天气", "中国 西安 今天", "你好 吗 </s>",   "真 不错 </s>",
        "<s> 你 好",      "你 好 吗",       "<s> 西 安",      "<s> 中 国",
        "西 安 今天",     "中 国 西安",     "今 天 天气",     "知 道 今天",
    };

    std::vector<std::string> bigramPairs = {
        "<s> 你好",  "<s> 我",    "<s> 今天",  "<s> 西安",  "<s> 中国",
        "你好 吗",   "我 知道",   "知道 今天", "今天 天气", "天气 真",
        "真 不错",   "西安 今天", "中国 西安", "你 好",     "西 安",
        "中 国",     "今 天",     "天 气",     "知 道",     "独特 吗",
        "吗 </s>",   "不错 </s>",
    };
    std::unordered_set<std::string> seenBigrams(bigramPairs.begin(),
                                                bigramPairs.end());
    for (const auto &tri : trigramTriples) {
        const size_t sp1 = tri.find(' ');
        const size_t sp2 = tri.find(' ', sp1 + 1);
        const std::string prefixBi = tri.substr(0, sp2);
        const std::string suffixBi = tri.substr(sp1 + 1);
        if (seenBigrams.insert(prefixBi).second) {
            bigramPairs.push_back(prefixBi);
        }
        if (seenBigrams.insert(suffixBi).second) {
            bigramPairs.push_back(suffixBi);
        }
    }

    std::vector<std::string> bigrams;
    for (size_t i = 0; i < bigramPairs.size(); ++i) {
        std::ostringstream b;
        b << (-0.5500 - static_cast<double>(i) * 0.05) << '\t'
          << bigramPairs[i];
        if (!bigramPairs[i].ends_with("</s>")) {
            b << '\t' << (-0.0800 - static_cast<double>(i) * 0.01);
        }
        bigrams.push_back(b.str());
    }

    std::vector<std::string> trigrams;
    for (size_t i = 0; i < trigramTriples.size(); ++i) {
        std::ostringstream t;
        t << (-0.4500 - static_cast<double>(i) * 0.05) << '\t'
          << trigramTriples[i];
        trigrams.push_back(t.str());
    }

    std::ostringstream oss;
    oss << "\\data\\\n"
        << "ngram 1=" << unigrams.size() << '\n'
        << "ngram 2=" << bigrams.size() << '\n'
        << "ngram 3=" << trigrams.size() << "\n\n\\1-grams:\n";
    for (const auto &u : unigrams) {
        oss << u << '\n';
    }
    oss << "\n\\2-grams:\n";
    for (const auto &b : bigrams) {
        oss << b << '\n';
    }
    oss << "\n\\3-grams:\n";
    for (const auto &t : trigrams) {
        oss << t << '\n';
    }
    oss << "\n\\end\\\n";

    std::ofstream out(arpaPath, std::ios::out | std::ios::binary);
    FCITX_ASSERT(out.is_open());
    const std::string data = oss.str();
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();

    FCITX_ASSERT(runProcess(LIBIME_SLM_BUILD_BINARY_BIN,
                            {"-s", "-a", "22", "-q", "4", "trie",
                             arpaPath.string(), outLmPath.string()}) == 0);
}

void populateBaseDictionaries(libime::PinyinDictionary &dict, size_t &emptyIdx,
                              size_t &upperAIdx, size_t &upperBIdx) {
    using libime::PinyinDictionary;
    // SystemDict (0): core words + overlapping homophones to be shadowed.
    const std::vector<std::tuple<std::string, std::string, float>> sysWords = {
        {"ni", "你", -1.0F},         {"hao", "好", -1.1F},
        {"ni'hao", "你好", -2.5F},   {"ni'hao", "泥好", -2.8F},
        {"ni'hao", "拟好", -3.2F},   {"ni'hao", "霓好", -3.4F},
        {"ma", "吗", -1.2F},         {"xi", "西", -1.2F},
        {"an", "安", -1.3F},         {"xi'an", "西安", -1.5F},
        {"xian", "先", -1.4F},       {"xian", "仙", -1.9F},
        {"zhuang", "装", -1.5F},     {"zhuang", "庄", -1.7F},
        {"zhuang", "状", -1.9F},     {"zhong", "中", -1.1F},
        {"guo", "国", -1.2F},        {"zhong'guo", "中国", -1.3F},
        {"wo", "我", -0.9F},         {"zhi", "知", -1.3F},
        {"dao", "道", -1.4F},        {"zhi'dao", "知道", -1.2F},
        {"jin", "今", -1.3F},        {"tian", "天", -1.2F},
        {"jin'tian", "今天", -1.1F}, {"qi", "气", -1.4F},
        {"tian'qi", "天气", -1.2F},  {"zhen", "真", -1.3F},
        {"bu", "不", -1.0F},         {"cuo", "错", -1.4F},
        {"bu'cuo", "不错", -1.3F},   {"du'te", "独特", -2.6F},
        {"du'te", "赌特", -2.9F},    {"nian", "年", -1.3F},
        {"qian", "前", -1.3F},
    };
    for (const auto &[py, hz, cost] : sysWords) {
        dict.addWord(PinyinDictionary::SystemDict, py, hz, cost);
    }

    // EmptyDict: stays empty initially to verify trie.empty() fast-skip.
    dict.addEmptyDict();
    emptyIdx = dict.dictSize() - 1;
    // UpperDictA: shadows "拟好" and singleton-tail "独特" (exercises Cedar
    // m_tail transition inside prefix shadow probe).
    dict.addEmptyDict();
    upperAIdx = dict.dictSize() - 1;
    dict.addWord(upperAIdx, "ni'hao", "拟好", -0.8F);
    dict.addWord(upperAIdx, "du'te", "独特", -0.9F);

    // UpperDictB: shadows "你好" and "霓好".
    dict.addEmptyDict();
    upperBIdx = dict.dictSize() - 1;
    dict.addWord(upperBIdx, "ni'hao", "你好", -0.6F);
    dict.addWord(upperBIdx, "ni'hao", "霓好", -0.95F);

    dict.setOverrideOrder(
        {emptyIdx, upperAIdx, upperBIdx, PinyinDictionary::SystemDict});
}

void assertUncachedVsCachedDecoderParity(libime::PinyinIME &ime,
                                         const std::vector<std::string> &seq,
                                         bool testNullHelper) {
    libime::PinyinContext helperCtx(&ime);
    helperCtx.setCacheSize(1024);
    libime::PinyinMatchState warmState(&helperCtx);
    warmState.setCacheSize(1024);

    libime::SegmentGraph cachedGraph;
    libime::Lattice cachedLattice;
    const libime::State rootState = ime.model()->nullState();

    for (const auto &typed : seq) {
        libime::SegmentGraph refGraph =
            helperCtx.useShuangpin()
                ? libime::PinyinEncoder::parseUserShuangpin(
                      typed, *ime.shuangpinProfile(), ime.fuzzyFlags())
                : libime::PinyinEncoder::parseUserPinyin(
                      typed, ime.correctionProfile().get(), ime.fuzzyFlags());

        // 1. Reference decode: either helper == nullptr (when flags == None and
        //    partialLongWordLimit == 0, exercising the uncached else branch in
        //    pinyindictionary.cpp) or a brand-new cold PinyinMatchState.
        libime::Lattice refLattice;
        libime::PinyinMatchState coldState(&helperCtx);
        void *refHelper = testNullHelper ? nullptr : static_cast<void *>(&coldState);
        FCITX_ASSERT(ime.decoder()->decode(
            refLattice, refGraph, ime.nbest(), rootState, ime.maxDistance(),
            ime.minPath(), ime.beamSize(), ime.frameSize(), refHelper));

        // 2. Incremental warm-cache decode (helper == &warmState).
        libime::SegmentGraph nextGraph =
            helperCtx.useShuangpin()
                ? libime::PinyinEncoder::parseUserShuangpin(
                      typed, *ime.shuangpinProfile(), ime.fuzzyFlags())
                : libime::PinyinEncoder::parseUserPinyin(
                      typed, ime.correctionProfile().get(), ime.fuzzyFlags());
        cachedGraph.merge(
            nextGraph,
            [&](const std::unordered_set<const libime::SegmentGraphNode *>
                    &nodes) {
                cachedLattice.discardNode(nodes);
                warmState.discardNode(nodes);
            });
        FCITX_ASSERT(ime.decoder()->decode(
            cachedLattice, cachedGraph, ime.nbest(), rootState,
            ime.maxDistance(), ime.minPath(), ime.beamSize(), ime.frameSize(),
            &warmState));

        FCITX_ASSERT(refLattice.sentenceSize() == cachedLattice.sentenceSize());
        for (size_t i = 0; i < refLattice.sentenceSize(); ++i) {
            FCITX_ASSERT(refLattice.sentence(i).toString() ==
                         cachedLattice.sentence(i).toString());
            FCITX_ASSERT(std::fabs(refLattice.sentence(i).score() -
                                   cachedLattice.sentence(i).score()) <= 1e-5F);
        }
    }
}

} // namespace

int main() {
    testLruCacheSetCapacity();
    testStringToInitialViewParity();
    testL0aNoBogusIuvDeadEdgeAndIncrementalMerge();
    testL0bSegmentGraphOrderIndependentCheck();

    TempDirGuard tmp("libime_testpinyincacheparity");
    fs::path lmPath;
    buildTestLanguageModel(tmp.dir, lmPath);

    auto dict = std::make_unique<libime::PinyinDictionary>();
    size_t emptyIdx = 0;
    size_t upperAIdx = 0;
    size_t upperBIdx = 0;
    populateBaseDictionaries(*dict, emptyIdx, upperAIdx, upperBIdx);

    auto model = std::make_unique<libime::UserLanguageModel>(lmPath.c_str());
    libime::PinyinIME ime(std::move(dict), std::move(model));
    ime.setNBest(2);
    ime.setBeamSize(24);
    ime.setFrameSize(60);
    ime.setWordCandidateLimit(0);
    ime.setPartialLongWordLimit(3);
    ime.setCorrectionProfile(std::make_shared<libime::PinyinCorrectionProfile>(
        libime::BuiltinPinyinCorrectionProfile::Qwerty));
    ime.setFuzzyFlags({
        libime::PinyinFuzzyFlag::Inner,
        libime::PinyinFuzzyFlag::InnerShort,
        libime::PinyinFuzzyFlag::PartialFinal,
        libime::PinyinFuzzyFlag::Z_ZH,
        libime::PinyinFuzzyFlag::C_CH,
        libime::PinyinFuzzyFlag::S_SH,
        libime::PinyinFuzzyFlag::AN_ANG,
        libime::PinyinFuzzyFlag::EN_ENG,
        libime::PinyinFuzzyFlag::IN_ING,
        libime::PinyinFuzzyFlag::Correction,
        libime::PinyinFuzzyFlag::EditTypo,
        libime::PinyinFuzzyFlag::Transpose,
    });

    // 1. Default cacheSize compatibility check.
    {
        libime::PinyinContext defaultCtx(&ime);
        FCITX_ASSERT(defaultCtx.cacheSize() == 80);
    }

    // 2a. True uncached (helper == nullptr) vs cached Decoder parity under
    //     PinyinFuzzyFlag::None + partialLongWordLimit == 0.
    {
        const auto savedFlags = ime.fuzzyFlags();
        const auto savedLimit = ime.partialLongWordLimit();
        const auto savedProfile = ime.correctionProfile();
        ime.setFuzzyFlags(libime::PinyinFuzzyFlag::None);
        ime.setPartialLongWordLimit(0);
        ime.setCorrectionProfile(nullptr);
        assertUncachedVsCachedDecoderParity(
            ime,
            {"n", "ni", "nihao", "nihaoma", "xi", "xian", "xi'an", "zhuang",
             "wozhidaojintiantianqizhenbucuo"},
            /*testNullHelper=*/true);
        ime.setCorrectionProfile(savedProfile);
        ime.setPartialLongWordLimit(savedLimit);
        ime.setFuzzyFlags(savedFlags);
    }

    // 2b. Full fuzzy + typo + PartialFinal + partialLongWordLimit(3): cold
    //     fresh PinyinMatchState vs warm incremental PinyinMatchState,
    //     including multi-predecessor graph.end() ("xian", "zhuang", "xi'an"),
    //     PartialFinal end-of-input '$' isolation, and backspace/retype steps.
    assertUncachedVsCachedDecoderParity(
        ime,
        {"x", "xi", "xia", "xian", "xi", "xi'an", "z", "zh", "zhu", "zhua",
         "zhuan", "zhuang", "wo", "wozh", "wozhidao",
         "wozhidaojintiantianqizhenbucuo"},
        /*testNullHelper=*/false);

    // 3. Keystroke-by-keystroke & backspace/retype parity across tiered cache
    //    sizes (1, 32, 80, 1024) against cold from-scratch context on 26-key
    //    long sentence + keyCosts + cursor movement.
    {
        const std::string longInput =
            "wozhidaojintiantianqizhenbucuoxianzhongguonihaoma";
        libime::PinyinContext ctx1(&ime);
        libime::PinyinContext ctx32(&ime);
        libime::PinyinContext ctx80(&ime);
        libime::PinyinContext ctx1024(&ime);
        ctx1.setCacheSize(1);
        ctx32.setCacheSize(32);
        ctx80.setCacheSize(80);
        ctx1024.setCacheSize(1024);

        libime::PinyinMatchState::KeyCosts costs;
        for (size_t i = 0; i < longInput.size(); ++i) {
            std::array<float, 26> row{};
            row.fill(-3.0F);
            const char ch = longInput[i];
            if (ch >= 'a' && ch <= 'z') {
                row[static_cast<size_t>(ch - 'a')] = 0.0F;
                row[static_cast<size_t>((ch - 'a' + 1) % 26)] = -0.12F;
            }
            costs.push_back(row);

            ctx1.setKeyCosts(costs);
            ctx32.setKeyCosts(costs);
            ctx80.setKeyCosts(costs);
            ctx1024.setKeyCosts(costs);

            const std::string step(1, ch);
            ctx1.type(step);
            ctx32.type(step);
            ctx80.type(step);
            ctx1024.type(step);

            // Dynamic mid-sentence setCacheSize toggle check.
            if (i == 18) {
                ctx32.setCacheSize(16);
                ctx32.setCacheSize(32);
            }

            libime::PinyinContext cold(&ime);
            cold.setKeyCosts(costs);
            cold.type(longInput.substr(0, i + 1));

            const auto expected = snapshotCandidates(cold);
            assertSnapshotsIdentical(expected, snapshotCandidates(ctx1));
            assertSnapshotsIdentical(expected, snapshotCandidates(ctx32));
            assertSnapshotsIdentical(expected, snapshotCandidates(ctx80));
            assertSnapshotsIdentical(expected, snapshotCandidates(ctx1024));
        }

        // Partial backspace + retype must hit '$' / mid-input caches cleanly
        // and stay 100% identical to a cold context.
        ctx1024.erase(longInput.size() - 7, longInput.size());
        costs.resize(longInput.size() - 7);
        ctx1024.setKeyCosts(costs);
        {
            libime::PinyinContext coldBack(&ime);
            coldBack.setKeyCosts(costs);
            coldBack.type(longInput.substr(0, longInput.size() - 7));
            assertSnapshotsIdentical(snapshotCandidates(coldBack),
                                     snapshotCandidates(ctx1024));
        }

        // Cursor-mid-sentence candidatesToCursor parity.
        ctx1024.setCursor(8);
        {
            libime::PinyinContext coldCur(&ime);
            coldCur.setKeyCosts(costs);
            coldCur.type(longInput.substr(0, longInput.size() - 7));
            coldCur.setCursor(8);
            const auto &c1 = coldCur.candidatesToCursor();
            const auto &c2 = ctx1024.candidatesToCursor();
            FCITX_ASSERT(c1.size() == c2.size());
            for (size_t i = 0; i < c1.size(); ++i) {
                FCITX_ASSERT(c1[i].toString() == c2[i].toString());
                FCITX_ASSERT(std::fabs(c1[i].score() - c2[i].score()) <= 1e-5F);
            }
        }
    }

    // 4. Nine-key (T9) dense graph end-of-input '$' cache parity ("94394364").
    {
        ime.setShuangpinProfile(std::make_shared<libime::ShuangpinProfile>(
            libime::ShuangpinBuiltinProfile::T9));
        libime::PinyinContext t9Warm(&ime);
        t9Warm.setUseShuangpin(true);
        t9Warm.setCacheSize(1024);
        const std::string t9Digits = "94394364";
        for (size_t i = 0; i < t9Digits.size(); ++i) {
            t9Warm.type(std::string(1, t9Digits[i]));
            libime::PinyinContext t9Cold(&ime);
            t9Cold.setUseShuangpin(true);
            t9Cold.type(t9Digits.substr(0, i + 1));
            assertSnapshotsIdentical(snapshotCandidates(t9Cold),
                                     snapshotCandidates(t9Warm));
        }
        t9Warm.erase(6, 8);
        t9Warm.type("64");
        libime::PinyinContext t9ColdFinal(&ime);
        t9ColdFinal.setUseShuangpin(true);
        t9ColdFinal.type(t9Digits);
        assertSnapshotsIdentical(snapshotCandidates(t9ColdFinal),
                                 snapshotCandidates(t9Warm));
    }

    // 5. Multi-dictionary dynamic mutations (addWord / removeWord / setFlags /
    //    setOverrideOrder / previously-empty trie activation) on a warm context
    //    after partial backspace must match cold from-scratch decode 100%.
    {
        libime::PinyinContext warm(&ime);
        warm.setCacheSize(1024);
        warm.type("nihaoma");

        auto verifyAfterMutation = [&](const std::string &probeTail) {
            // Partially backspace "nihaoma" -> "ni" (leaves warm context alive
            // without full-erase), then retype probeTail so "ni|<tail>" must
            // re-match against invalidated matchState_ caches.
            warm.erase(2, warm.size());
            warm.type(probeTail);
            const std::string fullTyped = std::string(warm.userInput());

            libime::PinyinContext cold(&ime);
            cold.type(fullTyped);
            assertSnapshotsIdentical(snapshotCandidates(cold),
                                     snapshotCandidates(warm));
        };

        // 5a. Swap override order between upperAIdx and upperBIdx.
        ime.dict()->setOverrideOrder(
            {emptyIdx, upperBIdx, upperAIdx,
             libime::PinyinDictionary::SystemDict});
        verifyAfterMutation("haoma");

        // 5b. Disable upperBIdx via setFlags -> SystemDict's "你好" (-2.5) and
        //     "霓好" (-3.4) are no longer shadowed by upperBIdx.
        ime.dict()->setFlags(upperBIdx, libime::PinyinDictFlag::Disabled);
        verifyAfterMutation("haoma");

        // 5c. Re-enable upperBIdx via setFlags.
        ime.dict()->setFlags(upperBIdx, libime::PinyinDictFlags{});
        verifyAfterMutation("haoma");

        // 5d. Populate previously empty dictionary (emptyIdx) so it stops being
        //     skipped by trie.empty() and shadows lower dictionaries.
        ime.dict()->addWord(emptyIdx, "ni'hao", "泥好", -0.2F);
        verifyAfterMutation("haoma");

        // 5e. Remove word from emptyIdx (returns to empty trie) and test
        //     singleton-tail "dute" shadowing when toggling upperAIdx.
        FCITX_ASSERT(ime.dict()->removeWord(emptyIdx, "ni'hao", "泥好"));
        FCITX_ASSERT(ime.dict()->trie(emptyIdx)->empty());
        warm.clear();
        warm.type("dute");
        {
            libime::PinyinContext coldDute(&ime);
            coldDute.type("dute");
            assertSnapshotsIdentical(snapshotCandidates(coldDute),
                                     snapshotCandidates(warm));
        }
        ime.dict()->setFlags(upperAIdx, libime::PinyinDictFlag::Disabled);
        verifyAfterMutation("te");
        ime.dict()->setFlags(upperAIdx, libime::PinyinDictFlags{});
        verifyAfterMutation("te");
    }

    // 6. Full erase(0, size()) / clear() must shrink candidate vectors and
    //    hash sets whose capacity/bucket_count grew past 256.
    {
        for (int i = 0; i < 320; ++i) {
            ime.dict()->addWord(libime::PinyinDictionary::SystemDict, "ji",
                                "机" + std::to_string(i),
                                -1.5F - static_cast<float>(i) * 0.01F);
        }
        libime::PinyinContext largeCtx(&ime);
        largeCtx.setCacheSize(1024);
        largeCtx.type("jinihao");
        FCITX_ASSERT(largeCtx.candidates().size() > 260);
        FCITX_ASSERT(largeCtx.candidates().capacity() > 256);
        FCITX_ASSERT(largeCtx.candidateSet().bucket_count() > 256);

        largeCtx.setCursor(2);
        FCITX_ASSERT(largeCtx.candidatesToCursor().size() > 260);
        FCITX_ASSERT(largeCtx.candidatesToCursor().capacity() > 256);
        FCITX_ASSERT(largeCtx.candidatesToCursorSet().bucket_count() > 256);

        largeCtx.erase(0, largeCtx.size());
        FCITX_ASSERT(largeCtx.empty());
        FCITX_ASSERT(largeCtx.candidates().capacity() <= 256);
        FCITX_ASSERT(largeCtx.candidateSet().bucket_count() <= 256);
    }

    // 7. P2-1: Exhaustive 256x256 initialFinalToPinyinStringView byte-for-byte
    //    equivalence (including Zero initial, N/L + V/VE -> "ü"/"üe", letters,
    //    and out-of-range enum casts).
    {
        using libime::PinyinEncoder;
        using libime::PinyinFinal;
        using libime::PinyinInitial;
        auto refBuild = [](PinyinInitial initial,
                           PinyinFinal final) -> std::string {
            std::string result = PinyinEncoder::initialToString(initial);
            std::string finalString;
            switch (final) {
            case PinyinFinal::VE:
            case PinyinFinal::V:
                if (initial == PinyinInitial::N ||
                    initial == PinyinInitial::L) {
                    finalString = (final == PinyinFinal::VE) ? "üe" : "ü";
                    break;
                }
                // FALLTHROUGH
            default:
                finalString = PinyinEncoder::finalToString(final);
                break;
            }
            result.append(finalString);
            return result;
        };
        for (int ic = 0; ic < 256; ++ic) {
            for (int fc = 0; fc < 256; ++fc) {
                const auto ini =
                    static_cast<PinyinInitial>(static_cast<char>(ic));
                const auto fin =
                    static_cast<PinyinFinal>(static_cast<char>(fc));
                const std::string expected = refBuild(ini, fin);
                const std::string_view gotView =
                    PinyinEncoder::initialFinalToPinyinStringView(ini, fin);
                const std::string gotStr =
                    PinyinEncoder::initialFinalToPinyinString(ini, fin);
                FCITX_ASSERT(gotView == expected);
                FCITX_ASSERT(gotStr == expected);
            }
        }
        FCITX_ASSERT(PinyinEncoder::initialFinalToPinyinStringView(
                         PinyinInitial::N, PinyinFinal::V) == "nü");
        FCITX_ASSERT(PinyinEncoder::initialFinalToPinyinStringView(
                         PinyinInitial::L, PinyinFinal::V) == "lü");
        FCITX_ASSERT(PinyinEncoder::initialFinalToPinyinStringView(
                         PinyinInitial::N, PinyinFinal::VE) == "nüe");
        FCITX_ASSERT(PinyinEncoder::initialFinalToPinyinStringView(
                         PinyinInitial::L, PinyinFinal::VE) == "lüe");
        FCITX_ASSERT(PinyinEncoder::initialFinalToPinyinStringView(
                         PinyinInitial::Zero, PinyinFinal::AN) == "an");
    }

    // 8. P0-1: HistoryBigram O(1) empty fast-path, bf == 0 unigramFreq(prev)
    //    skip, lazy ValidationCodeExtractor (with & without wordCodeSeparator),
    //    and forget/clear transitions.
    {
        libime::HistoryBigram hist;
        size_t extractorCalls = 0;
        auto countingExtractor =
            [&extractorCalls](const libime::WordNode *node) -> std::string {
            ++extractorCalls;
            if (!node) {
                return "";
            }
            if (node->word() == "你好") {
                return "nh_code";
            }
            if (node->word() == "世界") {
                return "sj_code";
            }
            return "other_code";
        };
        libime::WordNode prevNode("你好", 1);
        libime::WordNode curNode("世界", 2);
        libime::WordNode missNode("未见词", 3);

        // 8a. Empty HistoryBigram: O(1) return == unknownPenalty(), 0 extractor calls.
        const float emptyScore =
            hist.scoreWithCode(&prevNode, &curNode, countingExtractor);
        FCITX_ASSERT(std::bit_cast<uint32_t>(emptyScore) ==
                     std::bit_cast<uint32_t>(hist.unknownPenalty()));
        FCITX_ASSERT(extractorCalls == 0);

        // 8b. Uncoded entries (no wordCodeSeparator '\x02' in trie):
        //     must match scoreWithCode(WordWithCodeView) bit-for-bit AND still
        //     invoke countingExtractor 0 times!
        hist.add(std::vector<std::string>{"你好", "世界"});
        const float uncodedHitNode =
            hist.scoreWithCode(&prevNode, &curNode, countingExtractor);
        const float uncodedHitView =
            hist.scoreWithCode({"你好", "nh_code"}, {"世界", "sj_code"});
        FCITX_ASSERT(std::bit_cast<uint32_t>(uncodedHitNode) ==
                     std::bit_cast<uint32_t>(uncodedHitView));
        FCITX_ASSERT(extractorCalls == 0);

        // bf == 0 case ("未见词" -> "世界"): skips unigramFreq(prev), still bit-exact.
        const float uncodedBfZeroNode =
            hist.scoreWithCode(&missNode, &curNode, countingExtractor);
        const float uncodedBfZeroView =
            hist.scoreWithCode({"未见词", "other_code"}, {"世界", "sj_code"});
        FCITX_ASSERT(std::bit_cast<uint32_t>(uncodedBfZeroNode) ==
                     std::bit_cast<uint32_t>(uncodedBfZeroView));
        FCITX_ASSERT(extractorCalls == 0);

        // 8c. Coded entries (with wordCodeSeparator '\x02'):
        //     miss words must still invoke extractor 0 times; hit words invoke
        //     extractor at most once per distinct node across all 3 pools!
        hist.clear();
        FCITX_ASSERT(std::bit_cast<uint32_t>(hist.scoreWithCode(
                         &prevNode, &curNode, countingExtractor)) ==
                     std::bit_cast<uint32_t>(hist.unknownPenalty()));
        FCITX_ASSERT(extractorCalls == 0);

        hist.addWithCode({{"你好", "nh_code"}, {"世界", "sj_code"}});
        (void)hist.scoreWithCode(&missNode, &missNode, countingExtractor);
        FCITX_ASSERT(extractorCalls == 0);

        const float codedHitNode =
            hist.scoreWithCode(&prevNode, &curNode, countingExtractor);
        const float codedHitView =
            hist.scoreWithCode({"你好", "nh_code"}, {"世界", "sj_code"});
        FCITX_ASSERT(std::bit_cast<uint32_t>(codedHitNode) ==
                     std::bit_cast<uint32_t>(codedHitView));
        FCITX_ASSERT(extractorCalls == 2);

        // useOnlyUnigram mode & forget + clear parity.
        hist.setUseOnlyUnigram(true);
        extractorCalls = 0;
        const float uniOnlyNode =
            hist.scoreWithCode(&prevNode, &curNode, countingExtractor);
        const float uniOnlyView =
            hist.scoreWithCode({"你好", "nh_code"}, {"世界", "sj_code"});
        FCITX_ASSERT(std::bit_cast<uint32_t>(uniOnlyNode) ==
                     std::bit_cast<uint32_t>(uniOnlyView));
        FCITX_ASSERT(extractorCalls == 1); // only curCode needed!

        hist.setUseOnlyUnigram(false);
        hist.forget("你好");
        FCITX_ASSERT(std::bit_cast<uint32_t>(hist.scoreWithCode(
                         &prevNode, &curNode, countingExtractor)) ==
                     std::bit_cast<uint32_t>(hist.unknownPenalty()));
        hist.clear();
        extractorCalls = 0;
        FCITX_ASSERT(std::bit_cast<uint32_t>(hist.scoreWithCode(
                         &prevNode, &curNode, countingExtractor)) ==
                     std::bit_cast<uint32_t>(hist.unknownPenalty()));
        FCITX_ASSERT(extractorCalls == 0);
    }

    // 9. P0-1: UserLanguageModel::score -1e-3F 0-ULP equivalence & <unk>
    //    empty-history upward blending preservation.
    {
        auto refBlend = [](float lmScore, float userScore, float weight) {
            const float log10Val = std::log(10);
            const float wa = std::log10(1 - weight);
            const float wb = std::log10(weight);
            auto log1p10 = [log10Val](float x) -> float {
                return x < -20.0F ? 0.0F
                                  : static_cast<float>(
                                        std::log1p(std::pow(10, x)) / log10Val);
            };
            const float a = lmScore + wa;
            const float b = userScore + wb;
            const float s =
                a > b ? (a + log1p10(b - a)) : (b + log1p10(a - b));
            return std::max(lmScore, s);
        };

        auto *ulm = ime.model();
        ulm->history().clear();
        const float w = ulm->historyWeight();
        FCITX_ASSERT(w > 0.0F && w < 1.0F);

        // 9a. In-vocab word ("你好") with empty history: userScore (~ -7.78) <= score - 1e-3F,
        //     must equal refBlend to 0 ULP.
        libime::WordNode knownWord("你好", ulm->index("你好"));
        FCITX_ASSERT(knownWord.idx() != ulm->unknown());
        libime::State outKnown, outKnownBase;
        const float gotKnown = ulm->score(ulm->beginState(), knownWord, outKnown);
        const float baseLmKnown = ulm->libime::LanguageModel::score(
            ulm->beginState(), knownWord, outKnownBase);
        const float expKnown =
            refBlend(baseLmKnown, ulm->history().unknownPenalty(), w);
        FCITX_ASSERT(std::bit_cast<uint32_t>(gotKnown) ==
                     std::bit_cast<uint32_t>(expKnown));

        // 9b. <unk> OOV word ("罕见未登录词") when base LM score is below HistoryBigram
        //     unknownPenalty() (as in production zh_CN.lm: -14.6F < -7.78F) ->
        //     empty HistoryBigram MUST still blend upward to 0 ULP!
        const float savedPenalty = ulm->history().unknownPenalty();
        libime::WordNode unkWord("罕见未登录词", ulm->index("罕见未登录词"));
        FCITX_ASSERT(unkWord.idx() == ulm->unknown());
        libime::State outUnk, outUnkBase;
        const float baseLmUnk = ulm->libime::LanguageModel::score(
            ulm->nullState(), unkWord, outUnkBase);
        ulm->history().setUnknownPenalty(baseLmUnk + 5.0F);
        const float gotUnk = ulm->score(ulm->nullState(), unkWord, outUnk);
        const float expUnk =
            refBlend(baseLmUnk, ulm->history().unknownPenalty(), w);
        FCITX_ASSERT(gotUnk > baseLmUnk);
        FCITX_ASSERT(std::bit_cast<uint32_t>(gotUnk) ==
                     std::bit_cast<uint32_t>(expUnk));

        // 9c. Equal / near-equal boundary (|userScore - score| < 1e-3F) by setting
        //     history unknownPenalty() == baseLmKnown: must take full sum_log_prob
        //     branch and match refBlend to 0 ULP!
        ulm->history().setUnknownPenalty(baseLmKnown);
        const float gotTie = ulm->score(ulm->beginState(), knownWord, outKnown);
        const float expTie = refBlend(baseLmKnown, baseLmKnown, w);
        FCITX_ASSERT(std::bit_cast<uint32_t>(gotTie) ==
                     std::bit_cast<uint32_t>(expTie));

        // weight == 0.0F fast return
        ulm->setHistoryWeight(0.0F);
        const float gotZeroW =
            ulm->score(ulm->beginState(), knownWord, outKnown);
        FCITX_ASSERT(std::bit_cast<uint32_t>(gotZeroW) ==
                     std::bit_cast<uint32_t>(baseLmKnown));
        ulm->setHistoryWeight(w);
        ulm->history().setUnknownPenalty(savedPenalty);
    }

    // 10. P0-2: Decoder::decodeExtraNBest & PinyinContext::decodeExtraNBest
    //     read-only invariance + exact equivalence with fresh nbest=12 decode +
    //     guardrails (empty / selected / shuangpin / <= sentenceSize() / keyCosts).
    {
        ime.setNBest(2);
        libime::PinyinContext mainCtx(&ime);
        FCITX_ASSERT(mainCtx.decodeExtraNBest(8).empty()); // empty guard

        mainCtx.type("nihaoshijie");
        const auto beforeSnap = snapshotCandidates(mainCtx);
        FCITX_ASSERT(mainCtx.decodeExtraNBest(0).empty()); // nbest==0 guard

        // nbest <= lattice_.sentenceSize() fast copy
        const auto smallExtra = mainCtx.decodeExtraNBest(1);
        FCITX_ASSERT(smallExtra.size() == 1);

        // nbest = 12 read-only A* extraction vs fresh PinyinIME(nbest=12)
        const auto extra12 = mainCtx.decodeExtraNBest(12);
        FCITX_ASSERT(!extra12.empty());
        std::vector<std::pair<std::string, float>> extra12Snap;
        extra12Snap.reserve(extra12.size());
        for (const auto &sr : extra12) {
            extra12Snap.emplace_back(sr.toString(), sr.score());
        }
        // Main context candidates must be 100% unchanged after decodeExtraNBest!
        assertSnapshotsIdentical(beforeSnap, snapshotCandidates(mainCtx));

        // Selected guard -> returns {} (test while mainCtx is still populated)
        mainCtx.select(0);
        if (mainCtx.selected()) {
            FCITX_ASSERT(mainCtx.decodeExtraNBest(8).empty());
        }

        ime.setNBest(12);
        libime::PinyinContext auxCtx(&ime);
        auxCtx.type("nihaoshijie");
        const auto aux12 = auxCtx.decodeExtraNBest(12);
        std::vector<std::pair<std::string, float>> aux12Snap;
        aux12Snap.reserve(aux12.size());
        for (const auto &sr : aux12) {
            aux12Snap.emplace_back(sr.toString(), sr.score());
        }
        ime.setNBest(2);
        FCITX_ASSERT(extra12Snap.size() == aux12Snap.size());
        for (size_t i = 0; i < extra12Snap.size(); ++i) {
            FCITX_ASSERT(extra12Snap[i].first == aux12Snap[i].first);
            FCITX_ASSERT(std::fabs(extra12Snap[i].second -
                                   aux12Snap[i].second) <= 1e-5F);
        }

        // Shuangpin guard -> returns {}
        libime::PinyinContext spCtx(&ime);
        spCtx.setUseShuangpin(true);
        spCtx.type("9439");
        FCITX_ASSERT(spCtx.decodeExtraNBest(8).empty());
    }

    // 11. P0-3 & P1-1 & P2-1: Lazy candidateSet()/candidatesToCursorSet(),
    //     cross-sentence LRU retention + optionChanged on EMPTY context
    //     (reproducing the #355/#357 fuzzy toggle trap), setUseShuangpin,
    //     addWord(UserDict), and adjacent-homophone keyCostAdjustment parity.
    {
        // 11a. optionChanged while context is EMPTY must clear cross-sentence LRU!
        const auto savedFlags = ime.fuzzyFlags();
        ime.setFuzzyFlags({libime::PinyinFuzzyFlag::Inner,
                           libime::PinyinFuzzyFlag::PartialFinal,
                           libime::PinyinFuzzyFlag::VE_UE});
        libime::PinyinContext lruCtx(&ime);
        lruCtx.setCacheSize(512);
        lruCtx.type("nihao");
        // Verify lazy candidateSet() & candidatesToCursorSet() when cursor is at end.
        FCITX_ASSERT(!lruCtx.candidateSet().empty());
        FCITX_ASSERT(lruCtx.candidatesToCursorSet() == lruCtx.candidateSet());

        // Clear to empty BEFORE toggling L_N / IN_ING fuzzy flags!
        lruCtx.clear();
        FCITX_ASSERT(lruCtx.empty());
        ime.dict()->addWord(libime::PinyinDictionary::SystemDict, "li'hao",
                            "礼好", -0.4F);
        lruCtx.type("nihao");
        lruCtx.clear();
        FCITX_ASSERT(lruCtx.empty());

        // Now toggle L_N while lruCtx is EMPTY -> must invalidate matchState_ LRU!
        ime.setFuzzyFlags({libime::PinyinFuzzyFlag::Inner,
                           libime::PinyinFuzzyFlag::PartialFinal,
                           libime::PinyinFuzzyFlag::VE_UE,
                           libime::PinyinFuzzyFlag::L_N});
        lruCtx.type("nihao");
        {
            libime::PinyinContext coldFuzzy(&ime);
            coldFuzzy.type("nihao");
            assertSnapshotsIdentical(snapshotCandidates(coldFuzzy),
                                     snapshotCandidates(lruCtx));
            FCITX_ASSERT(lruCtx.candidateSet().contains("礼好"));
        }

        // 11b. setUseShuangpin toggle while empty must clear LRU.
        lruCtx.clear();
        lruCtx.setUseShuangpin(true);
        lruCtx.type("94");
        {
            libime::PinyinContext coldSp(&ime);
            coldSp.setUseShuangpin(true);
            coldSp.type("94");
            assertSnapshotsIdentical(snapshotCandidates(coldSp),
                                     snapshotCandidates(lruCtx));
        }
        lruCtx.clear();
        lruCtx.setUseShuangpin(false);
        lruCtx.type("nihao");
        {
            libime::PinyinContext coldFull(&ime);
            coldFull.type("nihao");
            assertSnapshotsIdentical(snapshotCandidates(coldFull),
                                     snapshotCandidates(lruCtx));
        }

        // 11c. addWord(UserDict) while empty must clear LRU across sentences.
        lruCtx.clear();
        ime.dict()->addWord(libime::PinyinDictionary::UserDict, "ni'hao",
                            "自定义你好", -0.05F);
        lruCtx.type("nihao");
        {
            libime::PinyinContext coldUser(&ime);
            coldUser.type("nihao");
            assertSnapshotsIdentical(snapshotCandidates(coldUser),
                                     snapshotCandidates(lruCtx));
            FCITX_ASSERT(lruCtx.candidateSet().contains("自定义你好"));
        }
        FCITX_ASSERT(ime.dict()->removeWord(libime::PinyinDictionary::UserDict,
                                            "ni'hao", "自定义你好"));
        ime.setFuzzyFlags(savedFlags);

        // 11d. P2-1: KeyCosts + adjacent homophones (both cached PinyinContext
        //      and uncached helper == nullptr matchPrefix) must match 100%.
        ime.dict()->addWord(libime::PinyinDictionary::SystemDict, "ni'hao",
                            "拟好甲", -1.1F);
        ime.dict()->addWord(libime::PinyinDictionary::SystemDict, "ni'hao",
                            "拟好乙", -1.2F);
        libime::PinyinMatchState::KeyCosts costs(5);
        for (auto &row : costs) {
            row.fill(-1.5F);
        }
        // User typed "bihao" where 'b' had high touch likelihood for 'n'!
        costs[0]['b' - 'a'] = 0.0F;
        costs[0]['n' - 'a'] = -0.08F;
        costs[1]['i' - 'a'] = 0.0F;
        costs[2]['h' - 'a'] = 0.0F;
        costs[3]['a' - 'a'] = 0.0F;
        costs[4]['o' - 'a'] = 0.0F;

        libime::PinyinContext kcWarm(&ime);
        kcWarm.setKeyCosts(costs);
        FCITX_ASSERT(kcWarm.matchKeyCosts() == costs);
        FCITX_ASSERT(kcWarm.matchKeyCostOffset() == 0);
        kcWarm.type("bihao");
        const auto snap1 = snapshotCandidates(kcWarm);
        kcWarm.clear();
        kcWarm.setKeyCosts(costs);
        kcWarm.type("bihao"); // hits retained cross-sentence matchCache!
        assertSnapshotsIdentical(snap1, snapshotCandidates(kcWarm));
    }

    return 0;
}
