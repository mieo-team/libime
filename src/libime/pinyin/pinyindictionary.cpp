/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "pinyindictionary.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <ios>
#include <istream>
#include <iterator>
#include <list>
#include <memory>
#include <optional>
#include <ostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>
#include <boost/container_hash/hash.hpp>
#include <fcitx-utils/macros.h>
#include <fcitx-utils/signals.h>
#include <fcitx-utils/stringutils.h>
#include "libime/core/datrie.h"
#include "libime/core/dictionary.h"
#include "libime/core/languagemodel.h"
#include "libime/core/lattice.h"
#include "libime/core/lrucache.h"
#include "libime/core/segmentgraph.h"
#include "libime/core/triedictionary.h"
#include "libime/core/utils.h"
#include "libime/core/utils_p.h"
#include "libime/core/zstdfilter.h"
#include "libime/pinyin/pinyinmatchstate.h"
#include "constants.h"
#include "pinyindecoder_p.h"
#include "pinyinencoder.h"
#include "pinyinmatchstate_p.h"
#include "shuangpinprofile.h"

namespace libime {

namespace {
const float fuzzyCost = std::log10(0.5F);
const size_t minimumLongWordLength = 3;
const float invalidPinyinCost = -100.0F;
const char pinyinHanziSep = '!';

constexpr uint32_t pinyinBinaryFormatMagic = 0x000fc613;
constexpr uint32_t pinyinBinaryFormatVersion = 0x2;

struct PinyinSegmentGraphPathHasher {
    PinyinSegmentGraphPathHasher(const SegmentGraph &graph) : graph_(graph) {}

    struct LookupKey {
        const SegmentGraphPath &path;
        bool partialFinalLast = false;
        bool matchLongWord = false;
    };

    // Generate a "|" separated raw pinyin string from given path, skip all
    // separator. Appends '$' when partialFinalLast is true (and '+' when
    // matchLongWordEnabled differs across apostrophe-separated paths) so
    // end-of-input edges are cached without colliding with mid-input paths.
    std::string pathToPinyins(const SegmentGraphPath &path,
                              bool partialFinalLast = false,
                              bool matchLongWord = false) const {
        std::string result;
        result.reserve(path.size() + path.back()->index() -
                       path.front()->index() + (partialFinalLast ? 2 : 1) +
                       (matchLongWord ? 1 : 0));
        const auto &data = graph_.data();
        auto iter = path.begin();
        while (iter + 1 < path.end()) {
            auto begin = (*iter)->index();
            auto end = (*std::next(iter))->index();
            iter++;
            if (data[begin] == '\'') {
                continue;
            }
            while (begin < end) {
                result.push_back(data[begin]);
                begin++;
            }
            result.push_back('|');
        }
        if (partialFinalLast) {
            result.push_back('$');
        }
        if (matchLongWord) {
            result.push_back('+');
        }
        return result;
    }

    // Generate hash for path but avoid allocate the string.
    size_t operator()(const LookupKey &key) const {
        const auto &path = key.path;
        if (path.size() <= 1) {
            return 0;
        }
        boost::hash<char> hasher;

        size_t seed = 0;
        const auto &data = graph_.data();
        auto iter = path.begin();
        while (iter + 1 < path.end()) {
            auto begin = (*iter)->index();
            auto end = (*std::next(iter))->index();
            iter++;
            if (data[begin] == '\'') {
                continue;
            }
            while (begin < end) {
                boost::hash_combine(seed, hasher(data[begin]));
                begin++;
            }
            boost::hash_combine(seed, hasher('|'));
        }
        if (key.partialFinalLast) {
            boost::hash_combine(seed, hasher('$'));
        }
        if (key.matchLongWord) {
            boost::hash_combine(seed, hasher('+'));
        }
        return seed;
    }

    size_t operator()(const SegmentGraphPath &path) const {
        return (*this)(LookupKey{path, false, false});
    }

    // Check equality of pinyin string and the path. The string s should be
    // equal to pathToPinyins(path, partialFinalLast, matchLongWord), but this
    // function just try to avoid allocate a string for comparison.
    bool operator()(const LookupKey &key, const std::string &s) const {
        const auto &path = key.path;
        if (path.size() <= 1) {
            return false;
        }
        auto is = s.begin();
        const auto &data = graph_.data();
        auto iter = path.begin();
        while (iter + 1 < path.end() && is != s.end()) {
            auto begin = (*iter)->index();
            auto end = (*std::next(iter))->index();
            iter++;
            if (data[begin] == '\'') {
                continue;
            }
            while (begin < end && is != s.end()) {
                if (*is != data[begin]) {
                    return false;
                }
                is++;
                begin++;
            }
            if (begin != end) {
                return false;
            }

            if (is == s.end() || *is != '|') {
                return false;
            }
            is++;
        }
        while (iter + 1 < path.end() && data[(*iter)->index()] == '\'') {
            iter++;
        }
        if (iter + 1 != path.end()) {
            return false;
        }
        if (key.partialFinalLast) {
            if (is == s.end() || *is != '$') {
                return false;
            }
            is++;
        }
        if (key.matchLongWord) {
            if (is == s.end() || *is != '+') {
                return false;
            }
            is++;
        }
        return is == s.end();
    }

    bool operator()(const SegmentGraphPath &path, const std::string &s) const {
        return (*this)(LookupKey{path, false, false}, s);
    }

private:
    const SegmentGraph &graph_;
};

struct SegmentGraphNodeGreater {
    bool operator()(const SegmentGraphNode *lhs,
                    const SegmentGraphNode *rhs) const {
        return lhs->index() > rhs->index();
    }
};

// Check if the prev not is a pinyin. Separator always contrains in its own
// segment.
const SegmentGraphNode *prevIsSeparator(const SegmentGraph &graph,
                                        const SegmentGraphNode &node) {
    if (node.prevSize() == 1) {
        const auto range = node.prevs();
        const auto &prev = range.front();
        auto pinyin = graph.segment(prev, node);
        if (pinyin.starts_with("\'")) {
            return &prev;
        }
    }
    return nullptr;
}

inline void searchOneStep(
    std::list<std::pair<const PinyinTrie *, PinyinTrie::position_type>> &nodes,
    char current) {
    std::list<std::pair<const PinyinTrie *, PinyinTrie::position_type>>
        extraNodes;
    auto iter = nodes.begin();
    while (iter != nodes.end()) {
        if (current != 0) {
            const auto resultRaw =
                iter->first->traverseRaw(&current, 1, iter->second);

            if (PinyinTrie::isNoPathRaw(resultRaw)) {
                nodes.erase(iter++);
            } else {
                iter++;
            }
        } else {
            bool changed = false;
            for (char test = PinyinEncoder::firstFinal;
                 test <= PinyinEncoder::lastFinal; test++) {
                decltype(extraNodes)::value_type p = *iter;
                const auto resultRaw = p.first->traverseRaw(&test, 1, p.second);
                if (!PinyinTrie::isNoPathRaw(resultRaw)) {
                    extraNodes.push_back(p);
                    changed = true;
                }
            }
            if (changed) {
                *iter = extraNodes.back();
                extraNodes.pop_back();
                iter++;
            } else {
                nodes.erase(iter++);
            }
        }
    }
    nodes.splice(nodes.end(), std::move(extraNodes));
}

size_t fuzzyFactor(PinyinFuzzyFlags flags,
                   size_t southernFactor = PINYIN_SOUTHERN_FUZZY_FACTOR) {
    size_t factor = 0;
    if (flags.test(PinyinFuzzyFlag::Correction)) {
        flags = flags.unset(PinyinFuzzyFlag::Correction);
        factor += PINYIN_CORRECTION_FUZZY_FACTOR;
    }
    if (flags.test(PinyinFuzzyFlag::AdvancedTypo)) {
        flags = flags.unset(PinyinFuzzyFlag::AdvancedTypo);
        factor += PINYIN_ADVACNED_TYPO_FUZZY_FACTOR;
    }
    if (flags.test(PinyinFuzzyFlag::EditTypo)) {
        flags = flags.unset(PinyinFuzzyFlag::EditTypo);
        factor += PINYIN_EDIT_TYPO_FUZZY_FACTOR;
    }
    if (flags.test(PinyinFuzzyFlag::Transpose)) {
        flags = flags.unset(PinyinFuzzyFlag::Transpose);
        factor += PINYIN_TRANSPOSE_FUZZY_FACTOR;
    }
    for (auto flat : {PinyinFuzzyFlag::Z_ZH, PinyinFuzzyFlag::C_CH,
                      PinyinFuzzyFlag::S_SH}) {
        if (flags.test(flat)) {
            flags = flags.unset(flat);
            factor += PINYIN_FLAT_FUZZY_FACTOR;
        }
    }
    for (auto south : {PinyinFuzzyFlag::L_N, PinyinFuzzyFlag::F_H,
                       PinyinFuzzyFlag::L_R}) {
        if (flags.test(south)) {
            flags = flags.unset(south);
            factor += southernFactor;
        }
    }
    if (flags != 0) {
        factor += 1;
    }
    return factor;
}

bool isTypingError(PinyinFuzzyFlags flags) {
    return flags.testAny(PinyinFuzzyFlags{
        PinyinFuzzyFlag::Correction,
        PinyinFuzzyFlag::EditTypo,
        PinyinFuzzyFlag::Transpose,
        PinyinFuzzyFlag::AdvancedTypo,
    });
}

PinyinDictionary::TrieType loadTextImpl(std::istream &in) {
    PinyinDictionary::TrieType trie;

    size_t lineNo = 0;
    std::string lineBuf;
    while (!in.eof()) {
        if (!std::getline(in, lineBuf)) {
            break;
        }
        lineNo++;

        std::string_view line = lineBuf;
        std::vector<std::string> tokens;
        while (!line.empty()) {
            std::string token;
            auto consumed = fcitx::stringutils::consumeMaybeEscapedValue(
                line, FCITX_WHITESPACE, &token);
            if (!consumed.empty()) {
                tokens.push_back(std::string(token));
            }
        }
        if (tokens.size() == 3 || tokens.size() == 2) {
            const std::string &hanzi = tokens[0];
            std::string_view pinyin = tokens[1];

            try {
                float prob = 0.0F;
                if (tokens.size() == 3) {
                    prob = std::stof(tokens[2]);
                }
                auto result = PinyinEncoder::encodeFullPinyinWithFlags(
                    pinyin, PinyinFuzzyFlag::VE_UE);
                result.push_back(pinyinHanziSep);
                result.insert(result.end(), hanzi.begin(), hanzi.end());
                trie.set(result.data(), result.size(), prob);
            } catch (const std::invalid_argument &e) {
                LIBIME_ERROR()
                    << "Skipped line " << lineNo << ", exception: " << e.what();
            } catch (const std::out_of_range &e) {
                LIBIME_ERROR()
                    << "Skipped line " << lineNo << ", exception: " << e.what();
            }
        }
    }
    return trie;
}

PinyinDictionary::TrieType loadBinaryImpl(std::istream &in) {
    PinyinDictionary::TrieType trie;
    uint32_t magic = 0;
    uint32_t version = 0;
    throw_if_io_fail(unmarshall(in, magic));
    if (magic != pinyinBinaryFormatMagic) {
        throw std::invalid_argument("Invalid pinyin magic.");
    }
    throw_if_io_fail(unmarshall(in, version));
    switch (version) {
    case 0x1:
        trie.load(in);
        break;
    case pinyinBinaryFormatVersion:
        readZSTDCompressed(
            in, [&trie](std::istream &compressIn) { trie.load(compressIn); });
        break;
    default:
        throw std::invalid_argument("Invalid pinyin version.");
        break;
    }
    return trie;
}

bool isVowel(char ch) {
    return ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u' ||
           ch == 'v';
}

bool isPureVowelFreeAbbr(std::string_view data) {
    size_t letters = 0;
    for (char ch : data) {
        if (ch == '\'') {
            continue;
        }
        if (ch < 'a' || ch > 'z' || isVowel(ch)) {
            return false;
        }
        letters++;
    }
    return letters >= 2;
}

} // namespace

class PinyinMatchContext {
public:
    explicit PinyinMatchContext(
        const SegmentGraph &graph, const GraphMatchCallback &callback,
        const std::unordered_set<const SegmentGraphNode *> &ignore,
        PinyinMatchState *matchState)
        : graph_(graph), hasher_(graph), callback_(callback), ignore_(ignore),
          matchedPathsMap_(&matchState->d_func()->matchedPaths_),
          nodeCacheMap_(&matchState->d_func()->nodeCacheMap_),
          matchCacheMap_(&matchState->d_func()->matchCacheMap_),
          flags_(matchState->fuzzyFlags()),
          spProfile_(matchState->shuangpinProfile()),
          correctionProfile_(matchState->correctionProfile()),
          partialLongWordLimit_(matchState->partialLongWordLimit()),
          keyCosts_(&matchState->keyCosts()),
          keyCostOffset_(matchState->keyCostOffset()),
          cacheSize_(matchState->cacheSize()),
          hasKeyCosts_(keyCosts_ && !keyCosts_->empty()),
          pureVowelFreeAbbr_(!spProfile_ && hasKeyCosts_ &&
                             isPureVowelFreeAbbr(graph_.data())) {}

    explicit PinyinMatchContext(
        const SegmentGraph &graph, const GraphMatchCallback &callback,
        const std::unordered_set<const SegmentGraphNode *> &ignore,
        NodeToMatchedPinyinPathsMap &matchedPaths)
        : graph_(graph), hasher_(graph), callback_(callback), ignore_(ignore),
          matchedPathsMap_(&matchedPaths) {}

    PinyinMatchContext(const PinyinMatchContext &) = delete;

    const SegmentGraph &graph_;
    PinyinSegmentGraphPathHasher hasher_;

    const GraphMatchCallback &callback_;
    const std::unordered_set<const SegmentGraphNode *> &ignore_;
    NodeToMatchedPinyinPathsMap *matchedPathsMap_;
    PinyinTrieNodeCache *nodeCacheMap_ = nullptr;
    PinyinMatchResultCache *matchCacheMap_ = nullptr;
    PinyinFuzzyFlags flags_{PinyinFuzzyFlag::None};
    std::shared_ptr<const ShuangpinProfile> spProfile_;
    std::shared_ptr<const PinyinCorrectionProfile> correctionProfile_;
    size_t partialLongWordLimit_ = 0;
    const PinyinMatchState::KeyCosts *keyCosts_ = nullptr;
    size_t keyCostOffset_ = 0;
    size_t cacheSize_ = PinyinMatchStatePrivate::DefaultCacheSize;
    bool hasKeyCosts_ = false;
    bool pureVowelFreeAbbr_ = false;
};

namespace {

// zc fork: the last segment when mid-input PartialFinal is weighed higher (see findMatchesBetween).
bool hasInnerPartialFinal(const PinyinMatchContext &context) {
    return context.flags_.test(PinyinFuzzyFlag::PartialFinal) &&
           (!context.spProfile_ || context.spProfile_->isT9());
}

bool isPartialFinalLast(const PinyinMatchContext &context,
                        const SegmentGraphNode &node) {
    return hasInnerPartialFinal(context) && &node == &context.graph_.end();
}

} // namespace

// A correction syllable is charged a flat 10 fuzzies. When the caller knows where each key
// was touched, charge the touch log-likelihood ratio log10 P(touch|intended) - log10 P(touch|typed)
// plus a PINYIN_KEY_CORRECTION_FUZZY_FACTOR slip prior instead. Applied after the string-keyed
// caches, since the same syllable string at another position has different touches.
float keyCostAdjustment(const SegmentGraph &graph, const SegmentGraphPath &path,
                        std::string_view encodedPinyin,
                        uint64_t keyCorrectionMask,
                        const PinyinMatchState::KeyCosts &costs, size_t offset,
                        bool pureVowelFreeAbbr) {
    float adjust = 0;
    size_t syl = 0;
    for (size_t k = 0; k + 1 < path.size() && (syl * 2) + 1 < encodedPinyin.size(); k++) {
        auto typed = graph.segment(*path[k], *path[k + 1]);
        if (typed.starts_with('\'')) {
            continue;
        }
        const size_t curSyl = syl++;
        // zc fork: only adjust syllables that actually paid PINYIN_CORRECTION_FUZZY_FACTOR
        // (10 fuzzies) via PinyinFuzzyFlag::Correction, never other fuzzy syllables
        // (F_H/L_N/L_R/V_U) in the same word.
        if (curSyl >= 64 || (keyCorrectionMask & (uint64_t{1} << curSyl)) == 0) {
            continue;
        }
        const auto intended = PinyinEncoder::initialFinalToPinyinStringView(
            static_cast<PinyinInitial>(encodedPinyin[curSyl * 2]),
            static_cast<PinyinFinal>(encodedPinyin[(curSyl * 2) + 1]));
        if (typed.size() != intended.size()) {
            continue;
        }
        size_t diff = typed.size(), count = 0;
        for (size_t i = 0; i < typed.size(); i++) {
            if (typed[i] != intended[i]) {
                diff = i;
                count++;
            }
        }
        const size_t pos = offset + path[k]->index() + diff;
        const char want = diff < intended.size() ? intended[diff] : 0;
        if (count == 1 && pos < costs.size() && want >= 'a' && want <= 'z') {
            const float touchCost = costs[pos][want - 'a'];
            if (!std::isfinite(touchCost)) {
                continue;
            }
            // zc fork: on vowel-free pure abbreviations (len >= 2) in full pinyin,
            // when Correction turns a consonant into a vowel (or collapses a 2-letter
            // pure abbreviation into a CV syllable), only refund the 7-fuzzy penalty
            // if touchCost > -0.15f (finger physically neared/crossed to the vowel key).
            const bool gateAbbrCorrection =
                pureVowelFreeAbbr &&
                ((!isVowel(typed[diff]) && isVowel(want)) || typed.size() == 2);
            if (gateAbbrCorrection && touchCost <= -0.15F) {
                adjust += touchCost;
            } else {
                adjust += touchCost -
                          ((PINYIN_CORRECTION_FUZZY_FACTOR -
                            PINYIN_KEY_CORRECTION_FUZZY_FACTOR) *
                           fuzzyCost);
            }
        }
    }
    return adjust;
}

class PinyinDictionaryPrivate : fcitx::QPtrHolder<PinyinDictionary> {
public:
    PinyinDictionaryPrivate(PinyinDictionary *q)
        : fcitx::QPtrHolder<PinyinDictionary>(q) {}

    void addEmptyMatch(const PinyinMatchContext &context,
                       const SegmentGraphNode &currentNode,
                       MatchedPinyinPaths &currentMatches) const;

    void findMatchesBetween(const PinyinMatchContext &context,
                            const SegmentGraphNode &prevNode,
                            const SegmentGraphNode &currentNode,
                            MatchedPinyinPaths &currentMatches) const;

    bool matchWords(const PinyinMatchContext &context,
                    const MatchedPinyinPaths &newPaths) const;
    bool matchWordsForOnePath(const PinyinMatchContext &context,
                              const MatchedPinyinPath &path) const;

    void matchNode(const PinyinMatchContext &context,
                   const SegmentGraphNode &currentNode) const;

    fcitx::ScopedConnection conn_;
    std::vector<PinyinDictFlags> flags_;
    std::vector<size_t> overrideOrder_;
};

void PinyinDictionaryPrivate::addEmptyMatch(
    const PinyinMatchContext &context, const SegmentGraphNode &currentNode,
    MatchedPinyinPaths &currentMatches) const {
    FCITX_Q();
    const SegmentGraph &graph = context.graph_;
    // Create a new starting point for current node, and put it in matchResult.
    if (&currentNode != &graph.end() &&
        !graph.segment(currentNode.index(), currentNode.index() + 1)
             .starts_with("\'")) {
        SegmentGraphPath vec;
        if (const auto *prev = prevIsSeparator(graph, currentNode)) {
            vec.push_back(prev);
        }

        vec.push_back(&currentNode);
        for (size_t i = 0; i < q->dictSize(); i++) {
            if (flags_[i].test(PinyinDictFlag::FullMatch) &&
                &currentNode != &graph.start()) {
                continue;
            }
            if (flags_[i].test(PinyinDictFlag::Disabled)) {
                continue;
            }
            const auto &trie = *q->trie(i);
            if (trie.empty()) {
                continue;
            }
            currentMatches.emplace_back(&trie, 0, vec, flags_[i]);
            currentMatches.back().triePositions().push_back({0, 0, false, 0});
        }
    }
}

// zc fork: partialFinal, when not 0, is what a syllable matched through PartialFinal
// costs instead of the shared fuzzy (see findMatchesBetween). fullPinyin gates bare-initial
// southern fuzzies to PINYIN_SOUTHERN_BARE_FUZZY_FACTOR (8) while leaving explicit finals
// and nine-key/shuangpin at PINYIN_SOUTHERN_FUZZY_FACTOR (3). singleLetterFullPinyin
// distinguishes standard 1-letter abbreviations (s->sh, z->zh, c->ch, no flat surcharge)
// from explicit 2-letter flat fuzzies (sh->s).
PinyinTriePositions traverseAlongPathOneStepBySyllables(
    const MatchedPinyinPath &path,
    const MatchedPinyinSyllablesWithFuzzyFlags &syls, size_t partialFinal = 0,
    bool fullPinyin = false, bool singleLetterFullPinyin = false) {
    PinyinTriePositions positions;
    const size_t sylIdx = path.size();
    const uint64_t sylBit = sylIdx < 64 ? (uint64_t{1} << sylIdx) : 0ULL;
    for (const auto &pr : path.triePositions()) {
        const uint64_t _pos = pr.pos_;
        const size_t fuzzies = pr.fuzzies_;
        const bool prevCorrection = pr.isCorrection_;
        const uint64_t prevKeyCorrectionMask = pr.keyCorrectionMask_;
        for (const auto &syl : syls) {
            // make a copy
            auto pos = _pos;
            auto initial = static_cast<char>(syl.first);
            const auto resultRaw = path.trie()->traverseRaw(&initial, 1, pos);
            if (PinyinTrie::isNoPathRaw(resultRaw)) {
                continue;
            }
            const auto &finals = syl.second;

            auto updateNext = [fuzzies, prevCorrection, prevKeyCorrectionMask,
                               sylBit, &path, &positions](
                                  PinyinFinal pyFinal, size_t fuzzyFactor,
                                  auto pos, bool stepCorrection,
                                  bool stepKeyCorrection) {
                auto final = static_cast<char>(pyFinal);
                const auto resultRaw = path.trie()->traverseRaw(&final, 1, pos);

                if (!PinyinTrie::isNoPathRaw(resultRaw)) {
                    size_t newFuzzies = fuzzies + fuzzyFactor;
                    positions.push_back(
                        {pos, newFuzzies, prevCorrection || stepCorrection,
                         prevKeyCorrectionMask |
                             (stepKeyCorrection ? sylBit : 0ULL)});
                }
            };
            // zc fork: the initial-only reading can share this initial with a corrected
            // reading of the same letters (sh is also su with h taken for the neighbouring
            // u, then shu through s/sh flat). It was expanded only when it stood alone, so
            // with key correction on, sh, zh and ch typed as abbreviations lost every word
            // starting with them. Expand it next to a corrected reading too. Key correction
            // is full pinyin only; nine-key keeps the old rule (there 74 shares SH with si
            // read flat as shi, and expanding it cost more nine-key words than it gained).
            // Once expanded it reaches every final at initialFactor, so an explicit final
            // in the same group costing that much or more would only walk the same position
            // again, dearer.
            const bool expandsAll =
                !path.flags_.test(PinyinDictFlag::FullMatch) &&
                std::any_of(finals.begin(), finals.end(), [](const auto &final) {
                    return final.first == PinyinFinal::Invalid;
                }) &&
                (finals.size() == 1 ||
                 std::any_of(finals.begin(), finals.end(), [](const auto &final) {
                     return final.second.test(PinyinFuzzyFlag::Correction);
                 }));
            size_t initialFactor = PINYIN_INITIAL_ONLY_FUZZY_FACTOR;
            if (expandsAll) {
                for (const auto &final : finals) {
                    if (final.first == PinyinFinal::Invalid) {
                        auto extra = final.second;
                        if (singleLetterFullPinyin &&
                            (syl.first == PinyinInitial::ZH ||
                             syl.first == PinyinInitial::CH ||
                             syl.first == PinyinInitial::SH)) {
                            extra = extra.unset(PinyinFuzzyFlag::Z_ZH)
                                         .unset(PinyinFuzzyFlag::C_CH)
                                         .unset(PinyinFuzzyFlag::S_SH);
                        }
                        initialFactor += fuzzyFactor(
                            extra, fullPinyin
                                       ? PINYIN_SOUTHERN_BARE_FUZZY_FACTOR
                                       : PINYIN_SOUTHERN_FUZZY_FACTOR);
                        break;
                    }
                }
            }
            for (auto final : finals) {
                if (final.first == PinyinFinal::Invalid) {
                    if (!expandsAll) {
                        continue;
                    }
                    const bool corr = isTypingError(final.second);
                    const bool keyCorr =
                        final.second.test(PinyinFuzzyFlag::Correction);
                    for (char test = PinyinEncoder::firstFinal;
                         test <= PinyinEncoder::lastFinal; test++) {
                        updateNext(static_cast<PinyinFinal>(test),
                                   initialFactor, pos, corr, keyCorr);
                    }
                    continue;
                }
                auto factor = fuzzyFactor(final.second);
                if (partialFinal &&
                    final.second.test(PinyinFuzzyFlag::PartialFinal)) {
                    factor = fuzzyFactor(final.second.unset(
                                 PinyinFuzzyFlag::PartialFinal)) +
                             partialFinal;
                }
                if (expandsAll && factor >= initialFactor) {
                    continue;
                }
                updateNext(final.first, factor, pos,
                           isTypingError(final.second),
                           final.second.test(PinyinFuzzyFlag::Correction));
            }
        }
    }
    return positions;
}

template <typename T>
void matchWordsOnTrie(const PinyinTrie *userDict, const MatchedPinyinPath &path,
                      bool matchLongWord, const T &callback) {
    std::string suffix;
    for (const auto &pr : path.triePositions()) {
        uint64_t pos = pr.pos_;
        const size_t fuzzies = pr.fuzzies_;
        const float extraCost = fuzzies * fuzzyCost;
        // zc fork: track typing-error flags directly rather than guessing from total
        // fuzzies >= 10, which misclassified every 4+ letter abbreviation (4*3 = 12 >= 10)
        // as a correction and caused PinyinContext to drop all 4+ letter abbreviation words
        // outside the top nbest sentences.
        const bool isCorrection = pr.isCorrection_;
        const uint64_t keyCorrectionMask = pr.keyCorrectionMask_;
        if (matchLongWord) {
            path.trie()->foreach(
                [userDict, &path, &callback, &suffix, extraCost, isCorrection,
                 keyCorrectionMask](PinyinTrie::value_type value, size_t len,
                                    uint64_t pos) {
                    path.trie()->suffix(suffix, len + (path.size() * 2), pos);
                    if (size_t separator =
                            suffix.find(pinyinHanziSep, path.size() * 2);
                        separator != std::string::npos) {
                        std::string_view view(suffix);
                        auto encodedPinyin = view.substr(0, separator);
                        auto hanzi = view.substr(separator + 1);
                        const size_t lengthDiff =
                            ((encodedPinyin.size() / 2) - path.size());
                        // Don't match long word for "custom".
                        if (path.trie() == userDict && value < 0 &&
                            lengthDiff > 0) {
                            return true;
                        }
                        float overLengthCost = fuzzyCost * lengthDiff;

                        callback(encodedPinyin, hanzi,
                                 value + extraCost + overLengthCost,
                                 isCorrection, keyCorrectionMask);
                    }
                    return true;
                },
                pos);
        } else {
            const char sep = pinyinHanziSep;
            const auto resultRaw = path.trie()->traverseRaw(&sep, 1, pos);
            if (PinyinTrie::isNoPathRaw(resultRaw)) {
                continue;
            }

            path.trie()->foreach(
                [&path, &callback, &suffix, extraCost, isCorrection,
                 keyCorrectionMask](PinyinTrie::value_type value, size_t len,
                                    uint64_t pos) {
                    path.trie()->suffix(suffix, len + (path.size() * 2) + 1,
                                        pos);
                    std::string_view view(suffix);
                    auto encodedPinyin = view.substr(0, path.size() * 2);
                    auto hanzi = view.substr((path.size() * 2) + 1);
                    callback(encodedPinyin, hanzi, value + extraCost,
                             isCorrection, keyCorrectionMask);
                    return true;
                },
                pos);
        }
    }
}

bool PinyinDictionaryPrivate::matchWordsForOnePath(
    const PinyinMatchContext &context, const MatchedPinyinPath &path) const {
    FCITX_Q();
    bool matched = false;
    assert(path.path_.size() >= 2);
    const SegmentGraphNode &prevNode = *path.path_[path.path_.size() - 2];

    if (path.flags_.test(PinyinDictFlag::FullMatch) &&
        (path.path_.front() != &context.graph_.start() ||
         path.path_.back() != &context.graph_.end())) {
        return false;
    }

    // minimumLongWordLength is to prevent algorithm runs too slow.
    const bool matchLongWordEnabled =
        context.partialLongWordLimit_ &&
        std::max(minimumLongWordLength, context.partialLongWordLimit_) + 1 <=
            path.path_.size() &&
        !path.flags_.test(PinyinDictFlag::FullMatch);

    const bool matchLongWord =
        (path.path_.back() == &context.graph_.end() && matchLongWordEnabled);

    // Higher-priority dictionaries that shadow this one (M2).
    std::vector<const PinyinTrie *> shadowing;
    bool inOrder = false;
    for (size_t idx : overrideOrder_) {
        if (idx >= q->dictSize()) {
            continue;
        }
        const auto *trie = q->trie(idx);
        if (trie == path.trie()) {
            inOrder = true;
            break;
        }
        if (idx < flags_.size() && !flags_[idx].test(PinyinDictFlag::Disabled) &&
            !trie->empty()) {
            shadowing.push_back(trie);
        }
    }
    if (!inOrder) {
        shadowing.clear(); // this dictionary is not in the order: no override
    }
    bool hasLastShadowPinyin = false;
    std::string shadowPrefix;
    std::vector<std::pair<const PinyinTrie *, uint64_t>> activeShadowPos;
    auto isShadowed = [&shadowing, &hasLastShadowPinyin, &shadowPrefix,
                       &activeShadowPos](std::string_view encodedPinyin,
                                         std::string_view hanzi) -> bool {
        if (shadowing.empty()) {
            return false;
        }
        if (!hasLastShadowPinyin ||
            shadowPrefix.size() != encodedPinyin.size() + 1 ||
            std::string_view(shadowPrefix).substr(0, encodedPinyin.size()) !=
                encodedPinyin) {
            hasLastShadowPinyin = true;
            shadowPrefix.assign(encodedPinyin);
            shadowPrefix.push_back(pinyinHanziSep);
            activeShadowPos.clear();
            for (const auto *trie : shadowing) {
                uint64_t pos = 0;
                if (!PinyinTrie::isNoPathRaw(trie->traverseRaw(
                        shadowPrefix.data(), shadowPrefix.size(), pos))) {
                    activeShadowPos.emplace_back(trie, pos);
                }
            }
        }
        for (const auto &[trie, prefixPos] : activeShadowPos) {
            uint64_t pos = prefixPos;
            if (PinyinTrie::isValidRaw(
                    trie->traverseRaw(hanzi.data(), hanzi.size(), pos))) {
                return true;
            }
        }
        return false;
    };
    bool hasLastKeyCostAdj = false;
    uint64_t lastKeyCorrectionMask = 0;
    float lastKeyCostAdj = 0.0F;
    std::string lastEncodedPinyin;
    auto foundOneWord = [&path, &prevNode, &matched, &context,
                         &hasLastKeyCostAdj, &lastKeyCorrectionMask,
                         &lastKeyCostAdj, &lastEncodedPinyin](
                            std::string_view encodedPinyin, WordNode &word,
                            float cost, bool isCorrection,
                            uint64_t keyCorrectionMask) {
        if (keyCorrectionMask != 0 && context.hasKeyCosts_) {
            if (!hasLastKeyCostAdj ||
                lastKeyCorrectionMask != keyCorrectionMask ||
                lastEncodedPinyin != encodedPinyin) {
                hasLastKeyCostAdj = true;
                lastKeyCorrectionMask = keyCorrectionMask;
                lastEncodedPinyin.assign(encodedPinyin);
                lastKeyCostAdj = keyCostAdjustment(
                    context.graph_, path.path_, encodedPinyin,
                    keyCorrectionMask, *context.keyCosts_,
                    context.keyCostOffset_, context.pureVowelFreeAbbr_);
            }
            cost += lastKeyCostAdj;
        }
        context.callback_(path.path_, word, cost,
                          std::make_unique<PinyinLatticeNodePrivate>(
                              encodedPinyin, isCorrection));
        if (path.size() == 1 &&
            path.path_[path.path_.size() - 2] == &prevNode) {
            matched = true;
        }
    };

    if (context.matchCacheMap_) {
        const bool partialFinalLast =
            isPartialFinalLast(context, *path.path_.back());
        auto &matchCache =
            context.matchCacheMap_->try_emplace(path.trie(), context.cacheSize_)
                .first->second;
        const PinyinSegmentGraphPathHasher::LookupKey key{
            path.path_, partialFinalLast, matchLongWordEnabled};
        auto *result = matchCache.find(key, context.hasher_, context.hasher_);
        if (!result) {
            result = matchCache.insert(context.hasher_.pathToPinyins(
                path.path_, partialFinalLast, matchLongWordEnabled));
            result->clear();

            auto &items = *result;
            matchWordsOnTrie(
                q->trie(PinyinDictionary::UserDict), path, matchLongWordEnabled,
                [&items, &isShadowed](std::string_view encodedPinyin,
                                      std::string_view hanzi, float cost,
                                      bool isCorrection,
                                      uint64_t keyCorrectionMask) {
                    if (!isShadowed(encodedPinyin, hanzi)) {
                        items.emplace_back(hanzi, cost, encodedPinyin,
                                           isCorrection, keyCorrectionMask);
                    }
                });
        }
        for (auto &item : *result) {
            if (!matchLongWord &&
                item.encodedPinyin_.size() / 2 > path.size()) {
                continue;
            }
            foundOneWord(item.encodedPinyin_, item.word_, item.value_,
                         item.isCorrection_, item.keyCorrectionMask_);
        }
    } else {
        matchWordsOnTrie(
            q->trie(PinyinDictionary::UserDict), path, matchLongWord,
            [&foundOneWord, &isShadowed](std::string_view encodedPinyin,
                                         std::string_view hanzi, float cost,
                                         bool isCorrection,
                                         uint64_t keyCorrectionMask) {
                if (isShadowed(encodedPinyin, hanzi)) {
                    return;
                }
                WordNode word(hanzi, InvalidWordIndex);
                foundOneWord(encodedPinyin, word, cost, isCorrection,
                             keyCorrectionMask);
            });
    }

    return matched;
}

bool PinyinDictionaryPrivate::matchWords(
    const PinyinMatchContext &context,
    const MatchedPinyinPaths &newPaths) const {
    bool matched = false;
    for (const auto &path : newPaths) {
        matched |= matchWordsForOnePath(context, path);
    }

    return matched;
}

void PinyinDictionaryPrivate::findMatchesBetween(
    const PinyinMatchContext &context, const SegmentGraphNode &prevNode,
    const SegmentGraphNode &currentNode,
    MatchedPinyinPaths &currentMatches) const {
    const SegmentGraph &graph = context.graph_;
    auto &matchedPathsMap = *context.matchedPathsMap_;
    auto pinyin = graph.segment(prevNode, currentNode);
    // If predecessor is a separator, just copy every existing match result
    // over and don't traverse on the trie.
    if (pinyin.starts_with("\'")) {
        const auto &prevMatches = matchedPathsMap[&prevNode];
        for (const auto &match : prevMatches) {
            // copy the path, and append current node.
            auto path = match.path_;
            path.push_back(&currentNode);
            currentMatches.emplace_back(match.result_, std::move(path),
                                        match.flags_);
        }
        // If the last segment is separator, there
        if (&currentNode == &graph.end()) {
            WordNode word("", 0);
            context.callback_({&prevNode, &currentNode}, word, 0, nullptr);
        }
        return;
    }

    const auto syls =
        context.spProfile_
            ? PinyinEncoder::shuangpinToSyllablesWithFuzzyFlags(
                  pinyin, *context.spProfile_, context.flags_)
            : PinyinEncoder::stringToSyllablesWithFuzzyFlags(
                  pinyin, context.correctionProfile_.get(), context.flags_);
    // zc fork: on full pinyin and nine-key, a syllable before the end of the input that is
    // only the start of a final (64426 read as min'gan, 敏感 over 你好) costs as much as a
    // syllable typed as its initial; the last one is still being typed and keeps the shared fuzzy.
    // LookupKey appends '$' when partialFinalLast is true so end-of-input paths use
    // nodeCacheMap_ and matchCacheMap_ without colliding with mid-input paths.
    const bool partialFinalLast = isPartialFinalLast(context, currentNode);
    const size_t partialFinal =
        hasInnerPartialFinal(context) && !partialFinalLast
            ? PINYIN_T9_INNER_PARTIAL_FUZZY_FACTOR
            : 0;
    const bool fullPinyin = !context.spProfile_;
    const bool singleLetterFullPinyin = fullPinyin && pinyin.size() == 1;
    const MatchedPinyinPaths &prevMatchedPaths = matchedPathsMap[&prevNode];
    MatchedPinyinPaths newPaths;
    for (const auto &path : prevMatchedPaths) {
        // Make a copy of path so we can modify based on it.
        auto segmentPath = path.path_;
        segmentPath.push_back(&currentNode);

        // A map from trie (dict) to a lru cache.
        if (context.nodeCacheMap_) {
            auto &nodeCache =
                context.nodeCacheMap_
                    ->try_emplace(path.trie(), context.cacheSize_)
                    .first->second;
            const PinyinSegmentGraphPathHasher::LookupKey key{
                segmentPath, partialFinalLast};
            auto *p = nodeCache.find(key, context.hasher_, context.hasher_);
            std::shared_ptr<MatchedPinyinTrieNodes> result;
            if (!p) {
                result = std::make_shared<MatchedPinyinTrieNodes>(
                    path.trie(), path.size() + 1);
                nodeCache.insert(
                    context.hasher_.pathToPinyins(segmentPath,
                                                  partialFinalLast),
                    result);
                result->triePositions_ = traverseAlongPathOneStepBySyllables(
                    path, syls, partialFinal, fullPinyin,
                    singleLetterFullPinyin);
            } else {
                result = *p;
                assert(result->size_ == path.size() + 1);
            }

            if (!result->triePositions_.empty()) {
                newPaths.emplace_back(result, segmentPath, path.flags_);
            }
        } else {
            // make an empty one
            newPaths.emplace_back(path.trie(), path.size() + 1, segmentPath,
                                  path.flags_);

            newPaths.back().result_->triePositions_ =
                traverseAlongPathOneStepBySyllables(path, syls, partialFinal,
                                                    fullPinyin,
                                                    singleLetterFullPinyin);
            // if there's nothing, pop it.
            if (newPaths.back().triePositions().empty()) {
                newPaths.pop_back();
            }
        }
    }

    if (!context.ignore_.contains(&currentNode)) {
        // after we match current syllable, we first try to match word.
        if (!matchWords(context, newPaths)) {
            // If we failed to match any length 1 word, add a new empty word
            // to make lattice connect together.
            SegmentGraphPath vec;
            vec.reserve(3);
            if (const auto *prevPrev =
                    prevIsSeparator(context.graph_, prevNode)) {
                vec.push_back(prevPrev);
            }
            vec.push_back(&prevNode);
            vec.push_back(&currentNode);
            WordNode word(pinyin, InvalidWordIndex);
            context.callback_(vec, word, invalidPinyinCost, nullptr);
        }
    }

    std::move(newPaths.begin(), newPaths.end(),
              std::back_inserter(currentMatches));
}

void PinyinDictionaryPrivate::matchNode(
    const PinyinMatchContext &context,
    const SegmentGraphNode &currentNode) const {
    auto &matchedPathsMap = *context.matchedPathsMap_;
    // Check if the node has been searched already.
    if (matchedPathsMap.contains(&currentNode)) {
        return;
    }
    auto &currentMatches = matchedPathsMap[&currentNode];
    // To create a new start.
    addEmptyMatch(context, currentNode, currentMatches);

    // Iterate all predecessor and search from them.
    for (const auto &prevNode : currentNode.prevs()) {
        findMatchesBetween(context, prevNode, currentNode, currentMatches);
    }
}

void PinyinDictionary::matchPrefixImpl(
    const SegmentGraph &graph, const GraphMatchCallback &callback,
    const std::unordered_set<const SegmentGraphNode *> &ignore,
    void *helper) const {
    FCITX_D();

    if (helper) {
        auto *matchState = static_cast<PinyinMatchState *>(helper);
        for (size_t i = 0; i < dictSize(); ++i) {
            if (i < d->flags_.size() &&
                d->flags_[i].test(PinyinDictFlag::Disabled)) {
                continue;
            }
            const auto *t = this->trie(i);
            if (!t->empty()) {
                matchState->ensureCachesForTrie(t);
            }
        }
    }

    NodeToMatchedPinyinPathsMap localMatchedPaths;
    PinyinMatchContext context =
        helper ? PinyinMatchContext{graph, callback, ignore,
                                    static_cast<PinyinMatchState *>(helper)}
               : PinyinMatchContext{graph, callback, ignore, localMatchedPaths};

    // A queue to make sure that node with smaller index will be visted first
    // because we want to make sure every predecessor node are visited before
    // visit the current node.
    using SegmentGraphNodeQueue =
        std::priority_queue<const SegmentGraphNode *,
                            std::vector<const SegmentGraphNode *>,
                            SegmentGraphNodeGreater>;
    SegmentGraphNodeQueue q;

    const auto &start = graph.start();
    q.push(&start);

    // The match is done with a bfs.
    // E.g
    // xian is
    // start - xi - an - end
    //       \           /
    //        -- xian ---
    // We start with start, then xi, then an and xian, then end.
    // A node is queued once per incoming edge; expand it only the first time, or the queue grows
    // with the number of paths through the graph (exponential on a dense nine-key graph).
    std::unordered_set<const SegmentGraphNode *> expanded;
    while (!q.empty()) {
        const auto *currentNode = q.top();
        q.pop();
        if (!expanded.insert(currentNode).second) {
            continue;
        }

        // Push successors into the queue.
        for (const auto &node : currentNode->nexts()) {
            q.push(&node);
        }

        d->matchNode(context, *currentNode);
    }
}

void PinyinDictionary::matchWords(const char *data, size_t size,
                                  PinyinMatchCallback callback) const {
    if (!PinyinEncoder::isValidUserPinyin(data, size)) {
        return;
    }

    FCITX_D();
    std::list<std::pair<const PinyinTrie *, PinyinTrie::position_type>> nodes;
    for (size_t i = 0; i < dictSize(); i++) {
        if (d->flags_[i].test(PinyinDictFlag::Disabled)) {
            continue;
        }
        const auto &trie = *this->trie(i);
        if (trie.empty()) {
            continue;
        }
        nodes.emplace_back(&trie, 0);
    }
    for (size_t i = 0; i <= size && !nodes.empty(); i++) {
        char current;
        if (i < size) {
            current = data[i];
        } else {
            current = pinyinHanziSep;
        }
        searchOneStep(nodes, current);
    }

    for (auto &node : nodes) {
        node.first->foreach(
            [&node, &callback, size](PinyinTrie::value_type value, size_t len,
                                     uint64_t pos) {
                std::string s;
                node.first->suffix(s, len + size + 1, pos);

                auto view = std::string_view(s);
                return callback(view.substr(0, size), view.substr(size + 1),
                                value);
            },
            node.second);
    }
}

void PinyinDictionary::matchWordsPrefix(const char *data, size_t size,
                                        PinyinMatchCallback callback) const {
    if (!PinyinEncoder::isValidUserPinyin(data, size)) {
        return;
    }

    FCITX_D();
    std::list<std::pair<const PinyinTrie *, PinyinTrie::position_type>> nodes;
    for (size_t i = 0; i < dictSize(); i++) {
        if (d->flags_[i].test(PinyinDictFlag::Disabled)) {
            continue;
        }
        const auto &trie = *this->trie(i);
        if (trie.empty()) {
            continue;
        }
        nodes.emplace_back(&trie, 0);
    }
    for (size_t i = 0; i < size && !nodes.empty(); i++) {
        searchOneStep(nodes, data[i]);
    }

    for (auto &node : nodes) {
        node.first->foreach(
            [&node, &callback, size](PinyinTrie::value_type value, size_t len,
                                     uint64_t pos) {
                std::string s;
                node.first->suffix(s, len + size, pos);

                std::string_view view(s);
                if (auto sep = view.find(pinyinHanziSep, size);
                    sep != std::string::npos) {
                    return callback(view.substr(0, sep), view.substr(sep + 1),
                                    value);
                }
                return true;
            },
            node.second);
    }
}

PinyinDictionary::PinyinDictionary()
    : d_ptr(std::make_unique<PinyinDictionaryPrivate>(this)) {
    FCITX_D();
    d->conn_ = connect<TrieDictionary::dictSizeChanged>([this](size_t size) {
        FCITX_D();
        d->flags_.resize(size);
    });
    d->flags_.resize(dictSize());
}

PinyinDictionary::~PinyinDictionary() {}

void PinyinDictionary::load(size_t idx, const char *filename,
                            PinyinDictFormat format) {
    std::ifstream in(filename, std::ios::in | std::ios::binary);
    throw_if_io_fail(in);
    load(idx, in, format);
}

void PinyinDictionary::load(size_t idx, std::istream &in,
                            PinyinDictFormat format) {
    setTrie(idx, load(in, format));
}

PinyinDictionary::TrieType PinyinDictionary::load(std::istream &in,
                                                  PinyinDictFormat format) {
    switch (format) {
    case PinyinDictFormat::Text:
        return loadTextImpl(in);
    case PinyinDictFormat::Binary:
        return loadBinaryImpl(in);
    default:
        throw std::invalid_argument("invalid format type");
    }
}

void PinyinDictionary::loadText(size_t idx, std::istream &in) {
    *mutableTrie(idx) = loadTextImpl(in);
}

void PinyinDictionary::loadBinary(size_t idx, std::istream &in) {
    *mutableTrie(idx) = loadBinaryImpl(in);
}

void PinyinDictionary::save(size_t idx, const char *filename,
                            PinyinDictFormat format) {
    std::ofstream fout(filename, std::ios::out | std::ios::binary);
    throw_if_io_fail(fout);
    save(idx, fout, format);
}

void PinyinDictionary::save(size_t idx, std::ostream &out,
                            PinyinDictFormat format) {
    switch (format) {
    case PinyinDictFormat::Text:
        saveText(idx, out);
        break;
    case PinyinDictFormat::Binary: {
        throw_if_io_fail(marshall(out, pinyinBinaryFormatMagic));
        throw_if_io_fail(marshall(out, pinyinBinaryFormatVersion));

        writeZSTDCompressed(out, [this, idx](std::ostream &compressOut) {
            mutableTrie(idx)->save(compressOut);
        });
    } break;
    default:
        throw std::invalid_argument("invalid format type");
    }
}

void PinyinDictionary::saveText(size_t idx, std::ostream &out) {
    std::string buf;
    std::ios state(nullptr);
    state.copyfmt(out);
    const auto &trie = *this->trie(idx);
    trie.foreach([&trie, &buf, &out](float value, size_t _len,
                                     PinyinTrie::position_type pos) {
        trie.suffix(buf, _len, pos);
        auto sep = buf.find(pinyinHanziSep);
        if (sep == std::string::npos) {
            return true;
        }
        auto fullPinyin = PinyinEncoder::decodeFullPinyin(buf.data(), sep);
        std::string_view ref(buf);
        out << fcitx::stringutils::escapeForValue(ref.substr(sep + 1)) << " "
            << fullPinyin << " " << std::setprecision(16) << value << '\n';
        return true;
    });
    out.copyfmt(state);
}

void PinyinDictionary::addWord(size_t idx, std::string_view fullPinyin,
                               std::string_view hanzi, float cost) {
    auto result = PinyinEncoder::encodeFullPinyinWithFlags(
        fullPinyin, PinyinFuzzyFlag::VE_UE);
    result.push_back(pinyinHanziSep);
    result.insert(result.end(), hanzi.begin(), hanzi.end());
    TrieDictionary::addWord(idx, std::string_view(result.data(), result.size()),
                            cost);
}

std::optional<float>
PinyinDictionary::lookupWord(size_t idx, std::string_view fullPinyin,
                             std::string_view hanzi) const {
    auto result = PinyinEncoder::encodeFullPinyinWithFlags(
        fullPinyin, PinyinFuzzyFlag::VE_UE);
    result.push_back(pinyinHanziSep);
    result.insert(result.end(), hanzi.begin(), hanzi.end());
    // The raw search returns the stored bits as int32; converting that numerically gave every
    // non-zero cost back as garbage. Use the typed search.
    auto value = trie(idx)->exactMatchSearch(result.data(), result.size());
    if (PinyinTrie::isValid(value)) {
        return value;
    }
    return std::nullopt;
}

bool PinyinDictionary::removeWord(size_t idx, std::string_view fullPinyin,
                                  std::string_view hanzi) {
    auto result = PinyinEncoder::encodeFullPinyinWithFlags(
        fullPinyin, PinyinFuzzyFlag::VE_UE);
    result.push_back(pinyinHanziSep);
    result.insert(result.end(), hanzi.begin(), hanzi.end());
    return TrieDictionary::removeWord(
        idx, std::string_view(result.data(), result.size()));
}

void PinyinDictionary::setOverrideOrder(std::vector<size_t> order) {
    FCITX_D();
    if (d->overrideOrder_ != order) {
        d->overrideOrder_ = std::move(order);
        emit<TrieDictionary::dictionaryChanged>(size_t{SystemDict});
    }
}

void PinyinDictionary::setFlags(size_t idx, PinyinDictFlags flags) {
    FCITX_D();
    if (idx >= dictSize()) {
        return;
    }
    d->flags_.resize(dictSize());
    if (d->flags_[idx] != flags) {
        d->flags_[idx] = flags;
        emit<TrieDictionary::dictionaryChanged>(idx);
    }
}
} // namespace libime
