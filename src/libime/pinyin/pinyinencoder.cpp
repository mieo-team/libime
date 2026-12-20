/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "pinyinencoder.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <queue>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#include <boost/bimap.hpp>
#include <boost/container/static_vector.hpp>
#include <fcitx-utils/charutils.h>
#include <fcitx-utils/log.h>
#include <fcitx-utils/stringutils.h>
#include "libime/core/segmentgraph.h"
#include "pinyincorrectionprofile.h"
#include "pinyindata.h"
#include "pinyindata_p.h"
#include "shuangpinprofile.h"

namespace libime {

static const std::string emptyString;

fcitx::LogMessageBuilder &operator<<(fcitx::LogMessageBuilder &log,
                                     PinyinFuzzyFlags fuzzy) {
    log << fuzzy.toInteger();
    return log;
}

fcitx::LogMessageBuilder &operator<<(fcitx::LogMessageBuilder &log,
                                     PinyinInitial initial) {
    log << PinyinEncoder::initialToString(initial);
    return log;
}

fcitx::LogMessageBuilder &operator<<(fcitx::LogMessageBuilder &log,
                                     PinyinFinal final) {
    log << PinyinEncoder::finalToString(final);
    return log;
}

fcitx::LogMessageBuilder &operator<<(fcitx::LogMessageBuilder &log,
                                     PinyinSyllable syl) {
    log << syl.toString();
    return log;
}

template <typename L, typename R>
boost::bimap<L, R>
makeBimap(std::initializer_list<typename boost::bimap<L, R>::value_type> list) {
    return boost::bimap<L, R>(list.begin(), list.end());
}

static const auto initialMap = makeBimap<PinyinInitial, std::string>({
    {PinyinInitial::B, "b"},   {PinyinInitial::P, "p"},
    {PinyinInitial::M, "m"},   {PinyinInitial::F, "f"},
    {PinyinInitial::D, "d"},   {PinyinInitial::T, "t"},
    {PinyinInitial::N, "n"},   {PinyinInitial::L, "l"},
    {PinyinInitial::G, "g"},   {PinyinInitial::K, "k"},
    {PinyinInitial::H, "h"},   {PinyinInitial::J, "j"},
    {PinyinInitial::Q, "q"},   {PinyinInitial::X, "x"},
    {PinyinInitial::ZH, "zh"}, {PinyinInitial::CH, "ch"},
    {PinyinInitial::SH, "sh"}, {PinyinInitial::R, "r"},
    {PinyinInitial::Z, "z"},   {PinyinInitial::C, "c"},
    {PinyinInitial::S, "s"},   {PinyinInitial::Y, "y"},
    {PinyinInitial::W, "w"},   {PinyinInitial::Zero, ""},
});

static const auto finalMap = makeBimap<PinyinFinal, std::string>({
    {PinyinFinal::A, "a"},        {PinyinFinal::AI, "ai"},
    {PinyinFinal::AN, "an"},      {PinyinFinal::ANG, "ang"},
    {PinyinFinal::AO, "ao"},      {PinyinFinal::E, "e"},
    {PinyinFinal::EI, "ei"},      {PinyinFinal::EN, "en"},
    {PinyinFinal::ENG, "eng"},    {PinyinFinal::ER, "er"},
    {PinyinFinal::O, "o"},        {PinyinFinal::ONG, "ong"},
    {PinyinFinal::OU, "ou"},      {PinyinFinal::I, "i"},
    {PinyinFinal::IA, "ia"},      {PinyinFinal::IE, "ie"},
    {PinyinFinal::IAO, "iao"},    {PinyinFinal::IU, "iu"},
    {PinyinFinal::IAN, "ian"},    {PinyinFinal::IN, "in"},
    {PinyinFinal::IANG, "iang"},  {PinyinFinal::ING, "ing"},
    {PinyinFinal::IONG, "iong"},  {PinyinFinal::U, "u"},
    {PinyinFinal::UA, "ua"},      {PinyinFinal::UO, "uo"},
    {PinyinFinal::UAI, "uai"},    {PinyinFinal::UI, "ui"},
    {PinyinFinal::UAN, "uan"},    {PinyinFinal::UN, "un"},
    {PinyinFinal::UANG, "uang"},  {PinyinFinal::V, "v"},
    {PinyinFinal::UE, "ue"},      {PinyinFinal::VE, "ve"},
    {PinyinFinal::NG, "ng"},      {PinyinFinal::Zero, ""},
    {PinyinFinal::Letter_A, "A"}, {PinyinFinal::Letter_B, "B"},
    {PinyinFinal::Letter_C, "C"}, {PinyinFinal::Letter_D, "D"},
    {PinyinFinal::Letter_E, "E"}, {PinyinFinal::Letter_F, "F"},
    {PinyinFinal::Letter_G, "G"}, {PinyinFinal::Letter_H, "H"},
    {PinyinFinal::Letter_I, "I"}, {PinyinFinal::Letter_J, "J"},
    {PinyinFinal::Letter_K, "K"}, {PinyinFinal::Letter_L, "L"},
    {PinyinFinal::Letter_M, "M"}, {PinyinFinal::Letter_N, "N"},
    {PinyinFinal::Letter_O, "O"}, {PinyinFinal::Letter_P, "P"},
    {PinyinFinal::Letter_Q, "Q"}, {PinyinFinal::Letter_R, "R"},
    {PinyinFinal::Letter_S, "S"}, {PinyinFinal::Letter_T, "T"},
    {PinyinFinal::Letter_U, "U"}, {PinyinFinal::Letter_V, "V"},
    {PinyinFinal::Letter_W, "W"}, {PinyinFinal::Letter_X, "X"},
    {PinyinFinal::Letter_Y, "Y"}, {PinyinFinal::Letter_Z, "Z"},
});

// 7 = a six-letter syllable plus one extra letter (EditTypo).
static const int maxPinyinLength = 7;

struct LongestMatchResult {
    bool valid;
    std::string_view match;
    bool isCompletePinyin;
};

// zc fork: getPinyinMapV2() blindly applies L_N/L_R to the zero-initial
// interjection "ng" (producing bogus "lg" and "rg" -> Zero/NG) and to bare
// "n" (producing "l" -> N/Zero), and PinyinCorrectionProfile can also mutate
// bare m/n/r into single-letter Zero-final entries. Ignore all non-exact
// interjection entries so abbreviations like rg->如果 and lg->老公 are never
// swallowed as "ng" (嗯/唔/唵/㕶) when southern fuzzy is enabled.
static bool isBogusInterjectionFuzzy(const PinyinEntry &item) {
    return item.flags() != PinyinFuzzyFlag::None &&
           ((item.initial() == PinyinInitial::Zero &&
             item.final() == PinyinFinal::NG) ||
            item.final() == PinyinFinal::Zero);
}

bool hasMatchInMap(const PinyinMap &map, std::string_view range,
                   PinyinFuzzyFlags flags) {
    auto iterPair = map.equal_range(range);
    if (iterPair.first != iterPair.second) {
        for (const auto &item :
             std::ranges::subrange(iterPair.first, iterPair.second)) {
            if (isBogusInterjectionFuzzy(item)) {
                continue;
            }
            if (flags.test(item.flags())) {
                // do not consider m/n/r as complete pinyin
                return true;
            }
        }
    }
    return false;
}

static bool isExactFullSyllableForAbbr(std::string_view seg) {
    if (seg.empty() || seg == "m" || seg == "n" || seg == "r" ||
        seg == "ng" || seg == "hm" || seg == "hng") {
        return false;
    }
    return hasMatchInMap(getPinyinMapV2(), seg, PinyinFuzzyFlag::None);
}

static bool shouldEnableAbbrCvSplit(std::string_view pinyin) {
    if (pinyin.size() < 3 || pinyin.size() > 16) {
        return false;
    }
    for (char ch : pinyin) {
        if (ch < 'a' || ch > 'z' || ch == 'i' || ch == 'u' || ch == 'v') {
            return false;
        }
    }
    std::array<bool, 17> reach{};
    reach[0] = true;
    const size_t n = pinyin.size();
    for (size_t i = 0; i < n; ++i) {
        if (!reach[i]) {
            continue;
        }
        for (size_t len = 1; len <= 6 && i + len <= n; ++len) {
            if (isExactFullSyllableForAbbr(pinyin.substr(i, len))) {
                reach[i + len] = true;
            }
        }
    }
    return !reach[n];
}

template <typename Iter>
LongestMatchResult longestMatch(Iter iter, Iter end, PinyinFuzzyFlags flags,
                                const PinyinMap &map,
                                bool allowInvalidTailSpan) {
    if ((*iter == 'i' || *iter == 'u' || *iter == 'v') &&
        !flags.testAny(PinyinFuzzyFlags{PinyinFuzzyFlag::Correction,
                                        PinyinFuzzyFlag::Letter})) {
        return {.valid = false,
                .match = std::string_view(
                    &*iter, allowInvalidTailSpan ? std::distance(iter, end) : 1),
                .isCompletePinyin = false};
    }
    if (std::distance(iter, end) > maxPinyinLength) {
        end = iter + maxPinyinLength;
    }
    auto range = std::string_view(&*iter, std::distance(iter, end));
    for (; !range.empty(); range.remove_suffix(1)) {
        if (hasMatchInMap(map, range, flags)) {
            // do not consider m/n/r as complete pinyin
            return {.valid = true,
                    .match = range,
                    .isCompletePinyin =
                        (range != "m" && range != "n" && range != "r")};
        }
        if (range.size() <= 2) {
            if (PinyinEncoder::stringToInitialView(range) !=
                PinyinInitial::Invalid) {
                return {
                    .valid = true, .match = range, .isCompletePinyin = false};
            }
        }
    }

    assert(range.empty());
    range = std::string_view(&*iter, 1);

    return {.valid = false, .match = range, .isCompletePinyin = false};
}

std::string PinyinSyllable::toString() const {
    return PinyinEncoder::initialToString(initial_) +
           PinyinEncoder::finalToString(final_);
}
SegmentGraph PinyinEncoder::parseUserPinyin(std::string userPinyin,
                                            PinyinFuzzyFlags flags) {
    return parseUserPinyin(std::move(userPinyin), nullptr, flags);
}

SegmentGraph
PinyinEncoder::parseUserPinyin(std::string userPinyin,
                               const PinyinCorrectionProfile *profile,
                               PinyinFuzzyFlags flags) {
    SegmentGraph result{std::move(userPinyin)};
    auto pinyin = result.data();
    const auto end = pinyin.end();

    if (!profile) {
        flags = flags.unset(PinyinFuzzyFlag::Correction)
                    .unset(PinyinFuzzyFlag::EditTypo)
                    .unset(PinyinFuzzyFlag::Transpose);
    }
    // Later passes drop the typo flags, so the exact split stays in the graph
    // even where a longer typo spelling matched first.
    std::vector<PinyinFuzzyFlags> flagsToTry = {flags};
    const auto noSlip = flags.unset(PinyinFuzzyFlag::EditTypo)
                            .unset(PinyinFuzzyFlag::Transpose)
                            .unset(PinyinFuzzyFlag::AdvancedTypo);
    if (noSlip != flags) {
        flagsToTry.push_back(noSlip);
    }
    if (flags.test(PinyinFuzzyFlag::Correction)) {
        flagsToTry.push_back(noSlip.unset(PinyinFuzzyFlag::Correction));
    }

    const auto &pinyinMap = profile ? profile->pinyinMap() : getPinyinMapV2();
    const bool allowInvalidTailSpan = !flags.testAny(
        PinyinFuzzyFlags{PinyinFuzzyFlag::Correction, PinyinFuzzyFlag::Letter});
    // zc fork: opt-in Ca/Ce/Co split for unsegmentable 3-16 letter pure abbreviations.
    const bool abbrCvSplit = flags.test(PinyinFuzzyFlag::AbbrCvSplit) &&
                             shouldEnableAbbrCvSplit(pinyin);

    std::priority_queue<size_t, std::vector<size_t>, std::greater<>> q;
    q.push(0);
    while (!q.empty()) {
        size_t top;
        do {
            top = q.top();
            q.pop();
        } while (!q.empty() && q.top() == top);
        if (top >= pinyin.size()) {
            continue;
        }
        auto iter = std::next(pinyin.begin(), top);
        if (*iter == '\'') {
            while (iter != pinyin.end() && *iter == '\'') {
                iter++;
            }
            auto next = std::distance(pinyin.begin(), iter);
            result.addNext(top, next);
            if (static_cast<size_t>(next) < pinyin.size()) {
                q.push(next);
            }
            continue;
        }
        if (fcitx::charutils::isupper(*iter)) {
            result.addNext(top, top + 1);
            q.push(top + 1);
            continue;
        }
        for (size_t passIdx = 0; passIdx < flagsToTry.size(); ++passIdx) {
            const auto fuzzyFlags = flagsToTry[passIdx];
            auto [valid, str, isCompletePinyin] = longestMatch(
                iter, end, fuzzyFlags, pinyinMap, allowInvalidTailSpan);

            // zc fork: under Correction/Letter mode, allowInvalidTailSpan is
            // false so non-Correction passes return 1-byte !valid on i/u/v;
            // only passIdx == 0 emits the fallback edge on !valid while
            // secondary passes exist solely to retain valid exact splits.
            if (!valid && passIdx > 0) {
                continue;
            }

            // it's not complete a pinyin, no need to try
            if (!valid || !isCompletePinyin) {
                result.addNext(top, top + str.size());
                q.push(top + str.size());
                // zc fork: bare zh/ch/sh can also be two one-letter initials
                // (z'h, c'h, s'h), e.g. sh->时候/上海, zh->最后/之后, ch->场合/车祸,
                // jttqzh->今天天气真好.
                if (valid && !isCompletePinyin && str.size() == 2 &&
                    (str == "zh" || str == "ch" || str == "sh")) {
                    result.addNext(top, top + 1);
                    q.push(top + 1);
                }
            } else {
                // check fuzzy seg
                // pinyin may end with aegimnoruv(h)
                // and may start with abcdefghjklmnopqrstwxyz.
                // the intersection is aegmnor(h), while for m, it only 'm',
                // so don't consider it also, make sure current pinyin does
                // not end with a separator, other wise, jin'an may be
                // parsed into ji'n because, nextMatch is starts with "'".
                std::array<size_t, 2> nextSize;
                size_t nNextSize = 0;
                // Check if we can do fuzzy segement, e.g.
                // zhuni -> zhu ni
                if (str.size() > 1 && top + str.size() < pinyin.size() &&
                    pinyin[top + str.size()] != '\'' &&
                    (str.back() == 'a' || str.back() == 'e' ||
                     str.back() == 'g' || str.back() == 'n' ||
                     str.back() == 'o' || str.back() == 'r' ||
                     str.back() == 'h' ||
                     fuzzyFlags.test(PinyinFuzzyFlag::Correction)) &&
                    hasMatchInMap(pinyinMap, str.substr(0, str.size() - 1),
                                  fuzzyFlags)) {
                    // str[0:-1] is also a full pinyin, check next pinyin
                    auto nextMatch =
                        longestMatch(iter + str.size(), end, fuzzyFlags,
                                     pinyinMap, allowInvalidTailSpan);
                    auto nextMatchAlt =
                        longestMatch(iter + str.size() - 1, end, fuzzyFlags,
                                     pinyinMap, allowInvalidTailSpan);
                    auto matchSizeAlt =
                        str.size() - 1 + nextMatchAlt.match.size();

                    // comparator is (validPinyin, whole size>= lhs pinyin,
                    // isCompletePinyin) validPinyin means it's at least
                    // some pinyin, instead of things startsWith i,u,v.
                    // Since longestMatch will now treat string startsWith
                    // iuv a whole segment, we need to compare validity
                    // before the length. If whole size is equal to lhs
                    // pinyin, then it should be handled by inner segement
                    // flag.
                    std::tuple<bool, bool, bool> compare(
                        nextMatch.valid, true, nextMatch.isCompletePinyin);
                    std::tuple<bool, bool, bool> compareAlt(
                        nextMatchAlt.valid, matchSizeAlt > str.size(),
                        nextMatchAlt.isCompletePinyin);

                    if (compare >= compareAlt) {
                        result.addNext(top, top + str.size());
                        q.push(top + str.size());
                        nextSize[nNextSize++] = str.size();
                    }
                    if (compare <= compareAlt) {
                        result.addNext(top, top + str.size() - 1);
                        q.push(top + str.size() - 1);
                        nextSize[nNextSize++] = str.size() - 1;
                    }
                } else {
                    result.addNext(top, top + str.size());
                    q.push(top + str.size());
                    nextSize[nNextSize++] = str.size();
                }

                for (size_t i = 0; i < nNextSize; i++) {
                    auto nextPinyin = str.substr(0, nextSize[i]);
                    if (nextPinyin == "din" || nextPinyin == "bon" ||
                        nextPinyin == "won") {
                        result.addNext(top, top + 2);
                        result.addNext(top + 2, top + 3);
                    } else if (nextPinyin == "bong" || nextPinyin == "wong") {
                        // Do a split like {b,w}o n g
                        result.addNext(top, top + 2);
                        result.addNext(top + 2, top + 4);
                        result.addNext(top + 2, top + 3);
                        // Skip top+3 -> top+4, in case g can have a better
                        q.push(top + 3);
                    } else if ((nextPinyin.size() >= 4 &&
                                fuzzyFlags.test(PinyinFuzzyFlag::Inner)) ||
                               (nextPinyin.size() == 3 &&
                                flags.test(PinyinFuzzyFlag::InnerShort))) {
                        const auto &innerSegments = getInnerSegmentV2();
                        auto iter = innerSegments.find(nextPinyin);
                        if (iter != innerSegments.end()) {
                            for (const auto &innerSeg : iter->second) {
                                result.addNext(top,
                                               top + innerSeg.first.size());
                                // Skip "n", in case n can have a better match.
                                if (innerSeg.second == "n") {
                                    q.push(top + innerSeg.first.size());
                                } else {
                                    result.addNext(top + innerSeg.first.size(),
                                                   top + nextSize[i]);
                                }
                            }
                        }
                    } else if (nextPinyin.size() == 2 &&
                               (flags.test(PinyinFuzzyFlag::InnerShort) ||
                                fuzzyFlags.test(PinyinFuzzyFlag::Inner)) &&
                               nextPinyin == "ng") {
                        // zc fork: also allow ng -> n'g under Inner so common
                        // abbreviations (ng->那个/哪个, tmxhng->他们喜欢那个)
                        // are not swallowed by the rare interjection syllable ng.
                        result.addNext(top, top + 1);
                        result.addNext(top + 1, top + 2);
                    }
                    if (abbrCvSplit && nextPinyin.size() == 2 &&
                        nextPinyin[0] != 'a' && nextPinyin[0] != 'e' &&
                        nextPinyin[0] != 'o' &&
                        (nextPinyin[1] == 'a' || nextPinyin[1] == 'e' ||
                         nextPinyin[1] == 'o') &&
                        isExactFullSyllableForAbbr(nextPinyin)) {
                        result.addNext(top, top + 1);
                        q.push(top + 1);
                    }
                }
            }
        }
    }
    return result;
}

SegmentGraph PinyinEncoder::parseUserShuangpin(std::string userPinyin,
                                               const ShuangpinProfile &sp,
                                               PinyinFuzzyFlags flags) {
    flags = flags.unset(PinyinFuzzyFlag::AdvancedTypo);
    SegmentGraph result{std::move(userPinyin)};
    auto pinyin = result.data();

    if (sp.isT9()) {
        // Nine-key: every digit run (1-6 long) that codes some syllable or syllable prefix is an
        // edge, so the graph holds every segmentation; the decoder picks.
        const auto &table = sp.table();
        for (size_t i = 0; i < pinyin.size();) {
            if (pinyin[i] == '\'') {
                auto j = i;
                while (j < pinyin.size() && pinyin[j] == '\'') j++;
                result.addNext(i, j);
                i = j;
                continue;
            }
            bool any = false;
            for (size_t len = 1; len <= 6 && i + len <= pinyin.size(); len++) {
                if (pinyin[i + len - 1] == '\'') break;
                auto iter = table.find(std::string(pinyin.substr(i, len)));
                // A half-typed syllable (partial final) only at the end: mid-input it multiplies
                // the segmentations without adding readings people type.
                const bool tail = i + len == pinyin.size();
                if (iter != table.end() && std::ranges::any_of(iter->second, [flags, tail](const auto &p) {
                        return flags.test(p.second) && (tail || p.second == PinyinFuzzyFlag::None);
                    })) {
                    result.addNext(i, i + len);
                    any = true;
                }
            }
            if (!any) result.addNext(i, i + 1);
            i++;
        }
        return result;
    }

    // assume user always type valid shuangpin first, if not keep one.
    size_t i = 0;

    const auto &table = sp.table();
    while (i < pinyin.size()) {
        auto start = i;
        while (i < pinyin.size() && pinyin[i] == '\'') {
            i++;
        }
        if (start != i) {
            result.addNext(start, i);
            continue;
        }
        auto initial = pinyin[i];
        if (fcitx::charutils::isupper(initial)) {
            result.addNext(i, i + 1);
            i = i + 1;
            continue;
        }
        char final = '\0';
        if (i + 1 < pinyin.size() && pinyin[i + 1] != '\'') {
            final = pinyin[i + 1];
        }

        std::string match{initial};
        if (final) {
            match.push_back(final);
        }

        auto longestMatchInTable = [flags](decltype(table) t,
                                           const std::string &v) {
            auto py = v;
            while (!py.empty()) {
                auto iter = t.find(py);
                if (iter != t.end()) {
                    for (const auto &p : iter->second) {
                        if (flags.test(p.second)) {
                            return iter;
                        }
                    }
                }
                py.pop_back();
            }
            return t.end();
        };

        auto iter = longestMatchInTable(table, match);
        if (iter != table.end()) {
            result.addNext(i, i + iter->first.size());
            i = i + iter->first.size();
        } else {
            result.addNext(i, i + 1);
            i = i + 1;
        }
    }

    if (pinyin.size() >= 4 && flags.test(PinyinFuzzyFlag::PartialSp)) {
        size_t i = 0;
        while (i < pinyin.size()) {
            size_t start = i;
            while (i < pinyin.size() && pinyin[i] == '\'') {
                i++;
            }
            // This is already handled above.
            if (start != i) {
                continue;
            }
            if (!result.ensureNode(i).isChild(&result.ensureNode(i + 1))) {
                result.addNext(i, i + 1);
            }
            i = i + 1;
        }
    }

    return result;
}

std::vector<char> PinyinEncoder::encodeFullPinyin(std::string_view pinyin) {
    return encodeFullPinyinWithFlags(pinyin, PinyinFuzzyFlag::None);
}

std::vector<char>
PinyinEncoder::encodeFullPinyinWithFlags(std::string_view pinyin,
                                         PinyinFuzzyFlags flags) {
    std::vector<std::string> pinyins = fcitx::stringutils::split(pinyin, "'");
    std::vector<char> result;
    result.resize(pinyins.size() * 2);
    int idx = 0;
    for (const auto &singlePinyin : pinyins) {
        const auto &map = getPinyinMapV2();
        auto [begin, end] = map.equal_range(singlePinyin);
        if (begin == end) {
            throw std::invalid_argument("invalid full pinyin: " +
                                        std::string{pinyin});
        }

        auto pred = [&flags](const PinyinEntry &entry) {
            return flags.test(entry.flags());
        };
        begin = std::find_if(begin, end, pred);
        if (begin == end) {
            throw std::invalid_argument("invalid full pinyin: " +
                                        std::string{pinyin});
        }

        auto iter = begin;
        begin = std::next(begin);
        if (!std::none_of(begin, end, pred)) {
            throw std::invalid_argument("invalid full pinyin: " +
                                        std::string{pinyin});
        }

        result[idx++] = static_cast<char>(iter->initial());
        result[idx++] = static_cast<char>(iter->final());
    }

    return result;
}

std::vector<char> PinyinEncoder::encodeOneUserPinyin(std::string pinyin) {
    if (pinyin.empty()) {
        return {};
    }
    auto graph = parseUserPinyin(std::move(pinyin), PinyinFuzzyFlag::None);
    std::vector<char> result;
    const SegmentGraphNode *node = &graph.start();
    const SegmentGraphNode *prev = nullptr;
    while (node->nextSize()) {
        prev = node;
        node = &node->nexts().front();
        auto seg = graph.segment(*prev, *node);
        if (seg.empty() || seg[0] == '\'') {
            continue;
        }
        auto syls = stringToSyllables(seg, PinyinFuzzyFlag::None);
        if (syls.empty()) {
            return {};
        }
        result.push_back(static_cast<char>(syls[0].first));
        result.push_back(static_cast<char>(syls[0].second[0].first));
    }
    return result;
}

bool PinyinEncoder::isValidUserPinyin(const char *data, size_t size) {
    if (size % 2 != 0) {
        return false;
    }

    for (size_t i = 0; i < size / 2; i++) {
        if (!PinyinEncoder::isValidInitial(data[i * 2])) {
            return false;
        }
    }
    return true;
}

std::string PinyinEncoder::decodeFullPinyin(const char *data, size_t size) {
    if (size % 2 != 0) {
        throw std::invalid_argument("invalid pinyin key");
    }
    std::string result;
    for (size_t i = 0, e = size / 2; i < e; i++) {
        if (i) {
            result += '\'';
        }
        result += initialToString(static_cast<PinyinInitial>(data[i * 2]));
        result += finalToString(static_cast<PinyinFinal>(data[(i * 2) + 1]));
    }
    return result;
}

const std::string &PinyinEncoder::initialToString(PinyinInitial initial) {
    const static std::vector<std::string> s = []() {
        std::vector<std::string> s;
        s.resize(lastInitial - firstInitial + 1);
        for (char c = firstInitial; c <= lastInitial; c++) {
            auto iter = initialMap.left.find(static_cast<PinyinInitial>(c));
            s[c - firstInitial] = iter->second;
        }
        return s;
    }();
    auto c = static_cast<char>(initial);
    if (c >= firstInitial && c <= lastInitial) {
        return s[c - firstInitial];
    }
    return emptyString;
}

PinyinInitial PinyinEncoder::stringToInitialView(std::string_view str) {
    if (str.empty()) {
        return PinyinInitial::Zero;
    }
    if (str.size() == 1) {
        static constexpr std::array<PinyinInitial, 26> kSingleLetterInitial = {
            PinyinInitial::Invalid, // a
            PinyinInitial::B,       // b
            PinyinInitial::C,       // c
            PinyinInitial::D,       // d
            PinyinInitial::Invalid, // e
            PinyinInitial::F,       // f
            PinyinInitial::G,       // g
            PinyinInitial::H,       // h
            PinyinInitial::Invalid, // i
            PinyinInitial::J,       // j
            PinyinInitial::K,       // k
            PinyinInitial::L,       // l
            PinyinInitial::M,       // m
            PinyinInitial::N,       // n
            PinyinInitial::Invalid, // o
            PinyinInitial::P,       // p
            PinyinInitial::Q,       // q
            PinyinInitial::R,       // r
            PinyinInitial::S,       // s
            PinyinInitial::T,       // t
            PinyinInitial::Invalid, // u
            PinyinInitial::Invalid, // v
            PinyinInitial::W,       // w
            PinyinInitial::X,       // x
            PinyinInitial::Y,       // y
            PinyinInitial::Z,       // z
        };
        const char ch = str[0];
        if (ch >= 'a' && ch <= 'z') {
            return kSingleLetterInitial[static_cast<size_t>(ch - 'a')];
        }
        return PinyinInitial::Invalid;
    }
    if (str.size() == 2 && str[1] == 'h') {
        switch (str[0]) {
        case 'z':
            return PinyinInitial::ZH;
        case 'c':
            return PinyinInitial::CH;
        case 's':
            return PinyinInitial::SH;
        default:
            break;
        }
    }
    return PinyinInitial::Invalid;
}

PinyinInitial PinyinEncoder::stringToInitial(const std::string &str) {
    return stringToInitialView(str);
}

const std::string &PinyinEncoder::finalToString(PinyinFinal final) {
    const static std::vector<std::string> s = []() {
        std::vector<std::string> s;
        s.resize(lastLetter - firstFinal + 1);
        for (char c = firstFinal; c <= lastLetter; c++) {
            auto iter = finalMap.left.find(static_cast<PinyinFinal>(c));
            s[c - firstFinal] = iter->second;
        }
        return s;
    }();
    auto c = static_cast<char>(final);
    if (c >= firstFinal && c <= lastLetter) {
        return s[c - firstFinal];
    }
    return emptyString;
}

PinyinFinal PinyinEncoder::stringToFinal(const std::string &str) {
    auto iter = finalMap.right.find(str);
    if (iter != finalMap.right.end()) {
        return iter->second;
    }
    return PinyinFinal::Invalid;
}

bool PinyinEncoder::isValidInitialFinal(PinyinInitial initial,
                                        PinyinFinal final) {
    if (initial != PinyinInitial::Invalid && final != PinyinFinal::Invalid) {
        int16_t encode =
            ((static_cast<int16_t>(initial) - PinyinEncoder::firstInitial) *
             (PinyinEncoder::lastLetter - PinyinEncoder::firstFinal + 1)) +
            (static_cast<int16_t>(final) - PinyinEncoder::firstFinal);
        const auto &a = getEncodedInitialFinal();
        return encode < static_cast<int>(a.size()) && a[encode];
    }
    return false;
}

std::string_view
PinyinEncoder::initialFinalToPinyinStringView(PinyinInitial initial,
                                              PinyinFinal final) {
    constexpr size_t kInitialSlots =
        static_cast<size_t>(lastInitial - firstInitial + 1) + 1;
    constexpr size_t kFinalSlots =
        static_cast<size_t>(lastLetter - firstFinal + 1) + 1;

    static const auto table = []() {
        auto buildOne = [](PinyinInitial ini, PinyinFinal fin) -> std::string {
            std::string result = PinyinEncoder::initialToString(ini);
            std::string_view finalView;
            switch (fin) {
            case PinyinFinal::VE:
            case PinyinFinal::V:
                if (ini == PinyinInitial::N || ini == PinyinInitial::L) {
                    finalView = (fin == PinyinFinal::VE)
                                    ? std::string_view("üe")
                                    : std::string_view("ü");
                    break;
                }
                // FALLTHROUGH
            default:
                finalView = PinyinEncoder::finalToString(fin);
                break;
            }
            result.append(finalView.data(), finalView.size());
            return result;
        };

        std::array<std::array<std::string, kFinalSlots>, kInitialSlots> out;
        for (size_t i = 0; i < kInitialSlots; ++i) {
            const PinyinInitial ini =
                (i == 0) ? PinyinInitial::Invalid
                         : static_cast<PinyinInitial>(
                               static_cast<char>(firstInitial + (i - 1)));
            for (size_t f = 0; f < kFinalSlots; ++f) {
                const PinyinFinal fin =
                    (f == 0) ? PinyinFinal::Invalid
                             : static_cast<PinyinFinal>(
                                   static_cast<char>(firstFinal + (f - 1)));
                out[i][f] = buildOne(ini, fin);
            }
        }
        return out;
    }();

    const auto ic = static_cast<unsigned char>(initial);
    const auto fc = static_cast<unsigned char>(final);
    const size_t iSlot =
        (ic >= static_cast<unsigned char>(firstInitial) &&
         ic <= static_cast<unsigned char>(lastInitial))
            ? (1 + static_cast<size_t>(
                       ic - static_cast<unsigned char>(firstInitial)))
            : 0;
    const size_t fSlot =
        (fc >= static_cast<unsigned char>(firstFinal) &&
         fc <= static_cast<unsigned char>(lastLetter))
            ? (1 + static_cast<size_t>(
                       fc - static_cast<unsigned char>(firstFinal)))
            : 0;
    return table[iSlot][fSlot];
}

std::string PinyinEncoder::initialFinalToPinyinString(PinyinInitial initial,
                                                      PinyinFinal final) {
    return std::string(initialFinalToPinyinStringView(initial, final));
}

namespace {

template <typename FuzzyValue, typename Adjuster>
void getFuzzy(FuzzyPinyinSyllables<FuzzyValue> &syls, PinyinSyllable syl,
              PinyinFuzzyFlags flags, bool isSp, const Adjuster &adjuster) {
    // ng/gn is already handled by table
    boost::container::static_vector<std::tuple<PinyinInitial, PinyinFuzzyFlags>,
                                    2>
        initials{{syl.initial(), PinyinFuzzyFlag::None}};
    boost::container::static_vector<std::tuple<PinyinFinal, PinyinFuzzyFlags>,
                                    10>
        finals{{syl.final(), PinyinFuzzyFlag::None}};

    // for full pinyin {s,z,c} we also want them to match {sh,zh,ch}
    if (syl.final() == PinyinFinal::Invalid && !isSp) {
        if (syl.initial() == PinyinInitial::C) {
            flags |= PinyinFuzzyFlag::C_CH;
        }
        if (syl.initial() == PinyinInitial::Z) {
            flags |= PinyinFuzzyFlag::Z_ZH;
        }
        if (syl.initial() == PinyinInitial::S) {
            flags |= PinyinFuzzyFlag::S_SH;
        }
    }

    const static std::vector<
        std::tuple<PinyinInitial, PinyinInitial, PinyinFuzzyFlag>>
        initialFuzzies = {
            {PinyinInitial::C, PinyinInitial::CH, PinyinFuzzyFlag::C_CH},
            {PinyinInitial::S, PinyinInitial::SH, PinyinFuzzyFlag::S_SH},
            {PinyinInitial::Z, PinyinInitial::ZH, PinyinFuzzyFlag::Z_ZH},
            {PinyinInitial::F, PinyinInitial::H, PinyinFuzzyFlag::F_H},
            {PinyinInitial::L, PinyinInitial::N, PinyinFuzzyFlag::L_N},
            {PinyinInitial::L, PinyinInitial::R, PinyinFuzzyFlag::L_R},
        };

    for (const auto &initialFuzzy : initialFuzzies) {
        if ((syl.initial() == std::get<0>(initialFuzzy) ||
             syl.initial() == std::get<1>(initialFuzzy)) &&
            flags.test(std::get<2>(initialFuzzy))) {
            initials.emplace_back((syl.initial() == std::get<0>(initialFuzzy)
                                       ? std::get<1>(initialFuzzy)
                                       : std::get<0>(initialFuzzy)),
                                  std::get<2>(initialFuzzy));
            break;
        }
    }

    const static std::vector<
        std::tuple<PinyinFinal, PinyinFinal, PinyinFuzzyFlag>>
        finalFuzzies = {
            {PinyinFinal::V, PinyinFinal::U, PinyinFuzzyFlag::V_U},
            {PinyinFinal::AN, PinyinFinal::ANG, PinyinFuzzyFlag::AN_ANG},
            {PinyinFinal::EN, PinyinFinal::ENG, PinyinFuzzyFlag::EN_ENG},
            {PinyinFinal::IAN, PinyinFinal::IANG, PinyinFuzzyFlag::IAN_IANG},
            {PinyinFinal::IN, PinyinFinal::ING, PinyinFuzzyFlag::IN_ING},
            {PinyinFinal::U, PinyinFinal::OU, PinyinFuzzyFlag::U_OU},
            {PinyinFinal::UAN, PinyinFinal::UANG, PinyinFuzzyFlag::UAN_UANG},
            {PinyinFinal::VE, PinyinFinal::UE, PinyinFuzzyFlag::VE_UE},
        };

    for (const auto &finalFuzzy : finalFuzzies) {
        if ((syl.final() == std::get<0>(finalFuzzy) ||
             syl.final() == std::get<1>(finalFuzzy)) &&
            flags.test(std::get<2>(finalFuzzy))) {
            finals.emplace_back((syl.final() == std::get<0>(finalFuzzy)
                                     ? std::get<1>(finalFuzzy)
                                     : std::get<0>(finalFuzzy)),
                                std::get<2>(finalFuzzy));
            break;
        }
    }

    // "aeo"

    const static std::vector<std::tuple<PinyinFinal, PinyinFinal>>
        partialFinals = {
            {PinyinFinal::A, PinyinFinal::AN},
            {PinyinFinal::A, PinyinFinal::ANG},
            {PinyinFinal::A, PinyinFinal::AI},
            {PinyinFinal::A, PinyinFinal::AO},
            {PinyinFinal::E, PinyinFinal::EI},
            {PinyinFinal::E, PinyinFinal::EN},
            {PinyinFinal::E, PinyinFinal::ENG},
            {PinyinFinal::E, PinyinFinal::ER},
            {PinyinFinal::O, PinyinFinal::OU},
            {PinyinFinal::O, PinyinFinal::ONG},
        };
    if (initials.size() == 1 &&
        std::get<0>(initials[0]) == PinyinInitial::Zero &&
        flags.test(PinyinFuzzyFlag::PartialFinal)) {
        for (const auto &partialFinal : partialFinals) {
            if (syl.final() == std::get<0>(partialFinal)) {
                finals.emplace_back(std::get<1>(partialFinal),
                                    PinyinFuzzyFlag::PartialFinal);
            }
        }
    }

    for (size_t i = 0; i < initials.size(); i++) {
        for (size_t j = 0; j < finals.size(); j++) {
            auto initial = std::get<0>(initials[i]);
            auto final = std::get<0>(finals[j]);
            auto flags = std::get<1>(initials[i]) | std::get<1>(finals[j]);
            if ((i == 0 && j == 0) || final == PinyinFinal::Invalid ||
                PinyinEncoder::isValidInitialFinal(initial, final)) {
                auto iter = std::find_if(
                    syls.begin(), syls.end(),
                    [initial](const auto &p) { return p.first == initial; });
                if (iter == syls.end()) {
                    syls.emplace_back(std::piecewise_construct,
                                      std::forward_as_tuple(initial),
                                      std::forward_as_tuple());
                    iter = std::prev(syls.end());
                }
                auto &finals = iter->second;
                if (std::find_if(finals.begin(), finals.end(),
                                 [final](auto &p) {
                                     return p.first == final;
                                 }) == finals.end()) {
                    finals.emplace_back(final, adjuster(flags));
                }
            }
        }
    }
}

template <typename FuzzyValue, typename Adjuster>
FuzzyPinyinSyllables<FuzzyValue>
stringToSyllablesImpl(std::string_view pinyinView, const PinyinMap &map,
                      PinyinFuzzyFlags flags, const Adjuster &adjuster) {
    FuzzyPinyinSyllables<FuzzyValue> result;
    std::string pinyin(pinyinView);
    // we only want {M,N,R}/Invalid instead of {M,N,R}/Zero, so we could get
    // match for everything.
    if (pinyin != "m" && pinyin != "n" && pinyin != "r") {
        auto iterPair = map.equal_range(pinyin);
        for (const auto &item :
             std::ranges::subrange(iterPair.first, iterPair.second)) {
            if (isBogusInterjectionFuzzy(item)) {
                continue;
            }
            if (flags.test(item.flags())) {
                getFuzzy(result, {item.initial(), item.final()}, flags,
                         /*isSp=*/false,
                         [&adjuster, &item](PinyinFuzzyFlags flags) {
                             return adjuster(item.flags() | flags);
                         });
            }
        }
    }

    auto iter = initialMap.right.find(pinyin);
    if (initialMap.right.end() != iter) {
        getFuzzy(result, {iter->second, PinyinFinal::Invalid}, flags,
                 /*isSp=*/false, adjuster);
    }

    if (pinyin.size() == 1 && fcitx::charutils::islower(pinyin[0]) &&
        flags.test(PinyinFuzzyFlag::Letter)) {
        getFuzzy(result,
                 {PinyinInitial::Zero, PinyinEncoder::letterToFinal(pinyin[0])},
                 flags,
                 /*isSp=*/false, [&adjuster](PinyinFuzzyFlags flags) {
                     return adjuster(flags | PinyinFuzzyFlag::Letter);
                 });
    }

    if (result.empty()) {
        result.emplace_back(
            std::piecewise_construct,
            std::forward_as_tuple(PinyinInitial::Invalid),
            std::forward_as_tuple(
                1, std::make_pair(PinyinFinal::Invalid,
                                  adjuster(PinyinFuzzyFlag::None))));
    }

#if 0
    else {
        // replace invalid
        for (auto &p : result) {
            if (p.second.size() == 1 && p.second[0] == PinyinFinal::Invalid) {
                p.second.clear();
                for (char test = PinyinEncoder::firstFinal;
                     test <= PinyinEncoder::lastFinal; test++) {
                    auto final = static_cast<PinyinFinal>(test);
                    if (PinyinEncoder::isValidInitialFinal(p.first, final)) {
                        p.second.push_back(final);
                    }
                }
            }
        }
    }
#endif

    return result;
}

} // namespace

MatchedPinyinSyllables
PinyinEncoder::stringToSyllables(std::string_view pinyinView,
                                 PinyinFuzzyFlags flags) {
    auto adjuster = [](const PinyinFuzzyFlags &flags) {
        return flags != PinyinFuzzyFlag::None;
    };
    return stringToSyllablesImpl<bool>(pinyinView, getPinyinMapV2(), flags,
                                       adjuster);
}

MatchedPinyinSyllablesWithFuzzyFlags
PinyinEncoder::stringToSyllablesWithFuzzyFlags(
    std::string_view pinyinView, const PinyinCorrectionProfile *profile,
    PinyinFuzzyFlags flags) {
    auto identity = [](const PinyinFuzzyFlags &flags) { return flags; };
    return stringToSyllablesImpl<PinyinFuzzyFlags>(
        pinyinView, profile ? profile->pinyinMap() : getPinyinMapV2(), flags,
        identity);
}

namespace {

template <typename FuzzyValue, typename Adjuster>
FuzzyPinyinSyllables<FuzzyValue>
shuangpinToSyllablesImpl(std::string_view pinyinView,
                         const ShuangpinProfile &sp, PinyinFuzzyFlags flags,
                         const Adjuster &adjuster) {
    assert(sp.isT9() || pinyinView.size() <= 2);
    std::string pinyin(pinyinView);

    const auto &table = sp.table();
    auto iter = table.find(pinyin);

    // Don't match partial final if our shuangpin is full size.
    if (pinyinView.size() > 1 && !sp.isT9()) {
        // This option is somewhat meaningless in full Shuangpin.
        flags = flags.unset(PinyinFuzzyFlag::PartialFinal);
    }

    FuzzyPinyinSyllables<FuzzyValue> result;
    if (iter != table.end()) {
        for (const auto &p : iter->second) {
            if (flags.test(p.second)) {
                getFuzzy(result, {p.first.initial(), p.first.final()}, flags,
                         /*isSp=*/true,
                         [base = p.second, &adjuster](PinyinFuzzyFlags flags) {
                             return adjuster(flags | base);
                         });
            }
        }
    }

    if (pinyin.length() == 1 && ((fcitx::charutils::islower(pinyin[0]) &&
                                  flags.test(PinyinFuzzyFlag::Letter)) ||
                                 fcitx::charutils::isupper(pinyin[0]))) {
        bool isLower = fcitx::charutils::islower(pinyin[0]);
        getFuzzy(result,
                 {PinyinInitial::Zero, PinyinEncoder::letterToFinal(pinyin[0])},
                 flags,
                 /*isSp=*/true, [&adjuster, isLower](PinyinFuzzyFlags flags) {
                     if (isLower) {
                         flags |= PinyinFuzzyFlag::Letter;
                     }
                     return adjuster(flags);
                 });
    }

    if (result.empty()) {
        result.emplace_back(
            std::piecewise_construct,
            std::forward_as_tuple(PinyinInitial::Invalid),
            std::forward_as_tuple(
                1, std::make_pair(PinyinFinal::Invalid,
                                  adjuster(PinyinFuzzyFlag::None))));
    }

    return result;
}

} // namespace

MatchedPinyinSyllables
PinyinEncoder::shuangpinToSyllables(std::string_view pinyinView,
                                    const ShuangpinProfile &sp,
                                    PinyinFuzzyFlags flags) {
    auto adjuster = [](const PinyinFuzzyFlags &flags) {
        return flags != PinyinFuzzyFlag::None;
    };
    return shuangpinToSyllablesImpl<bool>(pinyinView, sp, flags, adjuster);
}

MatchedPinyinSyllablesWithFuzzyFlags
PinyinEncoder::shuangpinToSyllablesWithFuzzyFlags(std::string_view pinyinView,
                                                  const ShuangpinProfile &sp,
                                                  PinyinFuzzyFlags flags) {
    auto identity = [](const PinyinFuzzyFlags &flags) { return flags; };
    return shuangpinToSyllablesImpl<PinyinFuzzyFlags>(pinyinView, sp, flags,
                                                      identity);
}

std::string
PinyinEncoder::shuangpinToPinyin(std::string_view pinyinView,
                                 const libime::ShuangpinProfile &sp) {
    assert(pinyinView.size() <= 2);
    auto syls = shuangpinToSyllables(pinyinView, sp, PinyinFuzzyFlag::None);
    if (!syls.empty() && !syls[0].second.empty() && !syls[0].second[0].second) {
        auto initial = syls[0].first;
        auto final = syls[0].second[0].first;
        return initialToString(initial) + finalToString(final);
    }
    return "";
}

bool PinyinEncoder::isFinalLetter(PinyinFinal final) {
    return final >= PinyinFinal::Letter_A && final <= PinyinFinal::Letter_Z;
}

PinyinFinal PinyinEncoder::letterToFinal(char c) {
    if (c >= 'a' && c <= 'z') {
        return static_cast<PinyinFinal>(
            static_cast<char>(PinyinFinal::Letter_A) + (c - 'a'));
    }
    if (c >= 'A' && c <= 'Z') {
        return static_cast<PinyinFinal>(
            static_cast<char>(PinyinFinal::Letter_A) + (c - 'A'));
    }
    return PinyinFinal::Invalid;
}

} // namespace libime
