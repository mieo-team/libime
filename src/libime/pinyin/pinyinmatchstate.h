/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_PINYINMATCHSTATE_H_
#define _FCITX_LIBIME_PINYIN_PINYINMATCHSTATE_H_

#include <array>
#include <cstddef>
#include <memory>
#include <unordered_set>
#include <vector>
#include <fcitx-utils/macros.h>
#include <libime/pinyin/libimepinyin_export.h>
#include <libime/pinyin/pinyinencoder.h>

namespace libime {

class PinyinMatchStatePrivate;
class SegmentGraphNode;
class ShuangpinProfile;
class PinyinContext;
template <typename T>
class DATrie;

// Provides caching mechanism used by PinyinContext.
class LIBIMEPINYIN_EXPORT PinyinMatchState {
    friend class PinyinMatchContext;

public:
    // Per input position: log10 P(key|touch) - log10 P(typed key|touch) for a..z.
    using KeyCosts = std::vector<std::array<float, 26>>;

    PinyinMatchState(PinyinContext *context);
    ~PinyinMatchState();

    // Invalidate everything in the state.
    void clear();

    // Clear only per-graph SegmentGraphNode* matched paths while preserving
    // string-keyed trie/word LRU caches across sentences.
    void clearMatchedPaths();

    // Invalidate a set of node, usually caused by the change of user input.
    void discardNode(const std::unordered_set<const SegmentGraphNode *> &node);

    // Invalidate a whole dictionary, usually caused by the change to the
    // dictionary.
    void discardDictionary(size_t idx);

    PinyinFuzzyFlags fuzzyFlags() const;
    std::shared_ptr<const ShuangpinProfile> shuangpinProfile() const;
    std::shared_ptr<const PinyinCorrectionProfile> correctionProfile() const;
    size_t partialLongWordLimit() const;

    // Replaces the flat correction cost with a per-keystroke one; empty = flat.
    void setKeyCosts(KeyCosts costs);
    const KeyCosts &keyCosts() const;
    // Input offset of the graph being matched: after a selection the context re-parses only the
    // rest of the input, so graph positions start at 0 there while key costs index the whole input.
    void setKeyCostOffset(size_t offset);
    size_t keyCostOffset() const;

    void setCacheSize(size_t maxEntries);
    size_t cacheSize() const;
    void ensureCachesForTrie(const DATrie<float> *trie);

private:
    std::unique_ptr<PinyinMatchStatePrivate> d_ptr;
    FCITX_DECLARE_PRIVATE(PinyinMatchState);
};
} // namespace libime

#endif // _FCITX_LIBIME_PINYIN_PINYINMATCHSTATE_H_
