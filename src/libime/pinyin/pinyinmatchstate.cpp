/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "libime/pinyin/pinyinmatchstate.h"
#include <cstddef>
#include <memory>
#include <unordered_set>
#include <fcitx-utils/macros.h>
#include "libime/pinyin/pinyinencoder.h"
#include "pinyincontext.h"
#include "pinyinime.h"
#include "pinyinmatchstate_p.h"

namespace libime {

PinyinMatchState::PinyinMatchState(PinyinContext *context)
    : d_ptr(std::make_unique<PinyinMatchStatePrivate>(context)) {}
PinyinMatchState::~PinyinMatchState() {}

void PinyinMatchState::clear() {
    FCITX_D();
    d->matchedPaths_.clear();
    d->nodeCacheMap_.clear();
    d->matchCacheMap_.clear();
}

void PinyinMatchState::clearMatchedPaths() {
    FCITX_D();
    d->matchedPaths_.clear();
}

void PinyinMatchState::discardNode(
    const std::unordered_set<const SegmentGraphNode *> &nodes) {
    FCITX_D();
    for (const auto *node : nodes) {
        d->matchedPaths_.erase(node);
    }
    for (auto &p : d->matchedPaths_) {
        auto &l = p.second;
        auto iter = l.begin();
        while (iter != l.end()) {
            if (nodes.contains(iter->path_.front())) {
                iter = l.erase(iter);
            } else {
                iter++;
            }
        }
    }
}

PinyinFuzzyFlags PinyinMatchState::fuzzyFlags() const {
    FCITX_D();
    return d->context_->ime()->fuzzyFlags();
}

std::shared_ptr<const ShuangpinProfile>
PinyinMatchState::shuangpinProfile() const {
    FCITX_D();
    if (d->context_->useShuangpin()) {
        return d->context_->ime()->shuangpinProfile();
    }
    return {};
}

std::shared_ptr<const PinyinCorrectionProfile>
PinyinMatchState::correctionProfile() const {
    FCITX_D();
    if (d->context_->ime()->fuzzyFlags().test(PinyinFuzzyFlag::Correction)) {
        return d->context_->ime()->correctionProfile();
    }
    return {};
}

size_t PinyinMatchState::partialLongWordLimit() const {
    FCITX_D();
    return d->context_->ime()->partialLongWordLimit();
}

void PinyinMatchState::setKeyCosts(KeyCosts costs) {
    FCITX_D();
    d->keyCosts_ = std::move(costs);
}

const PinyinMatchState::KeyCosts &PinyinMatchState::keyCosts() const {
    FCITX_D();
    return d->keyCosts_;
}

void PinyinMatchState::setKeyCostOffset(size_t offset) {
    FCITX_D();
    d->keyCostOffset_ = offset;
}

size_t PinyinMatchState::keyCostOffset() const {
    FCITX_D();
    return d->keyCostOffset_;
}

void PinyinMatchState::setCacheSize(size_t maxEntries) {
    FCITX_D();
    d->cacheSize_ = maxEntries > 0 ? maxEntries : 1;
    for (auto &entry : d->nodeCacheMap_) {
        entry.second.setCapacity(d->cacheSize_);
    }
    for (auto &entry : d->matchCacheMap_) {
        entry.second.setCapacity(d->cacheSize_);
    }
}

size_t PinyinMatchState::cacheSize() const {
    FCITX_D();
    return d->cacheSize_;
}

void PinyinMatchState::ensureCachesForTrie(const PinyinTrie *trie) {
    FCITX_D();
    if (!trie) {
        return;
    }
    d->nodeCacheMap_.try_emplace(trie, d->cacheSize_);
    d->matchCacheMap_.try_emplace(trie, d->cacheSize_);
}

void PinyinMatchState::discardDictionary(size_t idx) {
    FCITX_D();
    // zc fork: matchCacheMap_ stores shadow-filtered items across overrideOrder_,
    // so mutating one dictionary invalidates cached shadow results as well.
    d->matchCacheMap_.clear();
    d->nodeCacheMap_.erase(d->context_->ime()->dict()->trie(idx));
}
} // namespace libime
