/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "prediction.h"
#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>
#include <fcitx-utils/macros.h>
#include "datrie.h"
#include "historybigram.h"
#include "languagemodel.h"

namespace libime {

class PredictionPrivate {
public:
    const LanguageModel *model_ = nullptr;
    const HistoryBigram *bigram_ = nullptr;
};

Prediction::Prediction() : d_ptr(std::make_unique<PredictionPrivate>()) {}

Prediction::~Prediction() = default;

void Prediction::setLanguageModel(const LanguageModel *model) {
    FCITX_D();
    d->model_ = model;
}

void Prediction::setHistoryBigram(const HistoryBigram *bigram) {
    FCITX_D();
    d->bigram_ = bigram;
}

const LanguageModel *Prediction::model() const {
    FCITX_D();
    return d->model_;
}

const HistoryBigram *Prediction::historyBigram() const {
    FCITX_D();
    return d->bigram_;
}

std::vector<std::string>
Prediction::predict(const std::vector<std::string> &sentence,
                    size_t realMaxSize) {
    FCITX_D();
    if (!d->model_) {
        return {};
    }

    State state = d->model_->nullState();
    State outState;
    std::vector<WordNode> nodes;
    nodes.reserve(sentence.size());
    for (const auto &word : sentence) {
        auto idx = d->model_->index(word);
        nodes.emplace_back(word, idx);
        d->model_->score(state, nodes.back(), outState);
        state = outState;
    }
    return predict(state, sentence, realMaxSize);
}

std::vector<std::pair<std::string, float>>
Prediction::predictWithScore(const State &state,
                             const std::vector<std::string> &sentence,
                             size_t realMaxSize) {
    FCITX_D();
    if (!d->model_) {
        return {};
    }
    // Search more get less.
    size_t maxSize = realMaxSize * 2;
    std::unordered_set<std::string> words;

    if (auto file = d->model_->languageModelFile()) {
        const auto &trie = file->predictionTrie();
        // zc fork: query two-word context "w1\tw2|" and single-word "w2|" with
        // independent per-tier quotas. Because DATrie::foreach enumerates keys
        // in byte-lexicographic order rather than score order, scan the prefix
        // bucket and retain the top tierCap (max(maxSize, 32)) entries by
        // stored trie score before 3-gram re-ranking; skip special markers.
        const size_t tierCap =
            maxSize > 0 ? std::max<size_t>(maxSize, 32) : 0;
        auto collect = [&trie, &words, tierCap](const std::string &prefix) {
            std::vector<std::pair<std::string, float>> tierItems;
            trie.foreach(prefix,
                         [&trie, &tierItems](DATrie<float>::value_type val,
                                             size_t len,
                                             DATrie<float>::position_type pos) {
                             std::string buf;
                             trie.suffix(buf, len, pos);
                             if (!buf.empty() && buf != "<unk>" &&
                                 buf != "<s>" && buf != "</s>") {
                                 tierItems.emplace_back(std::move(buf), val);
                             }
                             return true;
                         });
            if (tierCap > 0 && tierItems.size() > tierCap) {
                std::partial_sort(
                    tierItems.begin(), tierItems.begin() + tierCap,
                    tierItems.end(), [](const auto &lhs, const auto &rhs) {
                        if (lhs.second != rhs.second) {
                            return lhs.second > rhs.second;
                        }
                        return lhs.first < rhs.first;
                    });
                tierItems.resize(tierCap);
            }
            for (auto &item : tierItems) {
                words.emplace(std::move(item.first));
            }
        };
        if (sentence.size() >= 2 && !sentence[sentence.size() - 2].empty() &&
            !sentence.back().empty()) {
            std::string biSearch;
            biSearch.reserve(sentence[sentence.size() - 2].size() +
                             sentence.back().size() + 2);
            biSearch.append(sentence[sentence.size() - 2]);
            biSearch.push_back('\t');
            biSearch.append(sentence.back());
            biSearch.push_back('|');
            collect(biSearch);
        }
        std::string search = "<unk>";
        if (!sentence.empty()) {
            search = sentence.back();
        }
        search += "|";
        collect(search);
    }

    if (d->bigram_) {
        const size_t historyCap =
            maxSize > 0 ? words.size() + std::max<size_t>(maxSize, 32) : 0;
        d->bigram_->fillPredict(words, sentence, historyCap);
    }

    std::vector<std::pair<std::string, float>> temps;
    for (auto word : words) {
        auto score = d->model_->singleWordScore(state, word);
        temps.emplace_back(std::move(word), score);
    }
    std::sort(temps.begin(), temps.end(), [](auto &lhs, auto &rhs) {
        if (lhs.second != rhs.second) {
            return lhs.second > rhs.second;
        }
        return lhs.first < rhs.first;
    });

    if (realMaxSize && temps.size() > realMaxSize) {
        temps.resize(realMaxSize);
    }
    return temps;
}

std::vector<std::string>
Prediction::predict(const State &state,
                    const std::vector<std::string> &sentence,
                    size_t realMaxSize) {

    auto temps = predictWithScore(state, sentence, realMaxSize);
    std::vector<std::string> result;
    result.reserve(temps.size());
    for (auto &temp : temps) {
        result.emplace_back(std::move(temp.first));
    }
    return result;
}

} // namespace libime
