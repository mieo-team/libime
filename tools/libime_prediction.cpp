/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <unistd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#include <fcitx-utils/log.h>
#include <fcitx-utils/macros.h>
#include <fcitx-utils/stringutils.h>
#include "libime/core/constants.h"
#include "libime/core/datrie.h"
#include "libime/core/languagemodel.h"
#include "libime/core/lattice.h"

namespace {

// zc fork: options for BOS/EOS-clean bigram/trigram prediction table generation.
struct ParseOptions {
    float filter =
        std::log10(libime::DEFAULT_LANGUAGE_MODEL_UNKNOWN_PROBABILITY_PENALTY) +
        1;
    unsigned long maxSize = 15;
    bool hasCondFilter = false;
    float condFilter = -2.2F;
    float minPrefixScore = -5.65F;
    unsigned long trigramMaxSize = 0;
    float minGain = 0.40F;
    bool hasTrigramFilter = false;
    float trigramFilter = 0.0F;
};

using GroupedMap =
    std::unordered_map<std::string, std::unordered_map<std::string, float>>;

void usage(const char *argv0) {
    std::cout
        << "Usage: " << argv0
        << " [-f <score>] [-s <maxSize>] [-c <condScore>] [-P <minPrefixScore>]"
           " [-t <triMaxSize>] [-g <minGain>] [-F <triScore>]"
           " <model.lm> <source.arpa> <dest>\n"
        << " -d <source.lm.predict> <dest>\n"
        << " -f: Set 2-gram joint score filter\n"
        << " -s: Set max number of predictions per 1-word context\n"
        << " -c: Rescue in-vocab 2-grams with log10 P(w2|w1) > condScore\n"
        << " -P: Min unigram log10 P(w1) required for -c rescue (default -5.65)\n"
        << " -t: Enable 2-word context (w1\\tw2|w3) from 3-grams with max size\n"
        << " -g: Min log10 conditional gain P(w3|w1,w2)-P(w3|w2) (default 0.4)\n"
        << " -F: Set 3-gram joint score filter (default: -f minus 0.5)\n"
        << " -h: Show this help\n";
}

bool isInvalidPredictToken(std::string_view tok) {
    return tok.empty() || tok == "<unk>" || tok == "<s>" || tok == "</s>" ||
           tok.find('|') != std::string_view::npos ||
           tok.find('\t') != std::string_view::npos;
}

size_t splitWhitespaceTokens(std::string_view line,
                             std::array<std::string_view, 5> &out) {
    size_t count = 0;
    size_t pos = 0;
    const size_t n = line.size();
    while (pos < n && count < out.size()) {
        pos = line.find_first_not_of(FCITX_WHITESPACE, pos);
        if (pos == std::string_view::npos) {
            break;
        }
        size_t end = line.find_first_of(FCITX_WHITESPACE, pos);
        if (end == std::string_view::npos) {
            end = n;
        }
        out[count++] = line.substr(pos, end - pos);
        pos = end;
    }
    return count;
}

void insertGroupedDeterministic(libime::DATrie<float> &trie,
                                const GroupedMap &grouped,
                                unsigned long maxPerContext) {
    std::vector<const std::string *> keys;
    keys.reserve(grouped.size());
    for (const auto &entry : grouped) {
        keys.push_back(&entry.first);
    }
    std::ranges::sort(keys, [](const std::string *a, const std::string *b) {
        return *a < *b;
    });
    for (const std::string *ctxKey : keys) {
        const auto &bucket = grouped.at(*ctxKey);
        std::vector<std::pair<std::string, float>> result(bucket.begin(),
                                                          bucket.end());
        std::ranges::sort(result, [](const auto &lhs, const auto &rhs) {
            if (lhs.second != rhs.second) {
                return lhs.second > rhs.second;
            }
            return lhs.first < rhs.first;
        });
        if (maxPerContext > 0 && result.size() > maxPerContext) {
            result.resize(maxPerContext);
        }
        for (const auto &cand : result) {
            trie.set(*ctxKey + "|" + cand.first, cand.second);
        }
    }
}

int parse(const char *modelFile, const char *arpa, const char *output,
          const ParseOptions &opts) {
    using namespace libime;
    LanguageModel model(modelFile);
    DATrie<float> trie;

    std::ifstream fin;
    std::istream *in;
    if (std::string_view(arpa) == "-") {
        in = &std::cin;
    } else {
        fin.open(arpa, std::ios::in | std::ios::binary);
        if (!fin) {
            std::cerr << "Error: Failed to open input file: " << arpa << '\n';
            return 1;
        }
        in = &fin;
    }

    const float trigramFilter =
        opts.hasTrigramFilter ? opts.trigramFilter : (opts.filter - 0.5F);
    std::string lineBuf;
    GroupedMap word;
    GroupedMap trigramWord;
    int grams = -1;
    try {
        while (!in->eof()) {
            if (!std::getline(*in, lineBuf)) {
                break;
            }

            auto line = fcitx::stringutils::trimView(lineBuf);
            if (line.empty()) {
                continue;
            }

            if (line == "\\2-grams:") {
                grams = 2;
                continue;
            }

            if (line == "\\3-grams:") {
                if (opts.trigramMaxSize == 0) {
                    break;
                }
                grams = 3;
                continue;
            }

            if (line == "\\end\\" ||
                (grams >= 2 && line.size() > 2 && line.front() == '\\' &&
                 line.back() == ':')) {
                break;
            }

            if (grams < 0) {
                continue;
            }
            std::array<std::string_view, 5> tokens{};
            const size_t tokenCount = splitWhitespaceTokens(line, tokens);

            if (tokenCount < static_cast<size_t>(grams) + 1) {
                continue;
            }
            // zc fork: exclude <unk>, <s>, </s>, and key delimiters (|, \t).
            bool badToken = false;
            for (int i = 1; i <= grams; ++i) {
                if (isInvalidPredictToken(tokens[i])) {
                    badToken = true;
                    break;
                }
            }
            if (badToken) {
                continue;
            }

            if (grams == 2) {
                const std::string_view w1 = tokens[1];
                const std::string_view w2 = tokens[2];
                const WordIndex idx1 = model.index(w1);
                const WordNode n1(w1, idx1);
                const WordNode n2(w2, model.index(w2));
                State st1;
                State st2;
                const float p1 = model.score(model.nullState(), n1, st1);
                const float p2 = model.score(st1, n2, st2);
                const float s = p1 + p2;
                bool rescued = false;
                if (s <= opts.filter && opts.hasCondFilter &&
                    !model.isUnknown(idx1, w1) &&
                    !model.isUnknown(n2.idx(), w2)) {
                    State uniDummy;
                    if (p1 >= opts.minPrefixScore && p2 > opts.condFilter) {
                        const float p2Uni =
                            model.score(model.nullState(), n2, uniDummy);
                        rescued = (p2 - p2Uni) >= 0.60F;
                    } else if (p1 >= opts.minPrefixScore - 0.55F &&
                               p2 > std::max(opts.condFilter, -1.62F)) {
                        const float p2Uni =
                            model.score(model.nullState(), n2, uniDummy);
                        rescued = (p2 - p2Uni) >= 3.30F;
                    }
                }
                if (s > opts.filter || rescued) {
                    auto [it, inserted] =
                        word[std::string(w1)].emplace(std::string(w2), s);
                    if (!inserted && s > it->second) {
                        it->second = s;
                    }
                }
            } else if (grams == 3) {
                const std::string_view w1 = tokens[1];
                const std::string_view w2 = tokens[2];
                const std::string_view w3 = tokens[3];
                const WordIndex idx1 = model.index(w1);
                const WordIndex idx2 = model.index(w2);
                const WordIndex idx3 = model.index(w3);
                if (model.isUnknown(idx1, w1) || model.isUnknown(idx2, w2) ||
                    model.isUnknown(idx3, w3)) {
                    continue;
                }
                const WordNode n1(w1, idx1);
                const WordNode n2(w2, idx2);
                const WordNode n3(w3, idx3);
                State st1;
                State st12;
                State st2;
                State dummy;
                const float p1 = model.score(model.nullState(), n1, st1);
                const float p2_1 = model.score(st1, n2, st12);
                const float p3_12 = model.score(st12, n3, dummy);
                model.score(model.nullState(), n2, st2);
                const float p3_2 = model.score(st2, n3, dummy);
                const float s3 = p1 + p2_1 + p3_12;
                if (s3 > trigramFilter && (p3_12 - p3_2) >= opts.minGain) {
                    std::string ctxKey;
                    ctxKey.reserve(w1.size() + 1 + w2.size());
                    ctxKey.append(w1);
                    ctxKey.push_back('\t');
                    ctxKey.append(w2);
                    auto [it, inserted] =
                        trigramWord[std::move(ctxKey)].emplace(std::string(w3),
                                                               s3);
                    if (!inserted && s3 > it->second) {
                        it->second = s3;
                    }
                }
            }
        }

        insertGroupedDeterministic(trie, word, opts.maxSize);
        if (opts.trigramMaxSize > 0) {
            insertGroupedDeterministic(trie, trigramWord, opts.trigramMaxSize);
        }
    } catch (const std::exception &e) {
        std::cerr << "Exception happened when parsing input file " << arpa
                  << ": " << e.what() << '\n';
        return 1;
    }

    std::cerr << "Memory: " << trie.mem_size()
              << " Number of entries: " << trie.size();

    std::ofstream fout;
    std::ostream *out;
    if (std::string_view(output) == "-") {
        out = &std::cout;
    } else {
        fout.open(output, std::ios::out | std::ios::binary);
        if (!fout) {
            std::cerr << "Error: Failed to open output file: " << output
                      << '\n';
            return 1;
        }
        out = &fout;
    }
    try {
        trie.save(*out);
    } catch (const std::exception &e) {
        std::cerr << "Exception happened when saving data to output file "
                  << output << ": " << e.what() << '\n';
        return 1;
    }
    return 0;
}

int dump(const char *input, const char *output) {
    using namespace libime;
    std::ifstream fin;
    std::istream *in;
    if (std::string_view(input) == "-") {
        in = &std::cin;
    } else {
        fin.open(input, std::ios::in | std::ios::binary);
        if (!fin) {
            std::cerr << "Error: Failed to open input file: " << input << '\n';
            return 1;
        }
        in = &fin;
    }

    DATrie<float> trie;
    try {
        trie.load(*in);
    } catch (const std::exception &e) {
        std::cerr << "Exception happened when loading input file " << input
                  << ": " << e.what() << '\n';
        return 1;
    }

    std::ofstream fout;
    std::ostream *out;
    if (std::string_view(output) == "-") {
        out = &std::cout;
    } else {
        fout.open(output, std::ios::out | std::ios::binary);
        if (!fout) {
            std::cerr << "Error: Failed to open output file: " << output
                      << '\n';
            return 1;
        }
        out = &fout;
    }
    try {
        trie.foreach([out, &trie](float value, size_t len, uint64_t pos) {
            std::string s;
            trie.suffix(s, len, pos);
            *out << s << " " << value << '\n';
            return true;
        });
    } catch (const std::exception &e) {
        std::cerr << "Exception happened when dumping data to output file "
                  << output << ": " << e.what() << '\n';
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char *argv[]) {
    int c;
    ParseOptions opts;
    bool doDump = false;
    while ((c = getopt(argc, argv, "df:s:c:P:t:g:F:h")) != -1) {
        switch (c) {
        case 'd':
            doDump = true;
            break;
        case 'f':
            opts.filter = std::stof(optarg);
            break;
        case 's':
            opts.maxSize = std::stoul(optarg);
            break;
        case 'c':
            opts.hasCondFilter = true;
            opts.condFilter = std::stof(optarg);
            break;
        case 'P':
            opts.minPrefixScore = std::stof(optarg);
            break;
        case 't':
            opts.trigramMaxSize = std::stoul(optarg);
            break;
        case 'g':
            opts.minGain = std::stof(optarg);
            break;
        case 'F':
            opts.hasTrigramFilter = true;
            opts.trigramFilter = std::stof(optarg);
            break;
        case 'h':
            usage(argv[0]);
            return 0;
        default:
            usage(argv[0]);
            return 1;
        }
    }

    if (doDump) {
        if (optind + 1 >= argc) {
            usage(argv[0]);
            return 1;
        }
        return dump(argv[optind], argv[optind + 1]);
    }
    if (optind + 2 >= argc) {
        usage(argv[0]);
        return 1;
    }
    return parse(argv[optind], argv[optind + 1], argv[optind + 2], opts);
}
