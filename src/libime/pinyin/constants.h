/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_CONSTANTS_H_
#define _FCITX_LIBIME_PINYIN_CONSTANTS_H_

namespace libime {
constexpr float PINYIN_DISTANCE_PENALTY_FACTOR = 1.8;
constexpr int PINYIN_ADVACNED_TYPO_FUZZY_FACTOR = 5;
constexpr int PINYIN_CORRECTION_FUZZY_FACTOR = 10;
// zc fork: prior (in fuzzies) added to TouchModel's log-likelihood ratio
// log10 P(touch|intended) - log10 P(touch|typed) in keyCostAdjustment. TouchModel supplies only
// spatial likelihood, which approaches 0 near a key border even though KeyboardView already
// expanded valid next-letter hitboxes; adding a 3-fuzzy slip prior turns it into posterior
// log-odds, stopping in-key jitter from collapsing abbreviated initials into CV syllables
// (sj->si, gs->ge, smqk->smqi) and gaining +5 top-1 on real300 (s=0.22).
constexpr int PINYIN_KEY_CORRECTION_FUZZY_FACTOR = 3;
// zc fork: one missing or extra letter (PinyinFuzzyFlag::EditTypo).
constexpr int PINYIN_EDIT_TYPO_FUZZY_FACTOR = 10;
// zc fork: z/zh, c/ch, s/sh each cost this many fuzzies instead of sharing one
// with every other fuzzy flag. At 1 the flat fuzzy broke 24 of 1088 correctly
// typed sentences; at 3 it breaks 2 and keeps 99% of what it corrects.
constexpr int PINYIN_FLAT_FUZZY_FACTOR = 3;
// zc fork: l/n, f/h, l/r each cost this many fuzzies on explicit-final syllables
// (fa/ha, nan/lan, ren/len), matching flat fuzzy scale.
constexpr int PINYIN_SOUTHERN_FUZZY_FACTOR = 3;
// zc fork: l/n, f/h, l/r on a bare-initial syllable in 26-key full pinyin.
// Charging 8 fuzzies (-2.408 log10) keeps southern fuzzy as a fallback without
// letting high-frequency written f*/l* words (发布/分别/方便/发表/良好/开发)
// bury exact abbreviations (hb->好吧, nh->你好, kh->开会).
constexpr int PINYIN_SOUTHERN_BARE_FUZZY_FACTOR = 8;
// zc fork: a syllable typed as its initial only. At 1 a mistyped last letter was
// read as one more abbreviated character; 3 corrects more swaps and omissions
// without losing mixed abbreviations, 5 starts to.
constexpr int PINYIN_INITIAL_ONLY_FUZZY_FACTOR = 3;
// zc fork: a half-typed final before the end of a full-pinyin or nine-key input
// (64426 read as min'gan, 敏感 0.015 ahead of 你好 at the shared single fuzzy) costs as much as a
// syllable typed as its initial; the last syllable is still being typed and keeps
// the shared fuzzy. Typed key by key, 3 gains 48 first choices in 3000 common words
// and loses 1 (4265494 now 好记性, a better-scoring path the old pruning hid), and
// gains 9 of the first 255 sentences with none lost; 5 and 7 gain a few more words
// but would weigh half a final above the bare initial.
constexpr int PINYIN_T9_INNER_PARTIAL_FUZZY_FACTOR = 3;
// zc fork: two neighbouring letters swapped (PinyinFuzzyFlag::Transpose). Against the
// hand-written swap tables it replaces: 5 breaks a correctly typed word (gezia read as zai)
// and 13 omissions, 7 breaks none and nets +29 swapped words in 3000, 10 loses the common
// swaps (hsi, gne) to an initial-only split.
constexpr int PINYIN_TRANSPOSE_FUZZY_FACTOR = 7;
// zc fork: log10 penalty for decoding a one-edit repair (PinyinRepair) instead of the input.
// 3 corrects about 100 more swaps in 3000 words but breaks 17 omissions; 4 breaks 6, 2 breaks 100.
constexpr float PINYIN_REPAIR_PENALTY = 4;
} // namespace libime

#endif // _FCITX_LIBIME_PINYIN_CONSTANTS_H_
