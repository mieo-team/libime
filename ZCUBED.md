# ZCubed changes to libime

This is libime as used by the ZCubed input method for Android (https://zcubed.cn). It is based on
upstream commit `7b638a4`, the revision fcitx5-android 0.1.3 builds, and is distributed under the
same license, LGPL-2.1-or-later. Every change is a separate commit on the `zcubed` branch, and
changed code is marked `zc fork:` where it is not self-evident.

| Change | Files |
|---|---|
| Expand each segment graph node once (exponential walk on dense graphs) | `core/segmentgraph.cpp`, `pinyin/pinyindictionary.cpp` |
| `lookupWord` returns the stored cost, not its raw bits | `pinyin/pinyindictionary.cpp` |
| Per-keystroke correction costs (`PinyinContext::setKeyCosts`) with a 3-fuzzy slip prior (`PINYIN_KEY_CORRECTION_FUZZY_FACTOR`) | `pinyin/constants.h`, `pinyin/pinyincontext.*`, `pinyin/pinyinmatchstate*`, `pinyin/pinyindictionary.cpp` |
| Sub-dictionary override order (`PinyinDictionary::setOverrideOrder`) | `pinyin/pinyindictionary.*` |
| Nine-key input as a shuangpin profile (`ShuangpinBuiltinProfile::T9`) | `pinyin/shuangpinprofile.*`, `pinyin/pinyinencoder.cpp` |
| Two-key shuangpin from tables the caller gives (`ShuangpinProfile(const ShuangpinTables &)`; ZCubed passes Shoudao from its `spec/shuangpin/shoudao.json`, so key faces and decoder share one table) | `pinyin/shuangpinprofile.*` |
| Flat fuzzy (z/zh, c/ch, s/sh) and initial-only syllables weighed at 3 fuzzies | `pinyin/constants.h`, `pinyin/pinyindictionary.cpp` |
| One typing-error model: neighbour, dropped or extra letter, swapped letters (`typoedits.h`, flags `EditTypo`, `Transpose`); replaces the hand-written CommonTypo/AdvancedTypo tables except jv/qv/xv/yv | `pinyin/typoedits.*`, `pinyin/pinyincorrectionprofile.cpp`, `pinyin/pinyindata.cpp`, `pinyin/pinyinencoder.*`, `pinyin/pinyindictionary.cpp`, `pinyin/constants.h` |
| One-slip repair of a badly split input (`PinyinRepair`), ignoring deletions that only drop a bare initial from an abbreviation | `pinyin/pinyinrepair.*`, `pinyin/constants.h` |
| Language model mapped where it sits inside another file, e.g. an uncompressed APK entry (`StaticLanguageModelFile(file, offset, length)`), prediction table from another source (`setPredictionSource`); needs the KenLM change below | `core/languagemodel.*` |
| KenLM: read a binary model from a byte range of a larger file (`Config::file_offset`, `file_length`) | submodule `core/kenlm`: `lm/config.*`, `lm/binary_format.*`, `lm/model.cc` |
| Full pinyin and nine-key: a half-typed final before the end of the input weighed like an initial-only syllable; the last segment skips the pinyin-keyed match caches | `pinyin/constants.h`, `pinyin/pinyindictionary.cpp` |
| An initial-only syllable is expanded even when a key-corrected reading shares its initial (sh, zh, ch typed as abbreviations with key correction and flat fuzzy on; nine-key unchanged), and explicit finals it already covers at no lower cost are not walked again | `pinyin/pinyindictionary.cpp` |
| Abbreviation decoding: charge southern fuzzies (`L_N`/`F_H`/`L_R`) at 3 fuzzies on explicit finals and 8 fuzzies (`PINYIN_SOUTHERN_BARE_FUZZY_FACTOR`) on bare initials in full pinyin; ignore bogus non-exact `Zero/NG` and `Zero`-final fuzzy entries (`rg`/`lg` no longer swallowed as `ng`); track typing-error `isCorrection` and per-syllable `keyCorrectionMask` explicitly so `keyCostAdjustment` only adjusts true `Correction` syllables and gates consonant-to-vowel collapse on vowel-free pure abbreviations when `touchCost <= -0.15`; allow `zh/ch/sh -> z'h/c'h/s'h` and `ng -> n'g` splits under `Inner`; surface only top 4 2-char words at #2..#5 for bare `zh/ch/sh`; compute prefix `exactDistToEnd` and `bareToEnd` over non-correction edges only; skip `PinyinRepair` on vowel-free pure abbreviations | `pinyin/constants.h`, `pinyin/pinyinmatchstate_p.h`, `pinyin/pinyindictionary.cpp`, `pinyin/pinyinencoder.cpp`, `pinyin/pinyincontext.cpp`, `pinyin/pinyinrepair.cpp` |
| Sentence-start `<s>` LM state (`PinyinContext::setAtSentenceStart` / `atSentenceStart`) and `PinyinRepair::setContext`: start `PinyinContext::state()` from `beginState()` when `atSentenceStart_` is set, `contextWords_` is empty, and `beginSentence() != unknown()`; clear decode caches whenever context/selected offset changes to prevent dangling `WordNode*` states and stale `<s>` roots; value-initialize `LanguageModelPrivate` states | `core/languagemodel.cpp`, `pinyin/pinyincontext.*`, `pinyin/pinyinrepair.*` |
| Damped boundary scoring in `DecoderPrivate::transitionScore` (shared by `forwardSearch` & `backwardSearch`): right-boundary sink (`to() == nullptr`) uses `0.0F` for single-word paths and `0.30F * P(</s> \| w)` for multi-word paths when LM contains `</s>`; first-word `<s>` edge uses `0.45F * sBos + 0.55F * sNull` while keeping `sBos` output state for 3-gram context | `core/decoder.cpp` |
| Nine-key T9 profile: guard letter-to-digit mapping to ASCII `a-z` only and skip empty digit keys while keeping original letter keys | `pinyin/shuangpinprofile.cpp` |
| Opt-in pure abbreviation `Ca/Ce/Co` split (`PinyinFuzzyFlag::AbbrCvSplit`, off by default): when set, 3-16 letter inputs without `i/u/v` that cannot be segmented into full syllables add bare-initial + zero-initial split edges on two-letter `Ca/Ce/Co` syllables (e.g. `nha -> n'h'a`) | `pinyin/pinyinencoder.h`, `pinyin/pinyinencoder.cpp` |
| Two-word context prediction (`w1\tw2\|w3`) with independent per-tier quotas and BOS/EOS-clean prediction builder: `Prediction::predictWithScore` collects up to `max(2 * realMaxSize, 32)` top-scoring candidates independently from `w1\tw2\|` and `w2\|` plus `HistoryBigram` headroom before 3-gram scoring (100% compatible with legacy `.predict` files); `libime_prediction` filters `<unk>`/`<s>`/`</s>`, inserts deterministically, and adds opt-in `-c`/`-P` prefix-gated conditional-probability rescue and `-t`/`-g`/`-F` high-gain 3-gram context generation | `core/prediction.cpp`, `tools/libime_prediction.cpp` |

Building: the same as upstream. ZCubed compiles `src/libime/core` and `src/libime/pinyin` from this
tree with the Android NDK, against the boost and zstd builds of fcitx5-android/prebuilt and the
`libFcitx5Utils.so` shipped by fcitx5-android 0.1.3.
