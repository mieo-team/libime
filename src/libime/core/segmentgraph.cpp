/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "segmentgraph.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <queue>
#include <unordered_set>
#include <utility>
#include <vector>
#include <boost/range/combine.hpp>
#include <boost/tuple/tuple.hpp>

namespace libime {

struct SegmentGraphNodePairGreater {
    bool operator()(const std::pair<const SegmentGraphNode *,
                                    const SegmentGraphNode *> &lhs,
                    const std::pair<const SegmentGraphNode *,
                                    const SegmentGraphNode *> &rhs) const {
        return lhs.first->index() > rhs.first->index();
    }
};
struct SegmentGraphNodeGreater {
    bool operator()(const SegmentGraphNode *lhs,
                    const SegmentGraphNode *rhs) const {
        return lhs->index() > rhs->index();
    }
};

bool SegmentGraphBase::bfs(const SegmentGraphNode *from,
                           const SegmentGraphBFSCallback &callback) const {
    std::priority_queue<const SegmentGraphNode *,
                        std::vector<const SegmentGraphNode *>,
                        SegmentGraphNodeGreater>
        q;
    q.push(from);
    std::unordered_set<const SegmentGraphNode *> visited;
    while (!q.empty()) {
        const auto *node = q.top();
        q.pop();
        if (!visited.contains(node)) {
            visited.insert(node);
        } else {
            continue;
        }

        if (!callback(*this, node)) {
            return false;
        }
        for (const auto &next : node->nexts()) {
            q.push(&next);
        }
    }
    return true;
}

size_t SegmentGraph::check(const SegmentGraph &graph) const {
    std::priority_queue<
        std::pair<const SegmentGraphNode *, const SegmentGraphNode *>,
        std::vector<
            std::pair<const SegmentGraphNode *, const SegmentGraphNode *>>,
        SegmentGraphNodePairGreater>
        q;

    q.emplace(&start(), &graph.start());
    // Compare each node once; without this the queue holds one entry per path (exponential on
    // a dense graph such as nine-key's).
    std::unordered_set<const SegmentGraphNode *> compared;
    while (!q.empty()) {
        auto [old, now] = q.top();
        q.pop();
        if (!compared.insert(old).second) {
            continue;
        }
        assert(old->index() == now->index());
        const size_t deg = old->nextSize();
        if (deg != now->nextSize()) {
            return old->index();
        }
        if (deg == 0) {
            continue;
        }
        // zc fork: preserve nexts().front() invariant relied upon by
        // encodeOneUserPinyin (longest match first) and distanceToEnd.
        if (old->nexts().front().index() != now->nexts().front().index()) {
            return old->index();
        }

        bool orderedMatch = true;
        for (auto t : boost::combine(old->nexts(), now->nexts())) {
            const auto *nold = &boost::get<0>(t);
            const auto *nnow = &boost::get<1>(t);
            if (nold->index() != nnow->index() ||
                segment(*old, *nold) != graph.segment(*now, *nnow)) {
                orderedMatch = false;
                break;
            }
        }

        if (orderedMatch) {
            for (auto t : boost::combine(old->nexts(), now->nexts())) {
                q.emplace(&boost::get<0>(t), &boost::get<1>(t));
            }
            continue;
        }

        // zc fork: multi-pass fuzzy parsing can emit the identical outgoing
        // edge set (with identical front()) in a different secondary order
        // across adjacent keystrokes; compare index-sorted edge sets via a
        // small stack buffer before declaring mismatch.
        std::array<const SegmentGraphNode *, 16> oldStack{};
        std::array<const SegmentGraphNode *, 16> nowStack{};
        std::vector<const SegmentGraphNode *> oldHeap;
        std::vector<const SegmentGraphNode *> nowHeap;
        const SegmentGraphNode **oldPtr = oldStack.data();
        const SegmentGraphNode **nowPtr = nowStack.data();
        if (deg > oldStack.size()) {
            oldHeap.resize(deg);
            nowHeap.resize(deg);
            oldPtr = oldHeap.data();
            nowPtr = nowHeap.data();
        }
        size_t pos = 0;
        for (const auto &n : old->nexts()) {
            oldPtr[pos++] = &n;
        }
        pos = 0;
        for (const auto &n : now->nexts()) {
            nowPtr[pos++] = &n;
        }
        auto byIndex = [](const SegmentGraphNode *lhs,
                          const SegmentGraphNode *rhs) {
            return lhs->index() < rhs->index();
        };
        std::sort(oldPtr, oldPtr + deg, byIndex);
        std::sort(nowPtr, nowPtr + deg, byIndex);
        for (size_t k = 0; k < deg; ++k) {
            if (oldPtr[k]->index() != nowPtr[k]->index() ||
                segment(*old, *oldPtr[k]) != graph.segment(*now, *nowPtr[k])) {
                return old->index();
            }
        }
        for (size_t k = 0; k < deg; ++k) {
            q.emplace(oldPtr[k], nowPtr[k]);
        }
    }

    return end().index() + 1;
}

void SegmentGraph::merge(SegmentGraph &graph,
                         const DiscardCallback &discardCallback) {
    if (&graph == this) {
        return;
    }
    auto since = check(graph);
    std::unordered_set<const SegmentGraphNode *> nodeToDiscard;
    for (size_t i = 0; i < since; i++) {
        for (auto &node : mutableNodes(i)) {
            std::vector<SegmentGraphNode *> newNext;
            for (auto &next : node.mutableNexts()) {
                SegmentGraphNode *n;
                if (next.index() >= since) {
                    n = graph.graph_[next.index()].get();
                } else {
                    n = &next;
                }
                newNext.push_back(n);
            }
            while (node.nextSize()) {
                node.removeEdge(node.mutableNexts().front());
            }
            for (auto *n : newNext) {
                node.addEdge(*n);
            }
        }
        graph.graph_[i].reset();
    }

    mutableData() = graph.data();

    // these nodes will be discarded by resize()
    if (data().size() + 1 < graph_.size()) {
        for (size_t i = data().size() + 1; i < graph_.size(); i++) {
            for (const auto &node : nodes(i)) {
                nodeToDiscard.insert(&node);
            }
        }
    }

    resize(data().size() + 1);
    for (size_t i = since; i <= size(); i++) {
        for (const auto &node : nodes(i)) {
            nodeToDiscard.insert(&node);
        }
        std::swap(graph_[i], graph.graph_[i]);
        graph.graph_[i].reset();
    }

    if (discardCallback) {
        discardCallback(nodeToDiscard);
    }
}
} // namespace libime
