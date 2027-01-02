#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>
#include <stdexcept>

#include <xxhash.h>

#include "sequence.hpp"

using Hash = std::uint64_t;
using Prefix = std::optional<Hash>;

inline Hash hash_block(
    Prefix prev,
    const int* ids,
    int n
) {
    std::vector<Hash> data;

    data.reserve(n + 1);

    if (prev) {
        data.push_back(*prev);
    }

    data.insert(
        data.end(),
        ids,
        ids + n
    );

    return XXH64(
        data.data(),
        data.size() * sizeof(Hash),
        0
    );
}

class PrefixCache {
private:
    struct Entry {
        Prefix hash;
        std::vector<int> tokens;
    };

    int size;

    std::vector<Entry> entries;

    std::unordered_map<Hash, int> index;

public:
    PrefixCache(
        int count,
        int block_size
    ) : size(block_size) {
        if (count < 0 || size <= 0) {
            throw std::invalid_argument(
                "cache size"
            );
        }

        entries.resize(count);
    }

    void erase(int id) {
        auto& e = entries.at(id);

        if (!e.hash) {
            return;
        }

        auto it = index.find(*e.hash);

        if (it != index.end() &&
            it->second == id) {
            index.erase(it);
        }

        e.hash.reset();
        e.tokens.clear();
    }

    Hash publish(
        int id,
        Prefix prev,
        const int* ids
    ) {
        Hash h = hash_block(
            prev,
            ids,
            size
        );

        erase(id);

        auto& e = entries.at(id);

        e.tokens.assign(
            ids,
            ids + size
        );

        e.hash = h;

        index[h] = id;

        return h;
    }

    std::vector<int> lookup(
        const Sequence& s
    ) const {
        std::vector<int> hits;

        Prefix prev;

        const auto& ids = s.token_ids;

        for (
            std::size_t i = 0;
            i + size < ids.size();
            i += size
        ) {
            auto p = ids.data() + i;

            Hash h = hash_block(
                prev,
                p,
                size
            );

            auto it = index.find(h);

            if (it == index.end()) {
                break;
            }

            const auto& t =
                entries.at(it->second).tokens;

            if (!std::equal(
                t.begin(),
                t.end(),
                p
            )) {
                break;
            }

            hits.push_back(it->second);

            prev = h;
        }

        return hits;
    }

    Prefix hash_of(int id) const {
        return entries.at(id).hash;
    }
};