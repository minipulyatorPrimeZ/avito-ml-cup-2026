#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

extern "C" {
void add_candidates(uint32_t* out, int64_t stride, int origin, int nfeeds,
                    const int32_t* days, const uint32_t* lens,
                    const int32_t* items, const int8_t* targets, const int16_t* positions) {
    int64_t row = 0;
    for (int f = 0; f < nfeeds; ++f) {
        auto* day = out + (days[f] - origin) * stride * 3;
        for (uint32_t i = 0; i < lens[f]; ++i, ++row) {
            auto* item = day + int64_t(items[row]) * 3;
            ++item[0];
            item[1] += targets[row];
            item[2] += positions[row];
        }
    }
}

void add_histories(uint32_t* out, uint32_t* categories, int64_t stride,
                   int origin, int nfeeds, const int32_t* days, const uint32_t* lens,
                   const int32_t* items, const int8_t* cats, const int8_t* types, bool dense) {
    int64_t row = 0;
    for (int f = 0; f < nfeeds; ++f) {
        auto* day = out + (days[f] - origin) * stride * (dense ? 1 : 6);
        auto* category_day = categories ? categories + (days[f] - origin) * 256 * 6 : nullptr;
        for (uint32_t i = 0; i < lens[f]; ++i, ++row) {
            if (items[row] < 0) continue;
            if (dense) {
                ++day[items[row]];
                continue;
            }
            int event = types[row] >= 1 && types[row] <= 4 ? types[row] : 5;
            auto* item = day + int64_t(items[row]) * 6;
            ++item[0];
            ++item[event];
            if (category_day) {
                auto* cat = category_day + (int(cats[row]) + 128) * 6;
                ++cat[0];
                ++cat[event];
            }
        }
    }
}
}

struct UserSources {
    int64_t user_count;
    const int64_t* user_ends;
    const int32_t* by_user;
    const int32_t* days;
    const uint8_t* sparse;
    const int64_t* cand_off;
    const int64_t* hist_off;
    const int32_t* candidates;
    const int8_t* targets;
    const int16_t* positions;
    const int32_t* history;
    const int8_t* events;
};

static uint64_t pair_key(int32_t left, int32_t right) {
    return (uint64_t(uint32_t(left)) << 32) | uint32_t(right);
}

extern "C" void query_features(float* covis, uint32_t* own, int nfeeds,
                                const uint32_t* lengths, const uint32_t* hist_lengths,
                                const int32_t* items, const int32_t* histories,
                                const int32_t* users, int day, int nanchors,
                                const int32_t* anchors, const uint32_t* offsets,
                                const int32_t* neighbors, const float* weights,
                                int32_t* row_by_item, const UserSources* source,
                                float pair_scale, bool allow_future) {
    int32_t row = 0;
    int64_t hist = 0;
    std::unordered_map<uint64_t, uint32_t> own_pairs;
    std::unordered_set<int32_t> wanted_anchors;
    constexpr uint32_t units[] = {0, 6, 3, 2};
    for (int f = 0; f < nfeeds; ++f) {
        for (uint32_t j = 0; j < lengths[f]; ++j)
            row_by_item[items[row + j]] = row + j + 1;
        own_pairs.clear();
        wanted_anchors.clear();
        int32_t user = users[f];
        if (allow_future && user > 0 && user < source->user_count) {
            for (int64_t p = source->user_ends[user]; p < source->user_ends[user + 1]; ++p) {
                int32_t sf = source->by_user[p];
                if (source->days[sf] < day + 4) continue;
                for (int64_t k = source->cand_off[sf]; k < source->cand_off[sf + 1]; ++k) {
                    int c = row_by_item[source->candidates[k]];
                    if (!c) continue;
                    auto* item = own + int64_t(c - 1) * 10;
                    ++item[0];
                    item[1] += source->targets[k];
                    item[2] += source->positions[k];
                }
                bool is_sparse = source->sparse[sf];
                if (is_sparse && wanted_anchors.empty())
                    wanted_anchors.insert(histories + hist, histories + hist + hist_lengths[f]);
                int64_t end = source->hist_off[sf + 1];
                for (int64_t k = source->hist_off[sf]; k < end; ++k) {
                    int32_t x = source->history[k];
                    if (x < 0) continue;
                    int r = row_by_item[x];
                    if (r) {
                        auto* item = own + int64_t(r - 1) * 10;
                        ++item[9];
                        if (is_sparse) {
                            int et = source->events[k];
                            ++item[3];
                            ++item[3 + (et >= 1 && et <= 4 ? et : 5)];
                        }
                    }
                    if (!is_sparse) continue;
                    bool anchor_x = wanted_anchors.count(x);
                    for (int d = 1; d <= 3 && k + d < end; ++d) {
                        int32_t y = source->history[k + d];
                        if (y < 0 || y == x) continue;
                        if (anchor_x && row_by_item[y]) own_pairs[pair_key(x, y)] += units[d];
                        if (r && wanted_anchors.count(y)) own_pairs[pair_key(y, x)] += units[d];
                    }
                }
            }
        }
        for (uint32_t j = 0; j < hist_lengths[f]; ++j) {
            if (!nanchors) break;
            int32_t id = histories[hist + j];
            const auto* a = std::lower_bound(anchors, anchors + nanchors, id);
            if (a == anchors + nanchors || *a != id) continue;
            int32_t i = a - anchors;
            for (uint32_t k = offsets[i]; k < offsets[i + 1]; ++k) {
                int r = row_by_item[neighbors[k]];
                if (!r) continue;
                auto* values = covis + int64_t(r - 1) * 4;
                float w = weights[k];
                if (!own_pairs.empty()) {
                    auto own_weight = own_pairs.find(pair_key(id, neighbors[k]));
                    if (own_weight != own_pairs.end())
                        w = std::max(0.f, w - own_weight->second * pair_scale);
                }
                values[0] += w;
                values[1] = std::max(values[1], w);
                if (j < 10) {
                    values[2] += w;
                    values[3] = std::max(values[3], w);
                }
            }
        }
        for (uint32_t j = 0; j < lengths[f]; ++j) row_by_item[items[row + j]] = 0;
        row += lengths[f];
        hist += hist_lengths[f];
    }
}
