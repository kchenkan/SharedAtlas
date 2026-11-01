#include "sharedatlas/topology.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace sharedatlas {
namespace {

struct EdgeKey {
    int low = -1;
    int high = -1;

    bool operator==(const EdgeKey&) const = default;
};

struct EdgeKeyHash {
    std::size_t operator()(const EdgeKey& key) const noexcept {
        return (static_cast<std::size_t>(static_cast<unsigned int>(key.low)) << 32U) ^
               static_cast<std::size_t>(static_cast<unsigned int>(key.high));
    }
};

struct EdgeUse {
    std::size_t triangle = 0;
    int uv_at_low = -1;
    int uv_at_high = -1;
};

class DisjointSet {
public:
    explicit DisjointSet(std::size_t count) : parent_(count), rank_(count, 0) {
        std::iota(parent_.begin(), parent_.end(), std::size_t{0});
    }

    std::size_t find(std::size_t value) {
        if (parent_[value] != value) {
            parent_[value] = find(parent_[value]);
        }
        return parent_[value];
    }

    void unite(std::size_t a, std::size_t b) {
        a = find(a);
        b = find(b);
        if (a == b) {
            return;
        }
        if (rank_[a] < rank_[b]) {
            std::swap(a, b);
        }
        parent_[b] = a;
        if (rank_[a] == rank_[b]) {
            ++rank_[a];
        }
    }

private:
    std::vector<std::size_t> parent_;
    std::vector<int> rank_;
};

}  // namespace

ChartTopology extract_uv_charts(const Mesh& mesh) {
    if (mesh.triangles.empty()) {
        throw std::invalid_argument("Cannot extract UV charts from an empty mesh");
    }

    std::unordered_map<EdgeKey, std::vector<EdgeUse>, EdgeKeyHash> edges;
    edges.reserve(mesh.triangles.size() * 3);
    for (std::size_t triangle_index = 0; triangle_index < mesh.triangles.size();
         ++triangle_index) {
        const Triangle& triangle = mesh.triangles[triangle_index];
        for (int local_edge = 0; local_edge < 3; ++local_edge) {
            const int next = (local_edge + 1) % 3;
            const int a = triangle.position_indices[static_cast<std::size_t>(local_edge)];
            const int b = triangle.position_indices[static_cast<std::size_t>(next)];
            if (a == b) {
                throw std::runtime_error("Triangle " + std::to_string(triangle_index) +
                                         " contains a zero-length topological edge");
            }
            const int uv_a = triangle.texcoord_indices[static_cast<std::size_t>(local_edge)];
            const int uv_b = triangle.texcoord_indices[static_cast<std::size_t>(next)];
            EdgeKey key{std::min(a, b), std::max(a, b)};
            EdgeUse use;
            use.triangle = triangle_index;
            if (a < b) {
                use.uv_at_low = uv_a;
                use.uv_at_high = uv_b;
            } else {
                use.uv_at_low = uv_b;
                use.uv_at_high = uv_a;
            }
            auto& uses = edges[key];
            uses.push_back(use);
            if (uses.size() > 2) {
                throw std::runtime_error("Non-manifold edge between position indices " +
                                         std::to_string(key.low) + " and " +
                                         std::to_string(key.high));
            }
        }
    }

    DisjointSet sets(mesh.triangles.size());
    ChartTopology result;
    for (const auto& [key, uses] : edges) {
        if (uses.size() != 2) {
            continue;
        }
        const bool continuous = uses[0].uv_at_low == uses[1].uv_at_low &&
                                uses[0].uv_at_high == uses[1].uv_at_high;
        if (continuous) {
            sets.unite(uses[0].triangle, uses[1].triangle);
        } else {
            const double length =
                (mesh.positions.at(key.high) - mesh.positions.at(key.low)).norm();
            result.seams.push_back(
                SeamEdge{{key.low, key.high}, {uses[0].triangle, uses[1].triangle}, length});
            result.seam_length_raw += length;
        }
    }

    std::unordered_map<std::size_t, int> root_to_chart;
    result.triangle_chart_ids.resize(mesh.triangles.size());
    for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
        const std::size_t root = sets.find(i);
        auto [iterator, inserted] =
            root_to_chart.emplace(root, static_cast<int>(root_to_chart.size()));
        result.triangle_chart_ids[i] = iterator->second;
        (void)inserted;
    }
    result.chart_count = static_cast<int>(root_to_chart.size());

    const double surface_area = total_surface_area(mesh);
    if (!(surface_area > 0.0) || !std::isfinite(surface_area)) {
        throw std::runtime_error("Mesh has zero or non-finite total surface area");
    }
    result.seam_length_normalized = result.seam_length_raw / std::sqrt(surface_area);
    return result;
}

}  // namespace sharedatlas

