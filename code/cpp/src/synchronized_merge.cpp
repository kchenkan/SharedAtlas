#include "sharedatlas/synchronized_merge.hpp"

#include <algorithm>
#include <chrono>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "sharedatlas/distortion.hpp"
#include "sharedatlas/parameterization.hpp"
#include "sharedatlas/self_overlap.hpp"

namespace sharedatlas {
namespace {

std::vector<int> merged_patch_faces(const OrbitGraph& graph,
                                    const PatchBoundary& boundary) {
    std::vector<int> faces = graph.patches.at(
                                 static_cast<std::size_t>(boundary.patch_ids[0]))
                                 .faces;
    const std::vector<int>& second = graph.patches.at(
        static_cast<std::size_t>(boundary.patch_ids[1])).faces;
    faces.insert(faces.end(), second.begin(), second.end());
    std::sort(faces.begin(), faces.end());
    faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
    return faces;
}

class PatchDisjointSet {
public:
    explicit PatchDisjointSet(std::size_t count) : parent_(count), rank_(count, 0) {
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

std::string face_set_key(const std::vector<int>& faces) {
    std::ostringstream stream;
    for (const int face : faces) {
        stream << face << ',';
    }
    return stream.str();
}

}  // namespace

bool boundary_orbit_is_merged(const ChartTopology& topology,
                              const OrbitGraph& graph,
                              int boundary_orbit_id) {
    if (boundary_orbit_id < 0 ||
        boundary_orbit_id >= static_cast<int>(graph.boundary_orbits.size())) {
        return false;
    }
    const BoundaryOrbit& orbit = graph.boundary_orbits.at(
        static_cast<std::size_t>(boundary_orbit_id));
    for (const int boundary_id : orbit.physical_boundary_ids) {
        const PatchBoundary& boundary =
            graph.boundaries.at(static_cast<std::size_t>(boundary_id));
        const std::vector<int> faces = merged_patch_faces(graph, boundary);
        if (faces.empty()) {
            return false;
        }
        const int chart = topology.triangle_chart_ids.at(
            static_cast<std::size_t>(faces.front()));
        for (const int face : faces) {
            if (topology.triangle_chart_ids.at(static_cast<std::size_t>(face)) != chart) {
                return false;
            }
        }
    }
    return true;
}

bool boundary_orbit_is_retained(const ChartTopology& topology,
                                const OrbitGraph& graph,
                                int boundary_orbit_id) {
    if (boundary_orbit_id < 0 ||
        boundary_orbit_id >= static_cast<int>(graph.boundary_orbits.size())) {
        return false;
    }
    const BoundaryOrbit& orbit = graph.boundary_orbits.at(
        static_cast<std::size_t>(boundary_orbit_id));
    for (const int boundary_id : orbit.physical_boundary_ids) {
        const PatchBoundary& boundary =
            graph.boundaries.at(static_cast<std::size_t>(boundary_id));
        const int face_a = graph.patches.at(
                               static_cast<std::size_t>(boundary.patch_ids[0]))
                               .faces.front();
        const int face_b = graph.patches.at(
                               static_cast<std::size_t>(boundary.patch_ids[1]))
                               .faces.front();
        if (topology.triangle_chart_ids.at(static_cast<std::size_t>(face_a)) ==
            topology.triangle_chart_ids.at(static_cast<std::size_t>(face_b))) {
            return false;
        }
    }
    return true;
}

SynchronizedMergeResult apply_synchronized_merge(
    const Mesh& original_mesh, const RepeatModel& repeats,
    const OrbitGraph& graph, int boundary_orbit_id,
    const MergeConstraints& constraints) {
    return apply_synchronized_merge_set(original_mesh, repeats, graph,
                                        {boundary_orbit_id}, constraints);
}

SynchronizedMergeResult apply_synchronized_merge_set(
    const Mesh& original_mesh, const RepeatModel& repeats,
    const OrbitGraph& graph, const std::vector<int>& merged_boundary_orbit_ids,
    const MergeConstraints& constraints, ParameterizationCache* cache,
    const std::vector<bool>& shared_repeat_groups,
    bool preserve_input_uv_area) {
    SynchronizedMergeResult result;
    if (!(constraints.max_conformal_stretch >= 1.0) ||
        !(constraints.max_normalized_area_stretch >= 1.0)) {
        result.failure_reason = "Merge distortion limits must be at least 1";
        return result;
    }

    try {
        if (!shared_repeat_groups.empty() &&
            shared_repeat_groups.size() != repeats.groups.size()) {
            result.failure_reason =
                "Share-decision count does not match repeat groups";
            return result;
        }
        std::set<int> merged_orbits;
        for (const int orbit_id : merged_boundary_orbit_ids) {
            if (orbit_id < 0 ||
                orbit_id >= static_cast<int>(graph.boundary_orbits.size())) {
                result.failure_reason = "Boundary orbit ID is out of range";
                return result;
            }
            if (!merged_orbits.insert(orbit_id).second) {
                result.failure_reason = "Merged boundary orbit IDs must be unique";
                return result;
            }
        }
        Mesh working = transfer_canonical_uvs(
            original_mesh, repeats, shared_repeat_groups);
        std::unordered_set<int> member_components;
        for (std::size_t group_index = 0;
             group_index < repeats.groups.size(); ++group_index) {
            if (!shared_repeat_groups.empty() &&
                !shared_repeat_groups[group_index]) {
                continue;
            }
            const RepeatGroup& group = repeats.groups[group_index];
            for (const RepeatMember& member : group.members) {
                member_components.insert(member.component_id);
            }
        }

        PatchDisjointSet patch_sets(graph.patches.size());
        std::set<int> affected;
        for (const int orbit_id : merged_orbits) {
            const BoundaryOrbit& orbit = graph.boundary_orbits.at(
                static_cast<std::size_t>(orbit_id));
            for (const int boundary_id : orbit.physical_boundary_ids) {
                const PatchBoundary& boundary =
                    graph.boundaries.at(static_cast<std::size_t>(boundary_id));
                patch_sets.unite(static_cast<std::size_t>(boundary.patch_ids[0]),
                                 static_cast<std::size_t>(boundary.patch_ids[1]));
                const std::vector<int> faces = merged_patch_faces(graph, boundary);
                affected.insert(faces.begin(), faces.end());
            }
        }
        result.affected_faces.assign(affected.begin(), affected.end());

        std::map<std::pair<int, std::size_t>, std::vector<int>> final_patch_sets;
        for (const AtomicPatch& patch : graph.patches) {
            final_patch_sets[{patch.component_id,
                              patch_sets.find(static_cast<std::size_t>(patch.id))}]
                .push_back(patch.id);
        }
        for (const auto& [component_and_root, patch_ids] : final_patch_sets) {
            const int component = component_and_root.first;
            if (patch_ids.size() < 2 || member_components.contains(component)) {
                continue;
            }
            std::vector<int> faces;
            for (const int patch_id : patch_ids) {
                const auto& patch_faces =
                    graph.patches.at(static_cast<std::size_t>(patch_id)).faces;
                faces.insert(faces.end(), patch_faces.begin(), patch_faces.end());
            }
            std::sort(faces.begin(), faces.end());
            faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
            const std::string key = face_set_key(faces);
            ParameterizationResult parameterization;
            bool cached = false;
            if (cache != nullptr) {
                const auto iterator = cache->entries.find(key);
                if (iterator != cache->entries.end()) {
                    parameterization = iterator->second;
                    ++cache->hits;
                    cached = true;
                }
            }
            const auto parameterization_start = std::chrono::steady_clock::now();
            if (!cached) {
                parameterization = parameterize_chart_lscm(working, faces);
                if (cache != nullptr) {
                    cache->entries.emplace(key, parameterization);
                    ++cache->misses;
                }
                result.parameterization_time_ms +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - parameterization_start)
                        .count();
            }
            if (!parameterization.valid) {
                result.failure_reason = "Parameterization failed: " +
                                        parameterization.failure_reason;
                return result;
            }
            if (preserve_input_uv_area) {
                double input_uv_area = 0.0;
                for (const int face : faces) {
                    input_uv_area += std::abs(triangle_signed_area_uv(
                        working, static_cast<std::size_t>(face)));
                }
                double parameterized_uv_area = 0.0;
                std::unordered_map<int, std::size_t> parameterized_vertex;
                parameterized_vertex.reserve(
                    parameterization.vertices.size());
                for (std::size_t local = 0;
                     local < parameterization.vertices.size(); ++local) {
                    parameterized_vertex.emplace(
                        parameterization.vertices[local], local);
                }
                for (const int face : faces) {
                    const Triangle& triangle = working.triangles.at(
                        static_cast<std::size_t>(face));
                    const Eigen::Vector2d& a = parameterization.uv.at(
                        parameterized_vertex.at(triangle.position_indices[0]));
                    const Eigen::Vector2d& b = parameterization.uv.at(
                        parameterized_vertex.at(triangle.position_indices[1]));
                    const Eigen::Vector2d& c = parameterization.uv.at(
                        parameterized_vertex.at(triangle.position_indices[2]));
                    parameterized_uv_area += 0.5 * std::abs(
                        (b - a).x() * (c - a).y() -
                        (b - a).y() * (c - a).x());
                }
                if (!(input_uv_area > 1e-14) ||
                    !(parameterized_uv_area > 1e-14)) {
                    result.failure_reason =
                        "Cannot preserve a zero-area input UV chart";
                    return result;
                }
                const double uv_scale =
                    std::sqrt(input_uv_area / parameterized_uv_area);
                ParameterizationResult area_preserved = parameterization;
                for (Eigen::Vector2d& uv : area_preserved.uv) {
                    uv *= uv_scale;
                }
                apply_parameterization(working, faces, area_preserved);
            } else {
                apply_parameterization(working, faces, parameterization);
            }
        }

        working = transfer_canonical_uvs(
            working, repeats, shared_repeat_groups);
        const ChartTopology merged_topology = extract_uv_charts(working);
        for (const BoundaryOrbit& orbit : graph.boundary_orbits) {
            if (merged_orbits.contains(orbit.id)) {
                if (!boundary_orbit_is_merged(merged_topology, graph, orbit.id)) {
                    result.failure_reason =
                        "Synchronized merge did not remove every corresponding boundary";
                    return result;
                }
            } else if (!boundary_orbit_is_retained(merged_topology, graph, orbit.id)) {
                result.failure_reason =
                    "Merge state removed a boundary orbit not selected for merging";
                return result;
            }
        }

        const DistortionSummary distortion =
            compute_distortion(working, merged_topology);
        for (const int face : result.affected_faces) {
            const TriangleDistortion& triangle =
                distortion.triangles.at(static_cast<std::size_t>(face));
            if (triangle.degenerate_3d || triangle.degenerate_uv) {
                result.failure_reason =
                    "Merged chart contains a degenerate triangle";
                return result;
            }
            if (triangle.flipped) {
                result.failure_reason = "Merged chart contains a flipped triangle";
                return result;
            }
            if (triangle.conformal_stretch > constraints.max_conformal_stretch) {
                result.failure_reason =
                    "Merged chart exceeds the conformal-stretch limit";
                return result;
            }
            if (triangle.normalized_area_stretch >
                constraints.max_normalized_area_stretch) {
                result.failure_reason =
                    "Merged chart exceeds the normalized-area-stretch limit";
                return result;
            }
        }
        const SelfOverlapResult overlap =
            detect_self_overlap(working, merged_topology);
        if (!overlap.overlapping_triangle_pairs.empty()) {
            result.failure_reason = "Merged chart has positive-area UV self-overlap";
            return result;
        }

        result.valid = true;
        result.mesh = std::move(working);
        result.topology = merged_topology;
    } catch (const std::exception& error) {
        result.failure_reason = error.what();
    }
    return result;
}

}  // namespace sharedatlas
