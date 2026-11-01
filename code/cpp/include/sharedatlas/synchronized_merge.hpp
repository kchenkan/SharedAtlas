#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "sharedatlas/orbit_graph.hpp"
#include "sharedatlas/parameterization.hpp"

namespace sharedatlas {

struct MergeConstraints {
    double max_conformal_stretch = 10.0;
    double max_normalized_area_stretch = 10.0;
};

struct SynchronizedMergeResult {
    bool valid = false;
    Mesh mesh;
    ChartTopology topology;
    std::vector<int> affected_faces;
    double parameterization_time_ms = 0.0;
    std::string failure_reason;
};

struct ParameterizationCache {
    std::unordered_map<std::string, ParameterizationResult> entries;
    int hits = 0;
    int misses = 0;
};

// Removes one boundary orbit. Canonical/unique representatives are
// reparameterized, exact members inherit the canonical result, and all
// corresponding physical boundaries are checked to have disappeared.
SynchronizedMergeResult apply_synchronized_merge(
    const Mesh& original_mesh, const RepeatModel& repeats,
    const OrbitGraph& graph, int boundary_orbit_id,
    const MergeConstraints& constraints = {});

SynchronizedMergeResult apply_synchronized_merge_set(
    const Mesh& original_mesh, const RepeatModel& repeats,
    const OrbitGraph& graph, const std::vector<int>& merged_boundary_orbit_ids,
    const MergeConstraints& constraints = {},
    ParameterizationCache* cache = nullptr,
    const std::vector<bool>& shared_repeat_groups = {},
    bool preserve_input_uv_area = false);

bool boundary_orbit_is_merged(const ChartTopology& topology,
                              const OrbitGraph& graph,
                              int boundary_orbit_id);

bool boundary_orbit_is_retained(const ChartTopology& topology,
                                const OrbitGraph& graph,
                                int boundary_orbit_id);

}  // namespace sharedatlas
