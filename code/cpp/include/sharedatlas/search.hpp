#pragma once

#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "sharedatlas/orbit_graph.hpp"
#include "sharedatlas/packer.hpp"
#include "sharedatlas/reuse.hpp"
#include "sharedatlas/synchronized_merge.hpp"

namespace sharedatlas {

enum class SearchMoveType {
    Merge,
    Restore,
    Share,
    Unshare,
    Recanonicalize,
};

struct LocalSearchOptions {
    int resolution = 1024;
    int gutter_px = 4;
    int max_iterations = 20;
    double scale_search_relative_tolerance = 1e-3;
    int scale_search_max_iterations = 32;
    bool enable_merge_moves = true;
    bool enable_reuse_moves = true;
    bool initialize_may_share_as_shared = true;
    bool allow_quarter_turn_rotation = true;
    bool allow_free_rotation = false;
    int packing_multi_start_count = 8;
    PackingOracle packing_oracle = PackingOracle::Hybrid;
    bool run_unbounded_xatlas = false;
    bool run_silhouette_compaction = false;
    bool normalize_chart_areas = true;
    // Fixed-quality texture-reduction protocol. Source chart scale is retained,
    // a prescribed fraction of the input texel scale is packed, and allocated
    // atlas area is minimized under hard Sander stretch bounds.
    bool minimize_texture_size = false;
    int input_texture_resolution = 1024;
    double fixed_input_texel_scale = 0.5;  // minimum searched relative scale
    int texture_scale_steps = 64;
    double max_paper_l2_stretch = std::numeric_limits<double>::infinity();
    double max_paper_linf_stretch = std::numeric_limits<double>::infinity();
    bool adaptive_chart_scales = false;
    MergeConstraints merge_constraints;
};

struct SearchState {
    std::vector<int> merged_boundary_orbits;
    std::vector<bool> shared_repeat_groups;
    std::vector<int> canonical_repeat_components;
    double paper_l2_stretch = 0.0;
    double paper_linf_stretch = 0.0;
    double max_common_texel_scale = 0.0;
    double gutter_aware_occupancy = 0.0;
    std::uint64_t allocated_atlas_pixels = 0;
    double seam_length_raw = 0.0;
    int physical_chart_count = 0;
    int canonical_chart_count = 0;
    double reuse_factor = 1.0;
};

struct SearchMoveRecord {
    int iteration = 0;
    SearchMoveType move = SearchMoveType::Merge;
    int target_id = -1;
    int target_component_id = -1;
    bool candidate_valid = false;
    bool accepted = false;
    double before_paper_l2 = 0.0;
    double candidate_paper_l2 = 0.0;
    double before_paper_linf = 0.0;
    double candidate_paper_linf = 0.0;
    double before_scale = 0.0;
    double candidate_scale = 0.0;
    double before_occupancy = 0.0;
    double candidate_occupancy = 0.0;
    std::uint64_t before_allocated_atlas_pixels = 0;
    std::uint64_t candidate_allocated_atlas_pixels = 0;
    double before_seam_length = 0.0;
    double candidate_seam_length = 0.0;
    int before_physical_charts = 0;
    int candidate_physical_charts = 0;
    int before_canonical_charts = 0;
    int candidate_canonical_charts = 0;
    std::string reason;
};

struct LocalSearchResult {
    bool valid = false;
    SearchState initial_state;
    SearchState best_state;
    Mesh best_mesh;
    ReusePackingContext best_context;
    MaxScaleResult best_scale;
    std::vector<SearchMoveRecord> moves;
    int accepted_move_count = 0;
    int completed_iterations = 0;
    int parameterization_cache_hits = 0;
    int parameterization_cache_misses = 0;
    double parameterization_time_ms = 0.0;
    double accumulated_packer_time_ms = 0.0;
    std::string failure_reason;
};

// Greedy best-improvement search. Every neighbor is rebuilt from the original
// atomic patches and scored by the independently certified finite-resolution
// result. World-area-normalized runs maximize common texel scale. Fixed-input
// paper-protocol runs minimize Sander L2 stretch first. Texture-reduction runs
// minimize allocated atlas area under hard L2/Linf limits. Remaining fields
// provide deterministic lexicographic tie breaks.
LocalSearchResult run_packing_aware_local_search(
    const Mesh& original_mesh, const RepeatModel& repeats,
    const OrbitGraph& graph, const LocalSearchOptions& options = {});

LocalSearchResult run_packing_aware_local_search_from_state(
    const Mesh& original_mesh, const RepeatModel& repeats,
    const OrbitGraph& graph, const std::vector<int>& merged_boundary_orbits,
    const std::vector<bool>& shared_repeat_groups,
    const LocalSearchOptions& options = {},
    const std::vector<int>& canonical_repeat_components = {});

const char* search_move_type_name(SearchMoveType move);

void write_search_log(const LocalSearchResult& result,
                      const RepeatModel& repeats,
                      const LocalSearchOptions& options,
                      const std::filesystem::path& path);

}  // namespace sharedatlas
