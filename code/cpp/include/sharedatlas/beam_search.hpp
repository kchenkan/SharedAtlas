#pragma once

#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "sharedatlas/search.hpp"

namespace sharedatlas {

struct BeamProxyMetrics {
    double unique_canonical_area = 0.0;
    double estimated_dilated_area = 0.0;
    double obb_waste = 0.0;
    double storage_proxy = 0.0;
    double seam_length_raw = 0.0;
    double conformal_max = 0.0;
    double area_stretch_max = 0.0;
    int physical_chart_count = 0;
    int canonical_chart_count = 0;
};

struct ParetoBeamOptions {
    int resolution = 1024;
    int gutter_px = 4;
    int beam_width = 16;
    int oracle_interval = 2;
    int final_local_iterations = 20;
    double scale_search_relative_tolerance = 1e-3;
    int scale_search_max_iterations = 32;
    bool enable_merge_decisions = true;
    bool enable_reuse_decisions = true;
    bool enable_pareto_pruning = true;
    bool enable_packing_feedback = true;
    bool enable_final_local_refinement = true;
    bool initialize_may_share_as_shared = true;
    bool allow_quarter_turn_rotation = true;
    bool allow_free_rotation = false;
    int packing_multi_start_count = 8;
    PackingOracle packing_oracle = PackingOracle::Hybrid;
    bool run_unbounded_xatlas = false;
    bool run_silhouette_compaction = false;
    bool normalize_chart_areas = true;
    bool minimize_texture_size = false;
    int input_texture_resolution = 1024;
    double fixed_input_texel_scale = 0.5;
    int texture_scale_steps = 64;
    double max_paper_l2_stretch = std::numeric_limits<double>::infinity();
    double max_paper_linf_stretch = std::numeric_limits<double>::infinity();
    bool adaptive_chart_scales = false;
    // Empty means every boundary orbit. A non-empty list bounds the M4 merge
    // dimensions without forcing any listed orbit to be merged.
    std::vector<int> candidate_merge_orbits;
    MergeConstraints merge_constraints;
};

struct BeamStateSnapshot {
    SearchState state;
    BeamProxyMetrics proxy;
    bool packing_oracle_evaluated = false;
};

struct BeamDepthRecord {
    int depth = 0;
    std::string decision_kind;
    int decision_id = -1;
    int generated_count = 0;
    int valid_count = 0;
    int pareto_count = 0;
    int retained_count = 0;
    int packing_oracle_evaluations = 0;
    std::vector<BeamStateSnapshot> retained_states;
};

struct ParetoBeamResult {
    bool valid = false;
    SearchState initial_state;
    SearchState beam_best_state;
    SearchState best_state;
    std::optional<SearchState> certified_unshared_fallback_state;
    bool unshared_fallback_selected = false;
    bool beam_terminated_early = false;
    std::string beam_termination_reason;
    Mesh best_mesh;
    ReusePackingContext best_context;
    MaxScaleResult best_scale;
    std::vector<BeamDepthRecord> depths;
    std::optional<LocalSearchResult> local_refinement;
    int generated_state_count = 0;
    int valid_proxy_state_count = 0;
    int packing_oracle_evaluation_count = 0;
    int reused_proxy_state_count = 0;
    int reused_packing_certificate_count = 0;
    int certified_fallback_reinsertion_count = 0;
    int pareto_rescue_evaluation_count = 0;
    int parameterization_cache_hits = 0;
    int parameterization_cache_misses = 0;
    double parameterization_time_ms = 0.0;
    double accumulated_packer_time_ms = 0.0;
    std::string failure_reason;
};

ParetoBeamResult run_hierarchical_pareto_beam_search(
    const Mesh& original_mesh, const RepeatModel& repeats,
    const OrbitGraph& graph, const ParetoBeamOptions& options = {});

void write_beam_search_log(const ParetoBeamResult& result,
                           const RepeatModel& repeats,
                           const ParetoBeamOptions& options,
                           const std::filesystem::path& path);

}  // namespace sharedatlas
