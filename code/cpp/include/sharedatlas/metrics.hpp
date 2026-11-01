#pragma once

#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "sharedatlas/distortion.hpp"
#include "sharedatlas/beam_search.hpp"
#include "sharedatlas/packer.hpp"
#include "sharedatlas/reuse.hpp"
#include "sharedatlas/orbit_graph.hpp"
#include "sharedatlas/search.hpp"
#include "sharedatlas/synchronized_merge.hpp"

namespace sharedatlas {

struct RuntimeMetrics {
    double preprocess = 0.0;
    double matching = 0.0;
    double parameterization = 0.0;
    double search = 0.0;
    double packing = 0.0;
    double total = 0.0;
};

struct MetricReport {
    std::string mesh_id;
    std::string method = "InitialCharts + Pack";
    int resolution = 1024;
    int input_texture_resolution = 1024;
    int atlas_width = 0;
    int atlas_height = 0;
    std::uint64_t allocated_atlas_pixels = 0;
    int gutter_px = 4;
    bool valid = false;
    double max_common_texel_scale = 0.0;
    double minimum_chart_texel_scale = 0.0;
    double maximum_chart_texel_scale = 0.0;
    bool adaptive_chart_scales = false;
    double effective_texel_density = 0.0;
    double paper_l2_stretch = 0.0;
    double paper_linf_stretch = 0.0;
    double output_to_input_texel_ratio = 0.0;
    double texture_compression_ratio = 0.0;
    std::uint64_t unique_stored_pixels = 0;
    double gutter_aware_occupancy = 0.0;
    double reuse_factor = 1.0;
    int physical_chart_count = 0;
    int canonical_chart_count = 0;
    double seam_length_raw = 0.0;
    double seam_length_normalized = 0.0;
    double symmetric_dirichlet_mean = 0.0;
    double conformal_p95 = 0.0;
    double conformal_max = 0.0;
    double area_stretch_p95 = 0.0;
    double area_stretch_max = 0.0;
    int flip_count = 0;
    std::uint64_t self_overlap_pixels = 0;
    std::uint64_t inter_chart_overlap_pixels = 0;
    std::uint64_t out_of_bounds_pixels = 0;
    int minimum_gutter_px = 0;
    RuntimeMetrics runtime_ms;
    double peak_memory_mb = 0.0;
};

struct EvaluationOptions {
    int resolution = 1024;
    int gutter_px = 4;
    double scale_search_relative_tolerance = 1e-3;
    int scale_search_max_iterations = 32;
    std::optional<std::filesystem::path> repeat_manifest;
    std::optional<int> merge_boundary_orbit;
    std::optional<std::vector<int>> merge_boundary_orbits;
    bool run_local_search = false;
    int local_search_max_iterations = 20;
    bool run_pareto_beam = false;
    int beam_width = 16;
    int beam_oracle_interval = 2;
    int beam_final_local_iterations = 20;
    bool beam_enable_merge_decisions = true;
    bool beam_enable_reuse_decisions = true;
    bool beam_enable_pareto_pruning = true;
    bool beam_enable_packing_feedback = true;
    bool beam_enable_final_local_refinement = true;
    bool initialize_may_share_as_shared = true;
    bool allow_quarter_turn_rotation = true;
    bool allow_free_rotation = false;
    int packing_multi_start_count = 8;
    PackingOracle packing_oracle = PackingOracle::Hybrid;
    bool run_unbounded_xatlas = false;
    bool run_silhouette_compaction = false;
    // TABI/FastAtlas evaluation protocol: retain the input chart sizes and
    // restrict the packing scale to at most the input size (scale 1).
    bool paper_l2_protocol = false;
    // Fixed-quality protocol: keep source UV sizes, pack at a fixed fraction
    // of the input texel scale, minimize W*H, and reject stretch violations.
    bool texture_size_protocol = false;
    int input_texture_resolution = 0;  // zero means `resolution`
    double fixed_input_texel_scale = 0.5;
    // Evaluate exactly fixed_input_texel_scale. In texture-size mode this is
    // the external full-metric frontier. In fixed-budget mode it is a certified
    // quality/phase refinement below the maximum feasible fill scale.
    bool single_texture_scale = false;
    // Permit a fixed, explicitly requested chart density above source density.
    // This is useful only when reuse reduces total canonical content; callers
    // remain responsible for enforcing a smaller final atlas budget.
    bool allow_density_increase = false;
    int texture_scale_steps = 64;
    double max_paper_l2_stretch = std::numeric_limits<double>::infinity();
    double max_paper_linf_stretch = std::numeric_limits<double>::infinity();
    bool adaptive_chart_scales = false;
    bool adaptive_only = false;
    std::vector<int> beam_candidate_merge_orbits;
    MergeConstraints merge_constraints;
};

struct ValidityDiagnostics {
    int degenerate_3d_count = 0;
    int degenerate_uv_count = 0;
    std::size_t geometric_self_overlap_pair_count = 0;
    double geometric_self_overlap_area = 0.0;
    bool scale_found_feasible = false;
    bool packer_feasible = false;
    bool raster_valid = false;
    bool conformal_within_limit = false;
    bool area_stretch_within_limit = false;
    bool paper_l2_within_limit = false;
    bool paper_linf_within_limit = false;
    bool reuse_uv_consistent = false;
    std::string packer_failure_reason;
    int attempted_atlas_count = 0;
    int attempted_width = 0;
    int attempted_height = 0;
    bool attempted_scale_preserved = false;
};

struct EvaluationArtifacts {
    MetricReport metrics;
    ValidityDiagnostics validity_diagnostics;
    std::optional<FinalUvLayout> final_uv_layout;
    RepeatModel repeat_model;
    OrbitGraph orbit_graph;
    std::vector<bool> share_decisions;
    std::optional<LocalSearchResult> local_search;
    std::optional<ParetoBeamResult> pareto_beam;
};

EvaluationArtifacts evaluate_mesh_with_artifacts(
    const std::filesystem::path& mesh_path, const EvaluationOptions& options);

MetricReport evaluate_mesh(const std::filesystem::path& mesh_path,
                           const EvaluationOptions& options);

double current_process_peak_memory_mb();

}  // namespace sharedatlas
