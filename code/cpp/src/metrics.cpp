#include "sharedatlas/metrics.hpp"

#include <chrono>
#include <cmath>
#include <stdexcept>

#include "sharedatlas/mesh.hpp"
#include "sharedatlas/self_overlap.hpp"
#include "sharedatlas/topology.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace sharedatlas {

double current_process_peak_memory_mb() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        throw std::runtime_error("GetProcessMemoryInfo failed");
    }
    return static_cast<double>(counters.PeakWorkingSetSize) / (1024.0 * 1024.0);
#else
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        throw std::runtime_error("getrusage failed");
    }
#if defined(__APPLE__)
    return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
    return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
#endif
}

EvaluationArtifacts evaluate_mesh_with_artifacts(
    const std::filesystem::path& mesh_path, const EvaluationOptions& options) {
    const int input_texture_resolution =
        options.input_texture_resolution > 0
            ? options.input_texture_resolution
            : options.resolution;
    if (options.resolution <= 0) {
        throw std::invalid_argument("Resolution must be positive");
    }
    if (options.gutter_px < 0) {
        throw std::invalid_argument("Gutter cannot be negative");
    }
    if (input_texture_resolution <= 0 ||
        !(options.fixed_input_texel_scale > 0.0) ||
        (options.texture_size_protocol &&
         options.fixed_input_texel_scale > 1.0 &&
         !(options.allow_density_increase &&
           options.single_texture_scale &&
           !options.adaptive_chart_scales)) ||
        options.texture_scale_steps <= 0 ||
        !(options.max_paper_l2_stretch > 0.0) ||
        !(options.max_paper_linf_stretch > 0.0)) {
        throw std::invalid_argument("Texture-quality options are invalid");
    }
    if (options.paper_l2_protocol && options.texture_size_protocol) {
        throw std::invalid_argument(
            "Paper max-quality and texture-size protocols are mutually exclusive");
    }
    if (options.texture_size_protocol &&
        (!std::isfinite(options.max_paper_l2_stretch) ||
         !std::isfinite(options.max_paper_linf_stretch))) {
        throw std::invalid_argument(
            "Texture-size protocol requires finite --max-paper-l2 and "
            "--max-paper-linf bounds");
    }
    if (options.local_search_max_iterations < 0) {
        throw std::invalid_argument(
            "Local-search iteration limit cannot be negative");
    }
    if (options.beam_width <= 0 || options.beam_oracle_interval < 0 ||
        options.beam_final_local_iterations < 0 ||
        options.packing_multi_start_count <= 0) {
        throw std::invalid_argument("Pareto-beam limits are invalid");
    }
    if (options.merge_boundary_orbit.has_value() &&
        options.merge_boundary_orbits.has_value()) {
        throw std::invalid_argument(
            "A fixed merge must use either one orbit or an orbit set");
    }
    const bool has_fixed_merge = options.merge_boundary_orbit.has_value() ||
                                 options.merge_boundary_orbits.has_value();
    const int optimizer_count = static_cast<int>(options.run_local_search) +
                                static_cast<int>(options.run_pareto_beam) +
                                static_cast<int>(has_fixed_merge);
    if (optimizer_count > 1) {
        throw std::invalid_argument(
            "Local search, Pareto beam, and a fixed merge are mutually exclusive");
    }
    if (options.single_texture_scale && optimizer_count > 0) {
        throw std::invalid_argument(
            "--single-texture-scale currently supports direct atlas evaluation only");
    }
    if (options.adaptive_only && optimizer_count > 0) {
        throw std::invalid_argument(
            "--adaptive-only currently supports direct atlas evaluation only");
    }
    const auto total_start = std::chrono::steady_clock::now();
    const auto preprocess_start = total_start;
    const Mesh mesh = load_obj(mesh_path);
    RepeatModel repeats;
    double matching_time_ms = 0.0;
    if (options.repeat_manifest.has_value()) {
        const auto matching_start = std::chrono::steady_clock::now();
        repeats = load_repeat_manifest(*options.repeat_manifest, mesh);
        matching_time_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - matching_start)
                               .count();
    } else {
        repeats.components = extract_mesh_components(mesh);
    }
    const Mesh canonicalized_mesh = transfer_canonical_uvs(mesh, repeats);
    const ChartTopology initial_topology = extract_uv_charts(canonicalized_mesh);
    const OrbitGraph orbit_graph =
        build_orbit_graph(canonicalized_mesh, initial_topology, repeats);
    const auto preprocess_end = std::chrono::steady_clock::now();

    Mesh evaluation_mesh = mesh;
    std::vector<bool> share_decisions = default_share_decisions(repeats);
    if (!options.initialize_may_share_as_shared) {
        for (std::size_t index = 0; index < repeats.groups.size(); ++index) {
            if (repeats.groups[index].permission == ReusePermission::MayShare) {
                share_decisions[index] = false;
            }
        }
    }
    double parameterization_time_ms = 0.0;
    double accumulated_packer_time_ms = 0.0;
    std::optional<LocalSearchResult> local_search;
    std::optional<ParetoBeamResult> pareto_beam;
    std::optional<ReusePackingContext> selected_context;
    std::optional<MaxScaleResult> selected_scale;

    const auto search_start = preprocess_end;
    if (options.run_pareto_beam) {
        ParetoBeamOptions beam_options;
        beam_options.resolution = options.resolution;
        beam_options.gutter_px = options.gutter_px;
        beam_options.beam_width = options.beam_width;
        beam_options.oracle_interval = options.beam_oracle_interval;
        beam_options.final_local_iterations =
            options.beam_final_local_iterations;
        beam_options.scale_search_relative_tolerance =
            options.scale_search_relative_tolerance;
        beam_options.scale_search_max_iterations =
            options.scale_search_max_iterations;
        beam_options.enable_merge_decisions =
            options.beam_enable_merge_decisions;
        beam_options.enable_reuse_decisions =
            options.beam_enable_reuse_decisions;
        beam_options.enable_pareto_pruning =
            options.beam_enable_pareto_pruning;
        beam_options.enable_packing_feedback =
            options.beam_enable_packing_feedback;
        beam_options.enable_final_local_refinement =
            options.beam_enable_final_local_refinement;
        beam_options.initialize_may_share_as_shared =
            options.initialize_may_share_as_shared;
        beam_options.allow_quarter_turn_rotation =
            options.allow_quarter_turn_rotation;
        beam_options.allow_free_rotation = options.allow_free_rotation;
        beam_options.packing_multi_start_count =
            options.packing_multi_start_count;
        beam_options.packing_oracle = options.packing_oracle;
        beam_options.run_unbounded_xatlas = options.run_unbounded_xatlas;
        beam_options.run_silhouette_compaction =
            options.run_silhouette_compaction;
        beam_options.normalize_chart_areas =
            !(options.paper_l2_protocol || options.texture_size_protocol);
        beam_options.minimize_texture_size = options.texture_size_protocol;
        beam_options.input_texture_resolution = input_texture_resolution;
        beam_options.fixed_input_texel_scale =
            options.fixed_input_texel_scale;
        beam_options.texture_scale_steps = options.texture_scale_steps;
        beam_options.max_paper_l2_stretch = options.max_paper_l2_stretch;
        beam_options.max_paper_linf_stretch = options.max_paper_linf_stretch;
        beam_options.adaptive_chart_scales = options.adaptive_chart_scales;
        beam_options.candidate_merge_orbits =
            options.beam_candidate_merge_orbits;
        beam_options.merge_constraints = options.merge_constraints;
        pareto_beam = run_hierarchical_pareto_beam_search(
            mesh, repeats, orbit_graph, beam_options);
        if (!pareto_beam->valid) {
            throw std::runtime_error("Hierarchical Pareto beam failed: " +
                                     pareto_beam->failure_reason);
        }
        evaluation_mesh = pareto_beam->best_mesh;
        share_decisions = pareto_beam->best_state.shared_repeat_groups;
        parameterization_time_ms = pareto_beam->parameterization_time_ms;
        accumulated_packer_time_ms =
            pareto_beam->accumulated_packer_time_ms;
        selected_context = pareto_beam->best_context;
        selected_scale = pareto_beam->best_scale;
    } else if (options.run_local_search) {
        LocalSearchOptions search_options;
        search_options.resolution = options.resolution;
        search_options.gutter_px = options.gutter_px;
        search_options.max_iterations = options.local_search_max_iterations;
        search_options.scale_search_relative_tolerance =
            options.scale_search_relative_tolerance;
        search_options.scale_search_max_iterations =
            options.scale_search_max_iterations;
        search_options.enable_merge_moves =
            options.beam_enable_merge_decisions;
        search_options.enable_reuse_moves =
            options.beam_enable_reuse_decisions;
        search_options.initialize_may_share_as_shared =
            options.initialize_may_share_as_shared;
        search_options.allow_quarter_turn_rotation =
            options.allow_quarter_turn_rotation;
        search_options.allow_free_rotation = options.allow_free_rotation;
        search_options.packing_multi_start_count =
            options.packing_multi_start_count;
        search_options.packing_oracle = options.packing_oracle;
        search_options.run_unbounded_xatlas = options.run_unbounded_xatlas;
        search_options.run_silhouette_compaction =
            options.run_silhouette_compaction;
        search_options.normalize_chart_areas =
            !(options.paper_l2_protocol || options.texture_size_protocol);
        search_options.minimize_texture_size = options.texture_size_protocol;
        search_options.input_texture_resolution = input_texture_resolution;
        search_options.fixed_input_texel_scale =
            options.fixed_input_texel_scale;
        search_options.texture_scale_steps = options.texture_scale_steps;
        search_options.max_paper_l2_stretch = options.max_paper_l2_stretch;
        search_options.max_paper_linf_stretch =
            options.max_paper_linf_stretch;
        search_options.adaptive_chart_scales = options.adaptive_chart_scales;
        search_options.merge_constraints = options.merge_constraints;
        local_search = run_packing_aware_local_search(
            mesh, repeats, orbit_graph, search_options);
        if (!local_search->valid) {
            throw std::runtime_error("Packing-aware local search failed: " +
                                     local_search->failure_reason);
        }
        evaluation_mesh = local_search->best_mesh;
        share_decisions = local_search->best_state.shared_repeat_groups;
        parameterization_time_ms = local_search->parameterization_time_ms;
        accumulated_packer_time_ms =
            local_search->accumulated_packer_time_ms;
        selected_context = local_search->best_context;
        selected_scale = local_search->best_scale;
    } else if (has_fixed_merge) {
        const std::vector<int> selected_orbits =
            options.merge_boundary_orbits.has_value()
                ? *options.merge_boundary_orbits
                : std::vector<int>{*options.merge_boundary_orbit};
        const SynchronizedMergeResult merge = apply_synchronized_merge_set(
            mesh, repeats, orbit_graph, selected_orbits,
            options.merge_constraints, nullptr, share_decisions,
            options.paper_l2_protocol || options.texture_size_protocol);
        if (!merge.valid) {
            throw std::runtime_error("Synchronized merge rejected: " +
                                     merge.failure_reason);
        }
        evaluation_mesh = merge.mesh;
        parameterization_time_ms = merge.parameterization_time_ms;
    }
    ReusePackingContext reuse_context = selected_context.has_value()
                                             ? std::move(*selected_context)
                                             : prepare_reuse_packing(
                                                   evaluation_mesh, repeats,
                                                   share_decisions,
                                                   !(options.paper_l2_protocol ||
                                                     options.texture_size_protocol));
    if (options.paper_l2_protocol && !selected_scale.has_value()) {
        // Fixed-budget evaluation asks how much sampling quality each packing
        // can retain in the same declared canvas.  Source-UV mode preserves
        // chart shapes and relative scales, but it must not cap the common
        // scale at one source texel per output texel: doing so leaves arbitrary
        // blank canvas on sparse source atlases and no longer maximizes quality
        // at the fixed budget. Texture-size mode normally keeps the cap; an
        // explicit fixed density increase is evaluated below as a single
        // bounded candidate and remains subject to the caller's total-texel
        // and image-quality acceptance gates.
        reuse_context.canonical_packing_input.cap_texel_scale_to_resolution =
            false;
        reuse_context.canonical_packing_input.discrete_scale_steps = 0;
    }
    MaxScaleResult scale;
    if (selected_scale.has_value()) {
        // Search already used the complete packing/density oracle. Reuse that
        // certificate and recheck the exported geometry and paper metrics
        // below; a deterministic duplicate pack adds cost but no evidence.
        scale = std::move(*selected_scale);
    } else if (options.texture_size_protocol) {
        TextureQualityPackingOptions quality_options;
        quality_options.atlas_resolution = options.resolution;
        quality_options.input_texture_resolution = input_texture_resolution;
        quality_options.gutter_px = options.gutter_px;
        quality_options.minimum_input_texel_scale =
            options.fixed_input_texel_scale;
        quality_options.evaluate_minimum_scale_only =
            options.single_texture_scale;
        quality_options.scale_steps = options.texture_scale_steps;
        quality_options.max_l2_stretch = options.max_paper_l2_stretch;
        quality_options.max_linf_stretch = options.max_paper_linf_stretch;
        quality_options.allow_quarter_turn_rotation =
            options.allow_quarter_turn_rotation;
        quality_options.allow_free_rotation = options.allow_free_rotation;
        quality_options.multi_start_count = options.packing_multi_start_count;
        quality_options.packing_oracle = options.packing_oracle;
        quality_options.run_unbounded_xatlas = options.run_unbounded_xatlas;
        quality_options.run_silhouette_compaction =
            options.run_silhouette_compaction;
        quality_options.adaptive_chart_scales =
            options.adaptive_chart_scales;
        quality_options.evaluate_adaptive_only = options.adaptive_only;
        TextureQualityPackingResult quality = minimize_texture_area_with_quality(
            mesh, reuse_context, quality_options);
        scale = std::move(quality.scale);
        accumulated_packer_time_ms += scale.accumulated_packer_time_ms;
        if (!quality.found_feasible && scale.packing.failure_reason.empty()) {
            scale.packing.failure_reason = quality.failure_reason;
        }
    } else if (options.single_texture_scale) {
        // The fixed-budget quality frontier sometimes needs to step back from
        // the absolute maximum scale by a fraction of a texel so the final
        // RGB8 sampling phase satisfies SAE/FLIP. Evaluate that prescribed
        // scale with the same certified packer and raster/gutter validator.
        // Unlike texture-size mode, fixed-budget scale may exceed the source
        // density because its output allocation is held constant.
        scale = pack_fixed_common_texel_scale(
            reuse_context.canonical_packing_input, options.resolution,
            options.gutter_px,
            options.fixed_input_texel_scale * input_texture_resolution,
            options.allow_quarter_turn_rotation,
            options.packing_multi_start_count, options.allow_free_rotation,
            options.packing_oracle, options.run_unbounded_xatlas,
            options.run_silhouette_compaction);
        accumulated_packer_time_ms += scale.accumulated_packer_time_ms;
    } else {
        scale = find_max_common_texel_scale(
            reuse_context.canonical_packing_input, options.resolution,
            options.gutter_px, options.scale_search_relative_tolerance,
            options.scale_search_max_iterations,
            options.allow_quarter_turn_rotation,
            options.packing_multi_start_count, options.allow_free_rotation,
            options.packing_oracle, options.run_unbounded_xatlas,
            options.run_silhouette_compaction);
        accumulated_packer_time_ms += scale.accumulated_packer_time_ms;
    }
    const auto search_end = std::chrono::steady_clock::now();

    const ChartTopology& topology = reuse_context.physical_topology;
    const DistortionSummary distortion =
        compute_distortion(reuse_context.physical_mesh, topology);
    const SelfOverlapResult geometric_overlap =
        detect_self_overlap(reuse_context.physical_mesh, topology);

    EvaluationArtifacts artifacts;
    artifacts.repeat_model = repeats;
    artifacts.orbit_graph = orbit_graph;
    artifacts.share_decisions = share_decisions;
    MetricReport& report = artifacts.metrics;
    report.mesh_id = mesh_path.stem().string();
    if (options.run_pareto_beam) {
        report.method = "SharedAtlas ParetoBeam";
    } else if (options.run_local_search) {
        report.method = "SharedAtlas LocalSearch";
    } else if (has_fixed_merge) {
        report.method = options.repeat_manifest.has_value()
                            ? "SynchronizedMerge + ExactShare + Pack"
                            : "SynchronizedMerge + Pack";
    } else {
        report.method = options.repeat_manifest.has_value() ? "ExactShare + Pack"
                                                            : "InitialCharts + Pack";
    }
    if (options.packing_oracle == PackingOracle::XatlasOnly &&
        !options.run_local_search && !options.run_pareto_beam &&
        !has_fixed_merge) {
        report.method = options.repeat_manifest.has_value()
                            ? "ExactShare + xatlas native layout"
                            : "xatlas native layout";
    }
    report.resolution = options.resolution;
    report.input_texture_resolution = input_texture_resolution;
    report.gutter_px = options.gutter_px;
    report.physical_chart_count = reuse_context.physical_chart_count;
    report.canonical_chart_count = reuse_context.canonical_chart_count;
    report.reuse_factor = reuse_context.reuse_factor;
    report.seam_length_raw = topology.seam_length_raw;
    report.seam_length_normalized = topology.seam_length_normalized;
    report.symmetric_dirichlet_mean =
        distortion.symmetric_dirichlet.area_weighted_mean;
    report.conformal_p95 = distortion.conformal.p95;
    report.conformal_max = distortion.conformal.maximum;
    report.area_stretch_p95 = distortion.area_stretch.p95;
    report.area_stretch_max = distortion.area_stretch.maximum;
    report.flip_count = distortion.flip_count;
    report.max_common_texel_scale = scale.max_common_texel_scale;
    report.minimum_chart_texel_scale =
        scale.minimum_chart_texel_scale > 0.0
            ? scale.minimum_chart_texel_scale
            : scale.max_common_texel_scale;
    report.maximum_chart_texel_scale =
        scale.maximum_chart_texel_scale > 0.0
            ? scale.maximum_chart_texel_scale
            : scale.max_common_texel_scale;
    report.adaptive_chart_scales = scale.adaptive_chart_scales;
    report.effective_texel_density =
        scale.max_common_texel_scale * scale.max_common_texel_scale;

    if (scale.found_feasible) {
        // A fixed-budget experiment allocates the declared square canvas even
        // when a packer reports a shorter occupied bounding rectangle.  Keep
        // the packed pixel coordinates unchanged and embed them in that common
        // canvas; otherwise cropping leaks into output texels, texel ratio,
        // occupancy, SAE/FLIP sampling coordinates, and the comparison is no
        // longer controlled. Texture-size mode intentionally keeps the crop.
        report.atlas_width =
            options.paper_l2_protocol ? options.resolution : scale.packing.width;
        report.atlas_height =
            options.paper_l2_protocol ? options.resolution : scale.packing.height;
        report.allocated_atlas_pixels =
            static_cast<std::uint64_t>(report.atlas_width) *
            static_cast<std::uint64_t>(report.atlas_height);
        const RasterValidationResult& validation = scale.packing.validation;
        report.unique_stored_pixels = validation.unique_covered_pixels;
        report.gutter_aware_occupancy =
            static_cast<double>(report.unique_stored_pixels) /
            static_cast<double>(report.allocated_atlas_pixels);
        report.self_overlap_pixels = validation.self_overlap_pixels;
        report.inter_chart_overlap_pixels = validation.inter_chart_overlap_pixels;
        report.out_of_bounds_pixels = validation.out_of_bounds_pixels;
        report.minimum_gutter_px = validation.minimum_gutter_px;
        artifacts.final_uv_layout = transfer_packed_uvs(
            reuse_context, scale.packing, options.resolution);
        if (options.paper_l2_protocol) {
            FinalUvLayout& layout = *artifacts.final_uv_layout;
            layout.atlas_width = options.resolution;
            layout.atlas_height = options.resolution;
            for (FinalUvFace& face : layout.faces) {
                for (std::size_t corner = 0; corner < face.pixel_uv.size();
                     ++corner) {
                    const Eigen::Vector2d& pixel = face.pixel_uv[corner];
                    face.normalized_uv[corner] = Eigen::Vector2d(
                        pixel.x() / static_cast<double>(layout.atlas_width),
                        pixel.y() / static_cast<double>(layout.atlas_height));
                }
            }
        }
        if (options.paper_l2_protocol || options.texture_size_protocol) {
            const PaperStretchMetrics stretch = compute_paper_stretch(
                mesh, *artifacts.final_uv_layout, input_texture_resolution);
            report.paper_l2_stretch = stretch.l2;
            report.paper_linf_stretch = stretch.linf;
        }
        const double input_texels =
            static_cast<double>(input_texture_resolution) *
            input_texture_resolution;
        report.output_to_input_texel_ratio =
            static_cast<double>(report.allocated_atlas_pixels) / input_texels;
        report.texture_compression_ratio =
            1.0 - report.output_to_input_texel_ratio;
    }

    ValidityDiagnostics& diagnostics = artifacts.validity_diagnostics;
    diagnostics.degenerate_3d_count = distortion.degenerate_3d_count;
    diagnostics.degenerate_uv_count = distortion.degenerate_uv_count;
    diagnostics.geometric_self_overlap_pair_count =
        geometric_overlap.overlapping_triangle_pairs.size();
    diagnostics.geometric_self_overlap_area = geometric_overlap.overlap_area;
    diagnostics.scale_found_feasible = scale.found_feasible;
    diagnostics.packer_feasible = scale.packing.feasible;
    diagnostics.raster_valid = scale.packing.validation.valid;
    diagnostics.conformal_within_limit =
        distortion.conformal.maximum <=
        options.merge_constraints.max_conformal_stretch;
    diagnostics.area_stretch_within_limit =
        distortion.area_stretch.maximum <=
        options.merge_constraints.max_normalized_area_stretch;
    diagnostics.paper_l2_within_limit =
        report.paper_l2_stretch <= options.max_paper_l2_stretch + 1e-12;
    diagnostics.paper_linf_within_limit =
        report.paper_linf_stretch <= options.max_paper_linf_stretch + 1e-12;
    diagnostics.reuse_uv_consistent =
        artifacts.final_uv_layout.has_value() &&
        validate_reuse_uv_consistency(*artifacts.final_uv_layout,
                                      reuse_context);
    diagnostics.packer_failure_reason = scale.packing.failure_reason;
    diagnostics.attempted_atlas_count = scale.packing.atlas_count;
    diagnostics.attempted_width = scale.packing.width;
    diagnostics.attempted_height = scale.packing.height;
    diagnostics.attempted_scale_preserved = scale.packing.scale_preserved;

    report.valid = diagnostics.scale_found_feasible &&
                   diagnostics.packer_feasible && diagnostics.raster_valid &&
                   distortion.flip_count == 0 &&
                   diagnostics.degenerate_3d_count == 0 &&
                   diagnostics.degenerate_uv_count == 0 &&
                   diagnostics.conformal_within_limit &&
                   diagnostics.area_stretch_within_limit &&
                   diagnostics.paper_l2_within_limit &&
                   diagnostics.paper_linf_within_limit &&
                   diagnostics.geometric_self_overlap_pair_count == 0 &&
                   diagnostics.reuse_uv_consistent;

    report.runtime_ms.preprocess =
        std::chrono::duration<double, std::milli>(preprocess_end - preprocess_start)
            .count();
    report.runtime_ms.search =
        std::chrono::duration<double, std::milli>(search_end - search_start).count();
    report.runtime_ms.packing = accumulated_packer_time_ms;
    report.runtime_ms.matching = matching_time_ms;
    report.runtime_ms.parameterization = parameterization_time_ms;
    report.runtime_ms.total = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - total_start)
                                  .count();
    report.peak_memory_mb = current_process_peak_memory_mb();
    artifacts.local_search = std::move(local_search);
    artifacts.pareto_beam = std::move(pareto_beam);
    return artifacts;
}

MetricReport evaluate_mesh(const std::filesystem::path& mesh_path,
                           const EvaluationOptions& options) {
    return evaluate_mesh_with_artifacts(mesh_path, options).metrics;
}

}  // namespace sharedatlas
