#include "sharedatlas/beam_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

#include "sharedatlas/distortion.hpp"
#include "sharedatlas/self_overlap.hpp"

namespace sharedatlas {
namespace {

constexpr double kPi = 3.14159265358979323846;

struct DecisionDimension {
    std::string kind;
    int id = -1;
};

struct BeamCandidate {
    bool valid = false;
    SearchState state;
    BeamProxyMetrics proxy;
    Mesh mesh;
    ReusePackingContext context;
    MaxScaleResult scale;
    bool packing_oracle_evaluated = false;
    double parameterization_time_ms = 0.0;
    std::string failure_reason;
};

std::string state_key(const SearchState& state) {
    std::ostringstream stream;
    stream << 'm';
    for (const int orbit : state.merged_boundary_orbits) {
        stream << orbit << ',';
    }
    stream << "s";
    for (const bool shared : state.shared_repeat_groups) {
        stream << (shared ? '1' : '0');
    }
    stream << 'c';
    for (const int component : state.canonical_repeat_components) {
        stream << component << ',';
    }
    return stream.str();
}

std::vector<int> group_components(const RepeatGroup& group) {
    std::vector<int> result{group.canonical_component_id};
    for (const RepeatMember& member : group.members) {
        result.push_back(member.component_id);
    }
    std::sort(result.begin(), result.end());
    return result;
}

void insert_orbit(std::vector<int>& orbits, int orbit_id) {
    const auto iterator = std::lower_bound(orbits.begin(), orbits.end(), orbit_id);
    if (iterator == orbits.end() || *iterator != orbit_id) {
        orbits.insert(iterator, orbit_id);
    }
}

double minimum_oriented_box_area(const std::vector<Eigen::Vector2d>& points,
                                 const std::vector<Eigen::Vector2d>& directions) {
    if (points.empty()) {
        return 0.0;
    }
    double best = std::numeric_limits<double>::infinity();
    auto test_direction = [&](const Eigen::Vector2d& raw_direction) {
        const double length = raw_direction.norm();
        if (!(length > 1e-14)) {
            return;
        }
        const Eigen::Vector2d axis = raw_direction / length;
        const Eigen::Vector2d normal(-axis.y(), axis.x());
        double min_axis = std::numeric_limits<double>::infinity();
        double max_axis = -std::numeric_limits<double>::infinity();
        double min_normal = std::numeric_limits<double>::infinity();
        double max_normal = -std::numeric_limits<double>::infinity();
        for (const Eigen::Vector2d& point : points) {
            const double along = point.dot(axis);
            const double across = point.dot(normal);
            min_axis = std::min(min_axis, along);
            max_axis = std::max(max_axis, along);
            min_normal = std::min(min_normal, across);
            max_normal = std::max(max_normal, across);
        }
        best = std::min(best, (max_axis - min_axis) *
                                  (max_normal - min_normal));
    };
    test_direction(Eigen::Vector2d::UnitX());
    for (const Eigen::Vector2d& direction : directions) {
        test_direction(direction);
    }
    return std::isfinite(best) ? best : 0.0;
}

BeamProxyMetrics compute_proxy(const ReusePackingContext& context,
                               int resolution, int gutter_px,
                               const DistortionSummary& distortion) {
    const PackingInput& input = context.canonical_packing_input;
    BeamProxyMetrics proxy;
    proxy.unique_canonical_area = input.total_world_area;
    proxy.seam_length_raw = context.physical_topology.seam_length_raw;
    proxy.conformal_max = distortion.conformal.maximum;
    proxy.area_stretch_max = distortion.area_stretch.maximum;
    proxy.physical_chart_count = context.physical_chart_count;
    proxy.canonical_chart_count = context.canonical_chart_count;

    std::vector<std::vector<Eigen::Vector2d>> chart_points(
        static_cast<std::size_t>(input.chart_count));
    std::vector<std::vector<Eigen::Vector2d>> chart_directions(
        static_cast<std::size_t>(input.chart_count));
    std::vector<double> chart_area(static_cast<std::size_t>(input.chart_count),
                                   0.0);
    std::map<std::pair<std::uint32_t, std::uint32_t>, int> edge_counts;
    for (std::size_t vertex = 0; vertex < input.vertices.size(); ++vertex) {
        const int chart = input.vertex_chart_ids.at(vertex);
        chart_points.at(static_cast<std::size_t>(chart)).push_back(
            input.vertices[vertex].uv.cast<double>());
    }
    for (std::size_t face = 0; face < input.face_chart_ids.size(); ++face) {
        const int chart = static_cast<int>(input.face_chart_ids[face]);
        std::array<std::uint32_t, 3> indices{
            input.indices[face * 3], input.indices[face * 3 + 1],
            input.indices[face * 3 + 2]};
        const Eigen::Vector2d a = input.vertices[indices[0]].uv.cast<double>();
        const Eigen::Vector2d b = input.vertices[indices[1]].uv.cast<double>();
        const Eigen::Vector2d c = input.vertices[indices[2]].uv.cast<double>();
        chart_area.at(static_cast<std::size_t>(chart)) +=
            0.5 * std::abs((b - a).x() * (c - a).y() -
                           (b - a).y() * (c - a).x());
        for (int edge = 0; edge < 3; ++edge) {
            const std::uint32_t first = indices[static_cast<std::size_t>(edge)];
            const std::uint32_t second =
                indices[static_cast<std::size_t>((edge + 1) % 3)];
            edge_counts[{std::min(first, second), std::max(first, second)}]++;
            chart_directions.at(static_cast<std::size_t>(chart)).push_back(
                input.vertices[second].uv.cast<double>() -
                input.vertices[first].uv.cast<double>());
        }
    }
    double perimeter = 0.0;
    for (const auto& [edge, count] : edge_counts) {
        if (count == 1) {
            perimeter +=
                (input.vertices[edge.second].uv - input.vertices[edge.first].uv)
                    .norm();
        }
    }
    for (int chart = 0; chart < input.chart_count; ++chart) {
        const double box_area = minimum_oriented_box_area(
            chart_points[static_cast<std::size_t>(chart)],
            chart_directions[static_cast<std::size_t>(chart)]);
        proxy.obb_waste += std::max(
            0.0, box_area - chart_area[static_cast<std::size_t>(chart)]);
    }
    const double normalized_gutter =
        static_cast<double>(gutter_px) / static_cast<double>(resolution);
    proxy.estimated_dilated_area =
        proxy.unique_canonical_area + normalized_gutter * perimeter +
        kPi * normalized_gutter * normalized_gutter *
            static_cast<double>(input.chart_count);
    proxy.storage_proxy = proxy.estimated_dilated_area + proxy.obb_waste;
    return proxy;
}

BeamCandidate evaluate_proxy_state(const Mesh& original_mesh,
                                   const RepeatModel& repeats,
                                   const OrbitGraph& graph,
                                   const SearchState& requested,
                                   const ParetoBeamOptions& options,
                                   ParameterizationCache& cache) {
    BeamCandidate candidate;
    const RepeatModel active_repeats = rebase_repeat_canonicals(
        repeats, requested.canonical_repeat_components);
    SynchronizedMergeResult rebuilt;
    if (requested.merged_boundary_orbits.empty()) {
        // Preserve the input UV state until the reuse choices are known.
        rebuilt.valid = true;
        rebuilt.mesh = original_mesh;
        rebuilt.topology = extract_uv_charts(original_mesh);
    } else {
        rebuilt = apply_synchronized_merge_set(
            original_mesh, active_repeats, graph,
            requested.merged_boundary_orbits,
            options.merge_constraints, &cache,
            requested.shared_repeat_groups,
            !options.normalize_chart_areas);
    }
    candidate.parameterization_time_ms = rebuilt.parameterization_time_ms;
    if (!rebuilt.valid) {
        candidate.failure_reason = rebuilt.failure_reason;
        return candidate;
    }
    try {
        candidate.mesh = rebuilt.mesh;
        candidate.context = prepare_reuse_packing(
            candidate.mesh, active_repeats, requested.shared_repeat_groups,
            options.normalize_chart_areas);
        const DistortionSummary distortion = compute_distortion(
            candidate.context.physical_mesh,
            candidate.context.physical_topology);
        if (distortion.flip_count != 0 || distortion.degenerate_3d_count != 0 ||
            distortion.degenerate_uv_count != 0) {
            candidate.failure_reason =
                "Candidate has flipped or degenerate UV triangles";
            return candidate;
        }
        if (distortion.conformal.maximum >
                options.merge_constraints.max_conformal_stretch ||
            distortion.area_stretch.maximum >
                options.merge_constraints.max_normalized_area_stretch) {
            candidate.failure_reason =
                "Candidate exceeds a global distortion limit";
            return candidate;
        }
        const SelfOverlapResult overlap = detect_self_overlap(
            candidate.context.physical_mesh,
            candidate.context.physical_topology);
        if (!overlap.overlapping_triangle_pairs.empty()) {
            candidate.failure_reason =
                "Candidate has positive-area UV self-overlap";
            return candidate;
        }
        candidate.state = requested;
        candidate.state.seam_length_raw =
            candidate.context.physical_topology.seam_length_raw;
        candidate.state.physical_chart_count =
            candidate.context.physical_chart_count;
        candidate.state.canonical_chart_count =
            candidate.context.canonical_chart_count;
        candidate.state.reuse_factor = candidate.context.reuse_factor;
        candidate.proxy = compute_proxy(candidate.context, options.resolution,
                                        options.gutter_px, distortion);
        candidate.valid = true;
    } catch (const std::exception& error) {
        candidate.failure_reason = error.what();
    }
    return candidate;
}

bool run_packing_oracle(BeamCandidate& candidate,
                        const Mesh& original_mesh,
                        const ParetoBeamOptions& options,
                        double& accumulated_packer_time_ms) {
    std::optional<PaperStretchMetrics> texture_stretch;
    if (options.minimize_texture_size) {
        TextureQualityPackingOptions quality_options;
        quality_options.atlas_resolution = options.resolution;
        quality_options.input_texture_resolution =
            options.input_texture_resolution;
        quality_options.gutter_px = options.gutter_px;
        quality_options.minimum_input_texel_scale =
            options.fixed_input_texel_scale;
        quality_options.scale_steps = options.texture_scale_steps;
        quality_options.max_l2_stretch = options.max_paper_l2_stretch;
        quality_options.max_linf_stretch = options.max_paper_linf_stretch;
        quality_options.adaptive_chart_scales =
            options.adaptive_chart_scales;
        quality_options.allow_quarter_turn_rotation =
            options.allow_quarter_turn_rotation;
        quality_options.allow_free_rotation = options.allow_free_rotation;
        quality_options.multi_start_count = options.packing_multi_start_count;
        quality_options.packing_oracle = options.packing_oracle;
        quality_options.run_unbounded_xatlas = options.run_unbounded_xatlas;
        quality_options.run_silhouette_compaction =
            options.run_silhouette_compaction;
        TextureQualityPackingResult quality =
            minimize_texture_area_with_quality(
                original_mesh, candidate.context, quality_options);
        if (!quality.found_feasible) {
            candidate.valid = false;
            candidate.failure_reason = quality.failure_reason;
            return false;
        }
        candidate.scale = std::move(quality.scale);
        texture_stretch = quality.stretch;
    } else {
        candidate.scale = find_max_common_texel_scale(
            candidate.context.canonical_packing_input, options.resolution,
            options.gutter_px, options.scale_search_relative_tolerance,
            options.scale_search_max_iterations,
            options.allow_quarter_turn_rotation,
            options.packing_multi_start_count,
            options.allow_free_rotation,
            options.packing_oracle,
            options.run_unbounded_xatlas,
            options.run_silhouette_compaction);
    }
    accumulated_packer_time_ms +=
        candidate.scale.accumulated_packer_time_ms;
    candidate.packing_oracle_evaluated = true;
    if (!candidate.scale.found_feasible || !candidate.scale.packing.feasible ||
        !candidate.scale.packing.validation.valid) {
        candidate.valid = false;
        candidate.failure_reason = candidate.scale.packing.failure_reason.empty()
                                       ? "No certified packing was found"
                                       : candidate.scale.packing.failure_reason;
        return false;
    }
    if (!options.normalize_chart_areas) {
        const FinalUvLayout layout = transfer_packed_uvs(
            candidate.context, candidate.scale.packing, options.resolution);
        const PaperStretchMetrics stretch = texture_stretch.has_value()
            ? *texture_stretch
            : compute_paper_stretch(
                  original_mesh, layout,
                  options.input_texture_resolution);
        candidate.state.paper_l2_stretch = stretch.l2;
        candidate.state.paper_linf_stretch = stretch.linf;
        if (stretch.l2 > options.max_paper_l2_stretch + 1e-12 ||
            stretch.linf > options.max_paper_linf_stretch + 1e-12) {
            candidate.valid = false;
            candidate.failure_reason =
                "Candidate exceeds a hard paper L2/Linf stretch limit";
            return false;
        }
    }
    candidate.state.max_common_texel_scale =
        candidate.scale.max_common_texel_scale;
    candidate.state.gutter_aware_occupancy =
        candidate.scale.packing.validation.occupancy;
    candidate.state.allocated_atlas_pixels =
        static_cast<std::uint64_t>(candidate.scale.packing.width) *
        candidate.scale.packing.height;
    return true;
}

bool proxy_dominates(const BeamCandidate& a, const BeamCandidate& b) {
    constexpr double tolerance = 1e-10;
    const bool no_worse =
        a.proxy.conformal_max <= b.proxy.conformal_max + tolerance &&
        a.proxy.area_stretch_max <= b.proxy.area_stretch_max + tolerance &&
        a.proxy.seam_length_raw <= b.proxy.seam_length_raw + tolerance &&
        a.proxy.storage_proxy <= b.proxy.storage_proxy + tolerance &&
        a.proxy.canonical_chart_count <= b.proxy.canonical_chart_count;
    const bool strictly_better =
        a.proxy.conformal_max + tolerance < b.proxy.conformal_max ||
        a.proxy.area_stretch_max + tolerance < b.proxy.area_stretch_max ||
        a.proxy.seam_length_raw + tolerance < b.proxy.seam_length_raw ||
        a.proxy.storage_proxy + tolerance < b.proxy.storage_proxy ||
        a.proxy.canonical_chart_count < b.proxy.canonical_chart_count;
    return no_worse && strictly_better;
}

std::vector<BeamCandidate> pareto_filter(std::vector<BeamCandidate> candidates,
                                         bool enabled) {
    if (!enabled) {
        return candidates;
    }
    std::vector<bool> dominated(candidates.size(), false);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        for (std::size_t j = 0; j < candidates.size(); ++j) {
            if (i != j && proxy_dominates(candidates[j], candidates[i])) {
                dominated[i] = true;
                break;
            }
        }
    }
    std::vector<BeamCandidate> retained;
    for (std::size_t index = 0; index < candidates.size(); ++index) {
        if (!dominated[index]) {
            retained.push_back(std::move(candidates[index]));
        }
    }
    return retained;
}

double scale_tolerance(const SearchState& a, const SearchState& b,
                       const ParetoBeamOptions& options) {
    return std::max(
        1e-9, options.scale_search_relative_tolerance *
                  std::max({1.0, std::abs(a.max_common_texel_scale),
                            std::abs(b.max_common_texel_scale)}));
}

bool certified_better(const BeamCandidate& a, const BeamCandidate& b,
                      const ParetoBeamOptions& options) {
    if (options.minimize_texture_size) {
        if (a.state.allocated_atlas_pixels != b.state.allocated_atlas_pixels) {
            return a.state.allocated_atlas_pixels <
                   b.state.allocated_atlas_pixels;
        }
        if (std::abs(a.state.paper_linf_stretch -
                     b.state.paper_linf_stretch) > 1e-12) {
            return a.state.paper_linf_stretch < b.state.paper_linf_stretch;
        }
        if (std::abs(a.state.paper_l2_stretch -
                     b.state.paper_l2_stretch) > 1e-12) {
            return a.state.paper_l2_stretch < b.state.paper_l2_stretch;
        }
    } else if (!options.normalize_chart_areas &&
        a.state.paper_l2_stretch > 0.0 &&
        b.state.paper_l2_stretch > 0.0 &&
        std::abs(a.state.paper_l2_stretch - b.state.paper_l2_stretch) >
            1e-12) {
        return a.state.paper_l2_stretch < b.state.paper_l2_stretch;
    }
    if (!options.minimize_texture_size) {
        const double tolerance = scale_tolerance(a.state, b.state, options);
        if (std::abs(a.state.max_common_texel_scale -
                     b.state.max_common_texel_scale) > tolerance) {
            return a.state.max_common_texel_scale >
                   b.state.max_common_texel_scale;
        }
    }
    if (std::abs(a.state.gutter_aware_occupancy -
                 b.state.gutter_aware_occupancy) > 1e-12) {
        return a.state.gutter_aware_occupancy >
               b.state.gutter_aware_occupancy;
    }
    if (a.state.allocated_atlas_pixels != b.state.allocated_atlas_pixels) {
        return a.state.allocated_atlas_pixels < b.state.allocated_atlas_pixels;
    }
    if (std::abs(a.state.seam_length_raw - b.state.seam_length_raw) > 1e-10) {
        return a.state.seam_length_raw < b.state.seam_length_raw;
    }
    if (a.state.physical_chart_count != b.state.physical_chart_count) {
        return a.state.physical_chart_count < b.state.physical_chart_count;
    }
    if (a.state.canonical_chart_count != b.state.canonical_chart_count) {
        return a.state.canonical_chart_count < b.state.canonical_chart_count;
    }
    return state_key(a.state) < state_key(b.state);
}

bool proxy_better(const BeamCandidate& a, const BeamCandidate& b) {
    if (std::abs(a.proxy.storage_proxy - b.proxy.storage_proxy) > 1e-12) {
        return a.proxy.storage_proxy < b.proxy.storage_proxy;
    }
    if (std::abs(a.proxy.seam_length_raw - b.proxy.seam_length_raw) > 1e-12) {
        return a.proxy.seam_length_raw < b.proxy.seam_length_raw;
    }
    if (std::abs(a.proxy.conformal_max - b.proxy.conformal_max) > 1e-12) {
        return a.proxy.conformal_max < b.proxy.conformal_max;
    }
    if (a.proxy.canonical_chart_count != b.proxy.canonical_chart_count) {
        return a.proxy.canonical_chart_count < b.proxy.canonical_chart_count;
    }
    return state_key(a.state) < state_key(b.state);
}

nlohmann::ordered_json state_json(const SearchState& state,
                                  const RepeatModel& repeats) {
    nlohmann::ordered_json json;
    json["merged_boundary_orbits"] = state.merged_boundary_orbits;
    json["repeat_groups"] = nlohmann::ordered_json::array();
    for (std::size_t index = 0; index < state.shared_repeat_groups.size(); ++index) {
        json["repeat_groups"].push_back(
            {{"id", repeats.groups.at(index).id},
             {"shared", state.shared_repeat_groups[index]},
             {"canonical_component",
              state.canonical_repeat_components.at(index)}});
    }
    json["paper_l2_stretch"] = state.paper_l2_stretch;
    json["paper_linf_stretch"] = state.paper_linf_stretch;
    json["max_common_texel_scale"] = state.max_common_texel_scale;
    json["gutter_aware_occupancy"] = state.gutter_aware_occupancy;
    json["allocated_atlas_pixels"] = state.allocated_atlas_pixels;
    json["seam_length_raw"] = state.seam_length_raw;
    json["physical_chart_count"] = state.physical_chart_count;
    json["canonical_chart_count"] = state.canonical_chart_count;
    json["reuse_factor"] = state.reuse_factor;
    return json;
}

nlohmann::ordered_json proxy_json(const BeamProxyMetrics& proxy) {
    return {{"unique_canonical_area", proxy.unique_canonical_area},
            {"estimated_dilated_area", proxy.estimated_dilated_area},
            {"obb_waste", proxy.obb_waste},
            {"storage_proxy", proxy.storage_proxy},
            {"seam_length_raw", proxy.seam_length_raw},
            {"conformal_max", proxy.conformal_max},
            {"area_stretch_max", proxy.area_stretch_max},
            {"physical_chart_count", proxy.physical_chart_count},
            {"canonical_chart_count", proxy.canonical_chart_count}};
}

}  // namespace

ParetoBeamResult run_hierarchical_pareto_beam_search(
    const Mesh& original_mesh, const RepeatModel& repeats,
    const OrbitGraph& graph, const ParetoBeamOptions& options) {
    ParetoBeamResult result;
    if (options.resolution <= 0 || options.gutter_px < 0 ||
        options.beam_width <= 0 || options.oracle_interval < 0 ||
        options.final_local_iterations < 0 ||
        options.input_texture_resolution <= 0 ||
        !(options.fixed_input_texel_scale > 0.0) ||
        options.fixed_input_texel_scale > 1.0 ||
        options.texture_scale_steps <= 0 ||
        !(options.max_paper_l2_stretch > 0.0) ||
        !(options.max_paper_linf_stretch > 0.0) ||
        (options.minimize_texture_size &&
         (!std::isfinite(options.max_paper_l2_stretch) ||
          !std::isfinite(options.max_paper_linf_stretch))) ||
        !(options.scale_search_relative_tolerance > 0.0) ||
        options.scale_search_max_iterations <= 0) {
        result.failure_reason = "Pareto-beam options are invalid";
        return result;
    }

    ParameterizationCache cache;
    SearchState initial_request;
    initial_request.shared_repeat_groups = default_share_decisions(repeats);
    initial_request.canonical_repeat_components =
        default_repeat_canonical_components(repeats);
    if (!options.initialize_may_share_as_shared) {
        for (std::size_t index = 0; index < repeats.groups.size(); ++index) {
            if (repeats.groups[index].permission == ReusePermission::MayShare) {
                initial_request.shared_repeat_groups[index] = false;
            }
        }
    }
    BeamCandidate initial = evaluate_proxy_state(
        original_mesh, repeats, graph, initial_request, options, cache);
    result.parameterization_time_ms += initial.parameterization_time_ms;
    if (!initial.valid ||
        !run_packing_oracle(initial, original_mesh, options,
                            result.accumulated_packer_time_ms)) {
        result.failure_reason = "Initial beam state is invalid: " +
                                initial.failure_reason;
        result.parameterization_cache_hits = cache.hits;
        result.parameterization_cache_misses = cache.misses;
        return result;
    }
    ++result.packing_oracle_evaluation_count;
    result.initial_state = initial.state;

    // Keep an independently certified, boundary-retained all-unshared state
    // outside beam pruning. This makes reuse optimization quality-safe: even
    // if a proxy or a narrow beam drops its path, the final result cannot be
    // worse than preserving every optional instance UV layout.
    std::optional<BeamCandidate> certified_unshared_fallback;
    if (options.enable_reuse_decisions) {
        SearchState fallback_request = initial_request;
        for (std::size_t index = 0; index < repeats.groups.size(); ++index) {
            if (repeats.groups[index].permission ==
                ReusePermission::MayShare) {
                fallback_request.shared_repeat_groups[index] = false;
            }
        }
        if (fallback_request.shared_repeat_groups !=
            initial_request.shared_repeat_groups) {
            BeamCandidate fallback = evaluate_proxy_state(
                original_mesh, repeats, graph, fallback_request,
                options, cache);
            result.parameterization_time_ms +=
                fallback.parameterization_time_ms;
            if (fallback.valid) {
                ++result.packing_oracle_evaluation_count;
                if (run_packing_oracle(
                        fallback, original_mesh, options,
                        result.accumulated_packer_time_ms)) {
                    result.certified_unshared_fallback_state =
                        fallback.state;
                    certified_unshared_fallback = std::move(fallback);
                }
            }
        } else {
            // The initial state is already the certified all-unshared state.
            // Preserve a copy outside beam pruning just as we do when the
            // fallback requires a separate oracle evaluation.
            result.certified_unshared_fallback_state = initial.state;
            certified_unshared_fallback = initial;
        }
    }

    const auto finish_with_certified_unshared_fallback =
        [&](const std::string& reason) -> bool {
        if (!certified_unshared_fallback.has_value()) {
            return false;
        }
        BeamCandidate fallback =
            std::move(*certified_unshared_fallback);
        result.beam_terminated_early = true;
        result.beam_termination_reason = reason;
        result.unshared_fallback_selected = true;
        result.beam_best_state = fallback.state;
        result.best_state = fallback.state;
        result.best_mesh = std::move(fallback.mesh);
        result.best_context = std::move(fallback.context);
        result.best_scale = std::move(fallback.scale);
        result.parameterization_cache_hits += cache.hits;
        result.parameterization_cache_misses += cache.misses;
        result.valid = true;
        return true;
    };

    std::vector<DecisionDimension> dimensions;
    // Resolve reuse before topology. This exposes the quality-preserving
    // unshared states before merge pruning and better reflects the coupled
    // effect of canonical inheritance on a subsequent merge.
    if (options.enable_reuse_decisions) {
        for (std::size_t index = 0; index < repeats.groups.size(); ++index) {
            if (repeats.groups[index].permission !=
                ReusePermission::MustBeUnique) {
                dimensions.push_back(
                    {"repeat_group", static_cast<int>(index)});
            }
        }
    }
    if (options.enable_merge_decisions) {
        std::vector<int> merge_orbits = options.candidate_merge_orbits;
        if (merge_orbits.empty()) {
            merge_orbits.reserve(graph.boundary_orbits.size());
            for (const BoundaryOrbit& orbit : graph.boundary_orbits) {
                merge_orbits.push_back(orbit.id);
            }
        } else {
            std::sort(merge_orbits.begin(), merge_orbits.end());
            if (std::adjacent_find(merge_orbits.begin(), merge_orbits.end()) !=
                merge_orbits.end()) {
                result.failure_reason =
                    "Candidate merge-orbit IDs must be unique";
                return result;
            }
            for (const int orbit_id : merge_orbits) {
                if (orbit_id < 0 || orbit_id >=
                        static_cast<int>(graph.boundary_orbits.size())) {
                    result.failure_reason =
                        "Candidate merge-orbit ID is out of range";
                    return result;
                }
            }
        }
        for (const int orbit_id : merge_orbits) {
            dimensions.push_back({"boundary_orbit", orbit_id});
        }
    }

    std::vector<BeamCandidate> beam;
    beam.push_back(std::move(initial));
    for (std::size_t depth_index = 0; depth_index < dimensions.size();
         ++depth_index) {
        const DecisionDimension& dimension = dimensions[depth_index];
        BeamDepthRecord depth;
        depth.depth = static_cast<int>(depth_index) + 1;
        depth.decision_kind = dimension.kind;
        depth.decision_id = dimension.id;
        std::map<std::string, BeamCandidate> unique_candidates;
        for (const BeamCandidate& parent : beam) {
            const std::string parent_key = state_key(parent.state);
            std::vector<SearchState> requests;
            if (dimension.kind == "boundary_orbit") {
                SearchState request = parent.state;
                request.max_common_texel_scale = 0.0;
                requests.push_back(request);
                insert_orbit(request.merged_boundary_orbits, dimension.id);
                requests.push_back(std::move(request));
            } else {
                const std::size_t group_index =
                    static_cast<std::size_t>(dimension.id);
                const RepeatGroup& group = repeats.groups.at(group_index);
                if (group.permission == ReusePermission::MayShare) {
                    SearchState request = parent.state;
                    request.max_common_texel_scale = 0.0;
                    request.shared_repeat_groups[group_index] = false;
                    request.canonical_repeat_components[group_index] =
                        group.canonical_component_id;
                    requests.push_back(std::move(request));
                }
                for (const int component : group_components(group)) {
                    SearchState request = parent.state;
                    request.max_common_texel_scale = 0.0;
                    request.shared_repeat_groups[group_index] = true;
                    request.canonical_repeat_components[group_index] = component;
                    requests.push_back(std::move(request));
                }
            }
            for (SearchState& request : requests) {
                const std::string key = state_key(request);
                if (unique_candidates.contains(key)) {
                    continue;
                }
                ++depth.generated_count;
                ++result.generated_state_count;
                if (key == parent_key) {
                    ++depth.valid_count;
                    ++result.valid_proxy_state_count;
                    ++result.reused_proxy_state_count;
                    unique_candidates.emplace(key, parent);
                    continue;
                }
                BeamCandidate candidate = evaluate_proxy_state(
                    original_mesh, repeats, graph, request, options, cache);
                result.parameterization_time_ms +=
                    candidate.parameterization_time_ms;
                if (candidate.valid) {
                    ++depth.valid_count;
                    ++result.valid_proxy_state_count;
                    unique_candidates.emplace(key, std::move(candidate));
                }
            }
        }
        std::vector<BeamCandidate> candidates;
        candidates.reserve(unique_candidates.size());
        for (auto& [key, candidate] : unique_candidates) {
            (void)key;
            candidates.push_back(std::move(candidate));
        }
        const bool final_depth = depth_index + 1 == dimensions.size();
        const bool use_oracle = options.enable_packing_feedback &&
                                (final_depth ||
                                 (options.oracle_interval > 0 &&
                                  depth.depth % options.oracle_interval == 0));
        std::vector<BeamCandidate> rescue_pool;
        if (use_oracle && options.enable_pareto_pruning) {
            rescue_pool = candidates;
        }
        candidates = pareto_filter(std::move(candidates),
                                   options.enable_pareto_pruning);
        depth.pareto_count = static_cast<int>(candidates.size());
        if (candidates.empty()) {
            const std::string reason =
                "Pareto beam became empty at depth " +
                std::to_string(depth.depth);
            result.depths.push_back(std::move(depth));
            if (finish_with_certified_unshared_fallback(reason)) {
                return result;
            }
            result.failure_reason = reason;
            result.parameterization_cache_hits = cache.hits;
            result.parameterization_cache_misses = cache.misses;
            return result;
        }

        if (use_oracle) {
            std::set<std::string> attempted_keys;
            for (const BeamCandidate& candidate : candidates) {
                attempted_keys.insert(state_key(candidate.state));
            }
            std::vector<BeamCandidate> certified;
            for (BeamCandidate& candidate : candidates) {
                if (candidate.packing_oracle_evaluated) {
                    ++result.reused_packing_certificate_count;
                    certified.push_back(std::move(candidate));
                    continue;
                }
                ++depth.packing_oracle_evaluations;
                ++result.packing_oracle_evaluation_count;
                if (run_packing_oracle(candidate, original_mesh, options,
                                       result.accumulated_packer_time_ms)) {
                    certified.push_back(std::move(candidate));
                }
            }

            // Proxy dominance is only a heuristic. If its entire frontier
            // fails the real packing/quality oracle, test a bounded set of
            // discarded states before giving up on this decision level.
            if (certified.empty() && !rescue_pool.empty()) {
                std::erase_if(
                    rescue_pool, [&](const BeamCandidate& candidate) {
                        return attempted_keys.contains(state_key(candidate.state));
                    });
                std::sort(rescue_pool.begin(), rescue_pool.end(), proxy_better);
                if (rescue_pool.size() >
                    static_cast<std::size_t>(options.beam_width)) {
                    rescue_pool.resize(
                        static_cast<std::size_t>(options.beam_width));
                }
                for (BeamCandidate& candidate : rescue_pool) {
                    ++depth.packing_oracle_evaluations;
                    ++result.packing_oracle_evaluation_count;
                    ++result.pareto_rescue_evaluation_count;
                    if (run_packing_oracle(
                            candidate, original_mesh, options,
                            result.accumulated_packer_time_ms)) {
                        certified.push_back(std::move(candidate));
                    }
                }
            }

            // Always carry the certified skip path through feedback levels,
            // so a bad early reuse decision cannot block later groups.
            if (certified_unshared_fallback.has_value()) {
                const std::string fallback_key =
                    state_key(certified_unshared_fallback->state);
                const bool already_certified = std::any_of(
                    certified.begin(), certified.end(),
                    [&](const BeamCandidate& candidate) {
                        return state_key(candidate.state) == fallback_key;
                    });
                if (!already_certified) {
                    certified.push_back(*certified_unshared_fallback);
                    ++result.certified_fallback_reinsertion_count;
                }
            }
            candidates = std::move(certified);
            std::sort(candidates.begin(), candidates.end(),
                      [&](const BeamCandidate& a, const BeamCandidate& b) {
                          return certified_better(a, b, options);
                      });
        } else {
            std::sort(candidates.begin(), candidates.end(), proxy_better);
        }
        if (candidates.empty()) {
            const std::string reason =
                "Every packing-oracle candidate failed at depth " +
                std::to_string(depth.depth);
            result.depths.push_back(std::move(depth));
            if (finish_with_certified_unshared_fallback(reason)) {
                return result;
            }
            result.failure_reason = reason;
            result.parameterization_cache_hits = cache.hits;
            result.parameterization_cache_misses = cache.misses;
            return result;
        }
        if (candidates.size() > static_cast<std::size_t>(options.beam_width)) {
            candidates.resize(static_cast<std::size_t>(options.beam_width));
        }
        depth.retained_count = static_cast<int>(candidates.size());
        for (const BeamCandidate& candidate : candidates) {
            depth.retained_states.push_back(
                {candidate.state, candidate.proxy,
                 candidate.packing_oracle_evaluated});
        }
        result.depths.push_back(std::move(depth));
        beam = std::move(candidates);
    }

    // A zero-dimensional hierarchy still contains its certified initial state.
    for (BeamCandidate& candidate : beam) {
        if (!candidate.packing_oracle_evaluated) {
            ++result.packing_oracle_evaluation_count;
            if (!run_packing_oracle(candidate, original_mesh, options,
                                    result.accumulated_packer_time_ms)) {
                candidate.valid = false;
            }
        }
    }
    beam.erase(std::remove_if(beam.begin(), beam.end(),
                              [](const BeamCandidate& candidate) {
                                  return !candidate.valid;
                              }),
               beam.end());
    if (beam.empty()) {
        const std::string reason =
            "No final beam state has a certified packing";
        if (finish_with_certified_unshared_fallback(reason)) {
            return result;
        }
        result.failure_reason = reason;
        result.parameterization_cache_hits = cache.hits;
        result.parameterization_cache_misses = cache.misses;
        return result;
    }
    std::sort(beam.begin(), beam.end(),
              [&](const BeamCandidate& a, const BeamCandidate& b) {
                  return certified_better(a, b, options);
              });
    BeamCandidate selected = std::move(beam.front());
    if (certified_unshared_fallback.has_value() &&
        certified_better(*certified_unshared_fallback, selected, options)) {
        selected = std::move(*certified_unshared_fallback);
        result.unshared_fallback_selected = true;
    }
    result.beam_best_state = selected.state;

    if (options.enable_final_local_refinement &&
        options.final_local_iterations > 0) {
        LocalSearchOptions local_options;
        local_options.resolution = options.resolution;
        local_options.gutter_px = options.gutter_px;
        local_options.max_iterations = options.final_local_iterations;
        local_options.scale_search_relative_tolerance =
            options.scale_search_relative_tolerance;
        local_options.scale_search_max_iterations =
            options.scale_search_max_iterations;
        local_options.enable_merge_moves = options.enable_merge_decisions;
        local_options.enable_reuse_moves = options.enable_reuse_decisions;
        local_options.initialize_may_share_as_shared =
            options.initialize_may_share_as_shared;
        local_options.allow_quarter_turn_rotation =
            options.allow_quarter_turn_rotation;
        local_options.allow_free_rotation = options.allow_free_rotation;
        local_options.packing_multi_start_count =
            options.packing_multi_start_count;
        local_options.packing_oracle = options.packing_oracle;
        local_options.run_unbounded_xatlas = options.run_unbounded_xatlas;
        local_options.run_silhouette_compaction =
            options.run_silhouette_compaction;
        local_options.normalize_chart_areas = options.normalize_chart_areas;
        local_options.minimize_texture_size = options.minimize_texture_size;
        local_options.input_texture_resolution =
            options.input_texture_resolution;
        local_options.fixed_input_texel_scale =
            options.fixed_input_texel_scale;
        local_options.texture_scale_steps = options.texture_scale_steps;
        local_options.max_paper_l2_stretch =
            options.max_paper_l2_stretch;
        local_options.max_paper_linf_stretch =
            options.max_paper_linf_stretch;
        local_options.adaptive_chart_scales =
            options.adaptive_chart_scales;
        local_options.merge_constraints = options.merge_constraints;
        result.local_refinement = run_packing_aware_local_search_from_state(
            original_mesh, repeats, graph,
            selected.state.merged_boundary_orbits,
            selected.state.shared_repeat_groups, local_options,
            selected.state.canonical_repeat_components);
        if (!result.local_refinement->valid) {
            result.failure_reason = "Final local refinement failed: " +
                                    result.local_refinement->failure_reason;
            return result;
        }
        result.parameterization_time_ms +=
            result.local_refinement->parameterization_time_ms;
        result.accumulated_packer_time_ms +=
            result.local_refinement->accumulated_packer_time_ms;
        result.parameterization_cache_hits +=
            result.local_refinement->parameterization_cache_hits;
        result.parameterization_cache_misses +=
            result.local_refinement->parameterization_cache_misses;
        result.best_state = result.local_refinement->best_state;
        result.best_mesh = result.local_refinement->best_mesh;
        result.best_context = result.local_refinement->best_context;
        result.best_scale = result.local_refinement->best_scale;
    } else {
        result.best_state = selected.state;
        result.best_mesh = std::move(selected.mesh);
        result.best_context = std::move(selected.context);
        result.best_scale = std::move(selected.scale);
    }
    result.parameterization_cache_hits += cache.hits;
    result.parameterization_cache_misses += cache.misses;
    result.valid = true;
    return result;
}

void write_beam_search_log(const ParetoBeamResult& result,
                           const RepeatModel& repeats,
                           const ParetoBeamOptions& options,
                           const std::filesystem::path& path) {
    nlohmann::ordered_json json;
    json["version"] = 1;
    json["valid"] = result.valid;
    json["options"] =
        {{"resolution", options.resolution},
         {"gutter_px", options.gutter_px},
         {"beam_width", options.beam_width},
         {"oracle_interval", options.oracle_interval},
         {"final_local_iterations", options.final_local_iterations},
         {"pareto_pruning", options.enable_pareto_pruning},
         {"packing_feedback", options.enable_packing_feedback},
         {"final_local_refinement", options.enable_final_local_refinement},
         {"merge_decisions", options.enable_merge_decisions},
         {"reuse_decisions", options.enable_reuse_decisions},
         {"initial_may_share_state",
          options.initialize_may_share_as_shared ? "shared" : "unshared"},
         {"quarter_turn_rotation", options.allow_quarter_turn_rotation},
         {"free_rotation", options.allow_free_rotation},
         {"packing_multi_start_count", options.packing_multi_start_count},
         {"packing_oracle", packing_oracle_name(options.packing_oracle)},
         {"unbounded_xatlas", options.run_unbounded_xatlas},
         {"silhouette_compaction", options.run_silhouette_compaction},
         {"normalize_chart_areas", options.normalize_chart_areas},
         {"minimize_texture_size", options.minimize_texture_size},
         {"input_texture_resolution", options.input_texture_resolution},
         {"fixed_input_texel_scale", options.fixed_input_texel_scale},
         {"texture_scale_steps", options.texture_scale_steps},
         {"max_paper_l2_stretch", options.max_paper_l2_stretch},
         {"max_paper_linf_stretch", options.max_paper_linf_stretch},
         {"adaptive_chart_scales", options.adaptive_chart_scales},
         {"candidate_merge_orbits", options.candidate_merge_orbits}};
    json["initial_state"] = state_json(result.initial_state, repeats);
    if (result.certified_unshared_fallback_state.has_value()) {
        json["certified_unshared_fallback_state"] = state_json(
            *result.certified_unshared_fallback_state, repeats);
    }
    json["unshared_fallback_selected"] =
        result.unshared_fallback_selected;
    json["beam_terminated_early"] = result.beam_terminated_early;
    json["beam_termination_reason"] = result.beam_termination_reason;
    json["beam_best_state"] = state_json(result.beam_best_state, repeats);
    json["final_state"] = state_json(result.best_state, repeats);
    json["counts"] =
        {{"generated_states", result.generated_state_count},
         {"valid_proxy_states", result.valid_proxy_state_count},
         {"packing_oracle_evaluations",
          result.packing_oracle_evaluation_count},
         {"reused_proxy_states", result.reused_proxy_state_count},
         {"reused_packing_certificates",
          result.reused_packing_certificate_count},
         {"certified_fallback_reinsertions",
          result.certified_fallback_reinsertion_count},
         {"pareto_rescue_evaluations",
          result.pareto_rescue_evaluation_count},
         {"parameterization_cache_hits",
          result.parameterization_cache_hits},
         {"parameterization_cache_misses",
          result.parameterization_cache_misses}};
    json["depths"] = nlohmann::ordered_json::array();
    for (const BeamDepthRecord& depth : result.depths) {
        nlohmann::ordered_json states = nlohmann::ordered_json::array();
        for (const BeamStateSnapshot& snapshot : depth.retained_states) {
            states.push_back(
                {{"state", state_json(snapshot.state, repeats)},
                 {"proxy", proxy_json(snapshot.proxy)},
                 {"packing_oracle_evaluated",
                  snapshot.packing_oracle_evaluated}});
        }
        json["depths"].push_back(
            {{"depth", depth.depth},
             {"decision_kind", depth.decision_kind},
             {"decision_id", depth.decision_id},
             {"generated_count", depth.generated_count},
             {"valid_count", depth.valid_count},
             {"pareto_count", depth.pareto_count},
             {"retained_count", depth.retained_count},
             {"packing_oracle_evaluations",
              depth.packing_oracle_evaluations},
             {"retained_states", std::move(states)}});
    }
    if (result.local_refinement.has_value()) {
        json["local_refinement"] =
            {{"accepted_move_count",
              result.local_refinement->accepted_move_count},
             {"completed_iterations",
              result.local_refinement->completed_iterations}};
    }
    if (!result.failure_reason.empty()) {
        json["failure_reason"] = result.failure_reason;
    }
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Unable to open Pareto-beam log: " +
                                 path.string());
    }
    output << json.dump(2) << '\n';
    if (!output) {
        throw std::runtime_error("Failed while writing Pareto-beam log: " +
                                 path.string());
    }
}

}  // namespace sharedatlas
