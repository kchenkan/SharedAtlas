#include "sharedatlas/search.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

#include "sharedatlas/distortion.hpp"
#include "sharedatlas/self_overlap.hpp"

namespace sharedatlas {
namespace {

struct EvaluatedState {
    bool valid = false;
    SearchState state;
    Mesh mesh;
    ReusePackingContext context;
    MaxScaleResult scale;
    double parameterization_time_ms = 0.0;
    std::string failure_reason;
};

struct Candidate {
    SearchMoveType move = SearchMoveType::Merge;
    int target_id = -1;
    int target_component_id = -1;
    EvaluatedState evaluation;
    std::size_t record_index = 0;
};

bool contains_orbit(const std::vector<int>& orbits, int orbit_id) {
    return std::binary_search(orbits.begin(), orbits.end(), orbit_id);
}

void insert_orbit(std::vector<int>& orbits, int orbit_id) {
    orbits.insert(std::lower_bound(orbits.begin(), orbits.end(), orbit_id),
                  orbit_id);
}

void erase_orbit(std::vector<int>& orbits, int orbit_id) {
    const auto iterator = std::lower_bound(orbits.begin(), orbits.end(), orbit_id);
    if (iterator != orbits.end() && *iterator == orbit_id) {
        orbits.erase(iterator);
    }
}

double scale_comparison_tolerance(const SearchState& a, const SearchState& b,
                                  const LocalSearchOptions& options) {
    return std::max(
        1e-9, options.scale_search_relative_tolerance *
                  std::max({1.0, std::abs(a.max_common_texel_scale),
                            std::abs(b.max_common_texel_scale)}));
}

// Returns positive when a is better, negative when b is better, and zero when
// their complete certified objective tuples are equivalent.
int compare_objective(const SearchState& a, const SearchState& b,
                      const LocalSearchOptions& options) {
    if (options.minimize_texture_size) {
        if (a.allocated_atlas_pixels != b.allocated_atlas_pixels) {
            return a.allocated_atlas_pixels < b.allocated_atlas_pixels ? 1 : -1;
        }
        if (std::abs(a.paper_linf_stretch - b.paper_linf_stretch) > 1e-12) {
            return a.paper_linf_stretch < b.paper_linf_stretch ? 1 : -1;
        }
        if (std::abs(a.paper_l2_stretch - b.paper_l2_stretch) > 1e-12) {
            return a.paper_l2_stretch < b.paper_l2_stretch ? 1 : -1;
        }
    } else if (!options.normalize_chart_areas && a.paper_l2_stretch > 0.0 &&
        b.paper_l2_stretch > 0.0 &&
        std::abs(a.paper_l2_stretch - b.paper_l2_stretch) > 1e-12) {
        return a.paper_l2_stretch < b.paper_l2_stretch ? 1 : -1;
    }
    if (!options.minimize_texture_size) {
        const double scale_tolerance = scale_comparison_tolerance(a, b, options);
        if (a.max_common_texel_scale >
            b.max_common_texel_scale + scale_tolerance) {
            return 1;
        }
        if (b.max_common_texel_scale >
            a.max_common_texel_scale + scale_tolerance) {
            return -1;
        }
    }
    constexpr double occupancy_tolerance = 1e-12;
    if (a.gutter_aware_occupancy >
        b.gutter_aware_occupancy + occupancy_tolerance) {
        return 1;
    }
    if (b.gutter_aware_occupancy >
        a.gutter_aware_occupancy + occupancy_tolerance) {
        return -1;
    }
    if (a.allocated_atlas_pixels != b.allocated_atlas_pixels) {
        return a.allocated_atlas_pixels < b.allocated_atlas_pixels ? 1 : -1;
    }
    constexpr double seam_tolerance = 1e-10;
    if (a.seam_length_raw + seam_tolerance < b.seam_length_raw) {
        return 1;
    }
    if (b.seam_length_raw + seam_tolerance < a.seam_length_raw) {
        return -1;
    }
    if (a.physical_chart_count != b.physical_chart_count) {
        return a.physical_chart_count < b.physical_chart_count ? 1 : -1;
    }
    if (a.canonical_chart_count != b.canonical_chart_count) {
        return a.canonical_chart_count < b.canonical_chart_count ? 1 : -1;
    }
    return 0;
}

EvaluatedState evaluate_state(const Mesh& original_mesh,
                              const RepeatModel& repeats,
                              const OrbitGraph& graph,
                              const SearchState& requested,
                              const LocalSearchOptions& options,
                              ParameterizationCache& cache,
    double& accumulated_packer_time_ms) {
    EvaluatedState evaluated;
    const RepeatModel active_repeats = rebase_repeat_canonicals(
        repeats, requested.canonical_repeat_components);
    SynchronizedMergeResult rebuilt;
    if (requested.merged_boundary_orbits.empty()) {
        // Preserve the original UVs in the no-merge state. Canonical transfer
        // is applied selectively later by prepare_reuse_packing.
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
    evaluated.parameterization_time_ms = rebuilt.parameterization_time_ms;
    if (!rebuilt.valid) {
        evaluated.failure_reason = rebuilt.failure_reason;
        return evaluated;
    }

    try {
        std::optional<PaperStretchMetrics> texture_stretch;
        evaluated.mesh = rebuilt.mesh;
        evaluated.context = prepare_reuse_packing(
            evaluated.mesh, active_repeats, requested.shared_repeat_groups,
            options.normalize_chart_areas);
        const DistortionSummary distortion = compute_distortion(
            evaluated.context.physical_mesh,
            evaluated.context.physical_topology);
        if (distortion.flip_count != 0 || distortion.degenerate_3d_count != 0 ||
            distortion.degenerate_uv_count != 0) {
            evaluated.failure_reason =
                "Candidate has flipped or degenerate physical UV triangles";
            return evaluated;
        }
        if (distortion.conformal.maximum >
                options.merge_constraints.max_conformal_stretch ||
            distortion.area_stretch.maximum >
                options.merge_constraints.max_normalized_area_stretch) {
            evaluated.failure_reason =
                "Candidate exceeds a global distortion limit";
            return evaluated;
        }
        const SelfOverlapResult overlap = detect_self_overlap(
            evaluated.context.physical_mesh,
            evaluated.context.physical_topology);
        if (!overlap.overlapping_triangle_pairs.empty()) {
            evaluated.failure_reason =
                "Candidate has positive-area UV self-overlap";
            return evaluated;
        }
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
            quality_options.multi_start_count =
                options.packing_multi_start_count;
            quality_options.packing_oracle = options.packing_oracle;
            quality_options.run_unbounded_xatlas =
                options.run_unbounded_xatlas;
            quality_options.run_silhouette_compaction =
                options.run_silhouette_compaction;
            TextureQualityPackingResult quality =
                minimize_texture_area_with_quality(
                    original_mesh, evaluated.context, quality_options);
            if (!quality.found_feasible) {
                evaluated.failure_reason = quality.failure_reason;
                return evaluated;
            }
            evaluated.scale = std::move(quality.scale);
            texture_stretch = quality.stretch;
        } else {
            evaluated.scale = find_max_common_texel_scale(
                evaluated.context.canonical_packing_input, options.resolution,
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
            evaluated.scale.accumulated_packer_time_ms;
        if (!evaluated.scale.found_feasible ||
            !evaluated.scale.packing.feasible ||
            !evaluated.scale.packing.validation.valid) {
            evaluated.failure_reason = evaluated.scale.packing.failure_reason.empty()
                                           ? "No certified packing was found"
                                           : evaluated.scale.packing.failure_reason;
            return evaluated;
        }
        evaluated.state = requested;
        if (!options.normalize_chart_areas) {
            const FinalUvLayout layout = transfer_packed_uvs(
                evaluated.context, evaluated.scale.packing,
                options.resolution);
            const PaperStretchMetrics stretch = texture_stretch.has_value()
                ? *texture_stretch
                : compute_paper_stretch(
                      original_mesh, layout,
                      options.input_texture_resolution);
            evaluated.state.paper_l2_stretch = stretch.l2;
            evaluated.state.paper_linf_stretch = stretch.linf;
            if (stretch.l2 > options.max_paper_l2_stretch + 1e-12 ||
                stretch.linf > options.max_paper_linf_stretch + 1e-12) {
                evaluated.failure_reason =
                    "Candidate exceeds a hard paper L2/Linf stretch limit";
                return evaluated;
            }
        }
        evaluated.state.max_common_texel_scale =
            evaluated.scale.max_common_texel_scale;
        evaluated.state.gutter_aware_occupancy =
            evaluated.scale.packing.validation.occupancy;
        evaluated.state.allocated_atlas_pixels =
            static_cast<std::uint64_t>(evaluated.scale.packing.width) *
            evaluated.scale.packing.height;
        evaluated.state.seam_length_raw =
            evaluated.context.physical_topology.seam_length_raw;
        evaluated.state.physical_chart_count =
            evaluated.context.physical_chart_count;
        evaluated.state.canonical_chart_count =
            evaluated.context.canonical_chart_count;
        evaluated.state.reuse_factor = evaluated.context.reuse_factor;
        evaluated.valid = true;
    } catch (const std::exception& error) {
        evaluated.failure_reason = error.what();
    }
    return evaluated;
}

SearchMoveRecord make_record(int iteration, SearchMoveType move, int target_id,
                             int target_component_id,
                             const SearchState& before,
                             const EvaluatedState& candidate) {
    SearchMoveRecord record;
    record.iteration = iteration;
    record.move = move;
    record.target_id = target_id;
    record.target_component_id = target_component_id;
    record.candidate_valid = candidate.valid;
    record.before_paper_l2 = before.paper_l2_stretch;
    record.before_paper_linf = before.paper_linf_stretch;
    record.before_scale = before.max_common_texel_scale;
    record.before_occupancy = before.gutter_aware_occupancy;
    record.before_allocated_atlas_pixels = before.allocated_atlas_pixels;
    record.before_seam_length = before.seam_length_raw;
    record.before_physical_charts = before.physical_chart_count;
    record.before_canonical_charts = before.canonical_chart_count;
    if (candidate.valid) {
        record.candidate_paper_l2 = candidate.state.paper_l2_stretch;
        record.candidate_paper_linf = candidate.state.paper_linf_stretch;
        record.candidate_scale = candidate.state.max_common_texel_scale;
        record.candidate_occupancy =
            candidate.state.gutter_aware_occupancy;
        record.candidate_allocated_atlas_pixels =
            candidate.state.allocated_atlas_pixels;
        record.candidate_seam_length = candidate.state.seam_length_raw;
        record.candidate_physical_charts = candidate.state.physical_chart_count;
        record.candidate_canonical_charts = candidate.state.canonical_chart_count;
    }
    record.reason = candidate.valid ? "Objective not improved"
                                    : candidate.failure_reason;
    return record;
}

nlohmann::ordered_json state_to_json(const SearchState& state,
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
    json["effective_texel_density"] =
        state.max_common_texel_scale * state.max_common_texel_scale;
    json["gutter_aware_occupancy"] = state.gutter_aware_occupancy;
    json["allocated_atlas_pixels"] = state.allocated_atlas_pixels;
    json["seam_length_raw"] = state.seam_length_raw;
    json["physical_chart_count"] = state.physical_chart_count;
    json["canonical_chart_count"] = state.canonical_chart_count;
    json["reuse_factor"] = state.reuse_factor;
    return json;
}

}  // namespace

const char* search_move_type_name(SearchMoveType move) {
    switch (move) {
        case SearchMoveType::Merge:
            return "merge";
        case SearchMoveType::Restore:
            return "restore";
        case SearchMoveType::Share:
            return "share";
        case SearchMoveType::Unshare:
            return "unshare";
        case SearchMoveType::Recanonicalize:
            return "recanonicalize";
    }
    return "unknown";
}

LocalSearchResult run_packing_aware_local_search(
    const Mesh& original_mesh, const RepeatModel& repeats,
    const OrbitGraph& graph, const LocalSearchOptions& options) {
    std::vector<bool> decisions = default_share_decisions(repeats);
    if (!options.initialize_may_share_as_shared) {
        for (std::size_t index = 0; index < repeats.groups.size(); ++index) {
            if (repeats.groups[index].permission == ReusePermission::MayShare) {
                decisions[index] = false;
            }
        }
    }
    return run_packing_aware_local_search_from_state(
        original_mesh, repeats, graph, {}, decisions, options,
        default_repeat_canonical_components(repeats));
}

LocalSearchResult run_packing_aware_local_search_from_state(
    const Mesh& original_mesh, const RepeatModel& repeats,
    const OrbitGraph& graph,
    const std::vector<int>& merged_boundary_orbits,
    const std::vector<bool>& shared_repeat_groups,
    const LocalSearchOptions& options,
    const std::vector<int>& canonical_repeat_components) {
    LocalSearchResult result;
    if (options.resolution <= 0 || options.gutter_px < 0 ||
        options.max_iterations < 0 ||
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
        result.failure_reason = "Local-search options are invalid";
        return result;
    }

    ParameterizationCache cache;
    SearchState initial_request;
    initial_request.merged_boundary_orbits = merged_boundary_orbits;
    std::sort(initial_request.merged_boundary_orbits.begin(),
              initial_request.merged_boundary_orbits.end());
    if (std::adjacent_find(initial_request.merged_boundary_orbits.begin(),
                           initial_request.merged_boundary_orbits.end()) !=
        initial_request.merged_boundary_orbits.end()) {
        result.failure_reason =
            "Initial local-search boundary-orbit IDs must be unique";
        return result;
    }
    initial_request.shared_repeat_groups = shared_repeat_groups;
    initial_request.canonical_repeat_components =
        canonical_repeat_components.empty()
            ? default_repeat_canonical_components(repeats)
            : canonical_repeat_components;
    EvaluatedState current = evaluate_state(
        original_mesh, repeats, graph, initial_request, options, cache,
        result.accumulated_packer_time_ms);
    result.parameterization_time_ms += current.parameterization_time_ms;
    if (!current.valid) {
        result.failure_reason = "Initial state is invalid: " +
                                current.failure_reason;
        result.parameterization_cache_hits = cache.hits;
        result.parameterization_cache_misses = cache.misses;
        return result;
    }
    result.initial_state = current.state;

    for (int iteration = 0; iteration < options.max_iterations; ++iteration) {
        std::vector<Candidate> candidates;
        auto evaluate_candidate = [&](SearchMoveType move, int target_id,
                                      int target_component_id,
                                      SearchState request) {
            EvaluatedState evaluated = evaluate_state(
                original_mesh, repeats, graph, request, options, cache,
                result.accumulated_packer_time_ms);
            result.parameterization_time_ms +=
                evaluated.parameterization_time_ms;
            const std::size_t record_index = result.moves.size();
            result.moves.push_back(
                make_record(iteration, move, target_id, target_component_id,
                            current.state, evaluated));
            candidates.push_back(
                Candidate{move, target_id, target_component_id,
                          std::move(evaluated), record_index});
        };

        if (options.enable_merge_moves) {
          for (const BoundaryOrbit& orbit : graph.boundary_orbits) {
            SearchState request = current.state;
            if (contains_orbit(request.merged_boundary_orbits, orbit.id)) {
                erase_orbit(request.merged_boundary_orbits, orbit.id);
                evaluate_candidate(SearchMoveType::Restore, orbit.id,
                                   -1,
                                   std::move(request));
            } else {
                insert_orbit(request.merged_boundary_orbits, orbit.id);
                evaluate_candidate(SearchMoveType::Merge, orbit.id,
                                   -1,
                                   std::move(request));
            }
          }
        }
        if (options.enable_reuse_moves) {
          for (std::size_t group_index = 0; group_index < repeats.groups.size();
               ++group_index) {
            if (repeats.groups[group_index].permission !=
                ReusePermission::MayShare) {
                continue;
            }
            const bool was_shared =
                current.state.shared_repeat_groups[group_index];
            const RepeatGroup& group = repeats.groups[group_index];
            std::vector<int> components{group.canonical_component_id};
            for (const RepeatMember& member : group.members) {
                components.push_back(member.component_id);
            }
            std::sort(components.begin(), components.end());
            if (was_shared) {
                SearchState request = current.state;
                request.shared_repeat_groups[group_index] = false;
                request.canonical_repeat_components[group_index] =
                    group.canonical_component_id;
                evaluate_candidate(SearchMoveType::Unshare,
                                   static_cast<int>(group_index), -1,
                                   std::move(request));
                for (const int component : components) {
                    if (component ==
                        current.state.canonical_repeat_components[group_index]) {
                        continue;
                    }
                    request = current.state;
                    request.canonical_repeat_components[group_index] = component;
                    evaluate_candidate(SearchMoveType::Recanonicalize,
                                       static_cast<int>(group_index), component,
                                       std::move(request));
                }
            } else {
                for (const int component : components) {
                    SearchState request = current.state;
                    request.shared_repeat_groups[group_index] = true;
                    request.canonical_repeat_components[group_index] = component;
                    evaluate_candidate(SearchMoveType::Share,
                                       static_cast<int>(group_index), component,
                                       std::move(request));
                }
            }
          }
        }

        std::optional<std::size_t> best_candidate;
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            const Candidate& candidate = candidates[index];
            if (!candidate.evaluation.valid ||
                compare_objective(candidate.evaluation.state, current.state,
                                  options) <= 0) {
                continue;
            }
            if (!best_candidate.has_value() ||
                compare_objective(
                    candidate.evaluation.state,
                    candidates[*best_candidate].evaluation.state,
                    options) > 0) {
                best_candidate = index;
            }
        }

        ++result.completed_iterations;
        if (!best_candidate.has_value()) {
            break;
        }
        Candidate& winner = candidates[*best_candidate];
        SearchMoveRecord& accepted = result.moves[winner.record_index];
        accepted.accepted = true;
        accepted.reason = "Accepted as the best lexicographic improvement";
        for (Candidate& candidate : candidates) {
            SearchMoveRecord& record = result.moves[candidate.record_index];
            if (&candidate != &winner && candidate.evaluation.valid &&
                compare_objective(candidate.evaluation.state, current.state,
                                  options) > 0) {
                record.reason = "Rejected in favor of a better candidate";
            }
        }
        current = std::move(winner.evaluation);
        ++result.accepted_move_count;
    }

    result.valid = true;
    result.best_state = current.state;
    result.best_mesh = std::move(current.mesh);
    result.best_context = std::move(current.context);
    result.best_scale = std::move(current.scale);
    result.parameterization_cache_hits = cache.hits;
    result.parameterization_cache_misses = cache.misses;
    return result;
}

void write_search_log(const LocalSearchResult& result,
                      const RepeatModel& repeats,
                      const LocalSearchOptions& options,
                      const std::filesystem::path& path) {
    nlohmann::ordered_json json;
    json["version"] = 1;
    json["valid"] = result.valid;
    json["resolution"] = options.resolution;
    json["gutter_px"] = options.gutter_px;
    json["max_iterations"] = options.max_iterations;
    json["merge_moves"] = options.enable_merge_moves;
    json["reuse_moves"] = options.enable_reuse_moves;
    json["quarter_turn_rotation"] = options.allow_quarter_turn_rotation;
    json["free_rotation"] = options.allow_free_rotation;
    json["packing_multi_start_count"] = options.packing_multi_start_count;
    json["packing_oracle"] = packing_oracle_name(options.packing_oracle);
    json["unbounded_xatlas"] = options.run_unbounded_xatlas;
    json["silhouette_compaction"] = options.run_silhouette_compaction;
    json["normalize_chart_areas"] = options.normalize_chart_areas;
    json["minimize_texture_size"] = options.minimize_texture_size;
    json["input_texture_resolution"] = options.input_texture_resolution;
    json["fixed_input_texel_scale"] = options.fixed_input_texel_scale;
    json["texture_scale_steps"] = options.texture_scale_steps;
    json["max_paper_l2_stretch"] = options.max_paper_l2_stretch;
    json["max_paper_linf_stretch"] = options.max_paper_linf_stretch;
    json["adaptive_chart_scales"] = options.adaptive_chart_scales;
    json["objective_order"] = options.minimize_texture_size
        ? nlohmann::ordered_json{"allocated_atlas_pixels",
                                 "paper_linf_stretch",
                                 "paper_l2_stretch",
                                 "gutter_aware_occupancy",
                                 "seam_length_raw",
                                 "physical_chart_count",
                                 "canonical_chart_count"}
        : nlohmann::ordered_json{"paper_l2_stretch_when_fixed_input",
                                 "max_common_texel_scale",
                                 "gutter_aware_occupancy",
                                 "allocated_atlas_pixels",
                                 "seam_length_raw",
                                 "physical_chart_count",
                                 "canonical_chart_count"};
    json["initial_state"] = state_to_json(result.initial_state, repeats);
    json["final_state"] = state_to_json(result.best_state, repeats);
    json["completed_iterations"] = result.completed_iterations;
    json["accepted_move_count"] = result.accepted_move_count;
    json["parameterization_cache"] =
        {{"hits", result.parameterization_cache_hits},
         {"misses", result.parameterization_cache_misses}};
    json["moves"] = nlohmann::ordered_json::array();
    for (const SearchMoveRecord& move : result.moves) {
        nlohmann::ordered_json target;
        if (move.move == SearchMoveType::Share ||
            move.move == SearchMoveType::Unshare ||
            move.move == SearchMoveType::Recanonicalize) {
            target["kind"] = "repeat_group";
            target["index"] = move.target_id;
            target["id"] = repeats.groups.at(
                static_cast<std::size_t>(move.target_id)).id;
            if (move.target_component_id >= 0) {
                target["canonical_component"] = move.target_component_id;
            }
        } else {
            target["kind"] = "boundary_orbit";
            target["id"] = move.target_id;
        }
        json["moves"].push_back(
            {{"iteration", move.iteration},
             {"move", search_move_type_name(move.move)},
             {"target", std::move(target)},
             {"candidate_valid", move.candidate_valid},
              {"accepted", move.accepted},
              {"before_paper_l2", move.before_paper_l2},
              {"candidate_paper_l2", move.candidate_paper_l2},
              {"before_paper_linf", move.before_paper_linf},
              {"candidate_paper_linf", move.candidate_paper_linf},
              {"before_scale", move.before_scale},
              {"candidate_scale", move.candidate_scale},
              {"before_occupancy", move.before_occupancy},
              {"candidate_occupancy", move.candidate_occupancy},
              {"before_allocated_atlas_pixels",
               move.before_allocated_atlas_pixels},
              {"candidate_allocated_atlas_pixels",
               move.candidate_allocated_atlas_pixels},
             {"before_seam_length_raw", move.before_seam_length},
             {"candidate_seam_length_raw", move.candidate_seam_length},
             {"before_physical_chart_count", move.before_physical_charts},
             {"candidate_physical_chart_count", move.candidate_physical_charts},
             {"before_canonical_chart_count", move.before_canonical_charts},
             {"candidate_canonical_chart_count", move.candidate_canonical_charts},
             {"reason", move.reason}});
    }
    if (!result.failure_reason.empty()) {
        json["failure_reason"] = result.failure_reason;
    }
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Unable to open local-search log: " +
                                 path.string());
    }
    output << json.dump(2) << '\n';
    if (!output) {
        throw std::runtime_error("Failed while writing local-search log: " +
                                 path.string());
    }
}

}  // namespace sharedatlas
