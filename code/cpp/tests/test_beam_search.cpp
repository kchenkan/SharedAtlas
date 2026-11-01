#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>

#include "sharedatlas/beam_search.hpp"

namespace {

std::filesystem::path fixture(const char* name) {
    return std::filesystem::path(SHAREDATLAS_SOURCE_DIR) / "data" / "synthetic" /
           name;
}

struct BeamFixture {
    sharedatlas::Mesh mesh =
        sharedatlas::load_obj(fixture("four_split_rectangles.obj"));
    sharedatlas::RepeatModel repeats = sharedatlas::load_repeat_manifest(
        fixture("four_split_rectangles_repeats.json"), mesh);
    sharedatlas::Mesh canonicalized =
        sharedatlas::transfer_canonical_uvs(mesh, repeats);
    sharedatlas::ChartTopology topology =
        sharedatlas::extract_uv_charts(canonicalized);
    sharedatlas::OrbitGraph graph =
        sharedatlas::build_orbit_graph(canonicalized, topology, repeats);
};

sharedatlas::ParetoBeamOptions beam_options() {
    sharedatlas::ParetoBeamOptions options;
    options.resolution = 128;
    options.gutter_px = 4;
    options.beam_width = 4;
    options.oracle_interval = 1;
    options.final_local_iterations = 2;
    return options;
}

}  // namespace

TEST_CASE("Pareto beam selects the packing-improving synchronized topology") {
    const BeamFixture data;
    const auto result = sharedatlas::run_hierarchical_pareto_beam_search(
        data.mesh, data.repeats, data.graph, beam_options());

    INFO(result.failure_reason);
    REQUIRE(result.valid);
    REQUIRE(result.best_state.merged_boundary_orbits == std::vector<int>{0});
    REQUIRE(result.best_state.max_common_texel_scale >
            result.initial_state.max_common_texel_scale);
    REQUIRE(result.best_state.physical_chart_count == 4);
    REQUIRE(result.best_state.canonical_chart_count == 1);
    REQUIRE(result.depths.size() == 2);
    REQUIRE(result.depths.front().decision_kind == "repeat_group");
    // One unshared branch plus one shared branch per possible canonical
    // representative (four exact components).
    REQUIRE(result.depths.front().generated_count == 5);
    REQUIRE(result.depths.front().valid_count == 5);
    REQUIRE(result.packing_oracle_evaluation_count >= 2);
    REQUIRE(result.reused_proxy_state_count > 0);
    REQUIRE(result.reused_packing_certificate_count > 0);
    REQUIRE(result.local_refinement.has_value());
}

TEST_CASE("Paper beam retains a certified all-unshared quality fallback") {
    BeamFixture data;
    data.repeats.groups.front().permission =
        sharedatlas::ReusePermission::MayShare;
    auto options = beam_options();
    options.normalize_chart_areas = false;
    options.beam_width = 1;
    options.enable_pareto_pruning = false;
    options.enable_final_local_refinement = false;
    options.candidate_merge_orbits = {0};
    const auto result = sharedatlas::run_hierarchical_pareto_beam_search(
        data.mesh, data.repeats, data.graph, options);

    INFO(result.failure_reason);
    REQUIRE(result.valid);
    REQUIRE(result.certified_unshared_fallback_state.has_value());
    REQUIRE(result.certified_unshared_fallback_state->shared_repeat_groups ==
            std::vector<bool>{false});
    REQUIRE(result.best_state.paper_l2_stretch <=
            result.certified_unshared_fallback_state->paper_l2_stretch + 1e-12);
    REQUIRE(result.best_state.paper_l2_stretch >= 1.0 - 1e-9);
}

TEST_CASE("An explicitly unshared beam start is retained as its fallback") {
    BeamFixture data;
    data.repeats.groups.front().permission =
        sharedatlas::ReusePermission::MayShare;
    auto options = beam_options();
    options.initialize_may_share_as_shared = false;
    options.beam_width = 1;
    options.enable_pareto_pruning = true;
    options.enable_final_local_refinement = false;
    options.enable_merge_decisions = false;

    const auto result = sharedatlas::run_hierarchical_pareto_beam_search(
        data.mesh, data.repeats, data.graph, options);

    INFO(result.failure_reason);
    REQUIRE(result.valid);
    REQUIRE(result.certified_unshared_fallback_state.has_value());
    REQUIRE(result.certified_unshared_fallback_state->shared_repeat_groups ==
            std::vector<bool>{false});
}

TEST_CASE("Texture beam searches non-default canonical representatives") {
    const sharedatlas::Mesh mesh =
        sharedatlas::load_obj(fixture("four_squares.obj"));
    const sharedatlas::RepeatModel repeats =
        sharedatlas::load_repeat_manifest(
            fixture("four_squares_repeats.json"), mesh);
    const sharedatlas::Mesh canonicalized =
        sharedatlas::transfer_canonical_uvs(mesh, repeats);
    const sharedatlas::ChartTopology topology =
        sharedatlas::extract_uv_charts(canonicalized);
    const sharedatlas::OrbitGraph graph =
        sharedatlas::build_orbit_graph(canonicalized, topology, repeats);

    sharedatlas::ParetoBeamOptions options;
    options.resolution = 512;
    options.input_texture_resolution = 64;
    options.gutter_px = 2;
    options.beam_width = 8;
    options.oracle_interval = 1;
    options.enable_merge_decisions = false;
    options.enable_pareto_pruning = false;
    options.enable_final_local_refinement = false;
    options.initialize_may_share_as_shared = false;
    options.normalize_chart_areas = false;
    options.minimize_texture_size = true;
    options.fixed_input_texel_scale = 0.5;
    options.texture_scale_steps = 8;
    options.max_paper_l2_stretch = 2.1;
    options.max_paper_linf_stretch = 2.1;
    options.packing_oracle = sharedatlas::PackingOracle::IntegerOnly;
    options.packing_multi_start_count = 2;

    const auto result = sharedatlas::run_hierarchical_pareto_beam_search(
        mesh, repeats, graph, options);
    INFO(result.failure_reason);
    REQUIRE(result.valid);
    REQUIRE(result.best_state.shared_repeat_groups ==
            std::vector<bool>{true});
    REQUIRE(result.best_state.canonical_repeat_components ==
            std::vector<int>{1});
    REQUIRE(result.best_state.paper_linf_stretch <= 2.1);
    REQUIRE(result.best_state.canonical_chart_count == 1);
}

TEST_CASE("Packing feedback rescues a proxy-pruned oracle frontier") {
    const sharedatlas::Mesh mesh =
        sharedatlas::load_obj(fixture("four_squares.obj"));
    const sharedatlas::RepeatModel repeats =
        sharedatlas::load_repeat_manifest(
            fixture("four_squares_repeats.json"), mesh);
    const sharedatlas::Mesh canonicalized =
        sharedatlas::transfer_canonical_uvs(mesh, repeats);
    const sharedatlas::ChartTopology topology =
        sharedatlas::extract_uv_charts(canonicalized);
    const sharedatlas::OrbitGraph graph =
        sharedatlas::build_orbit_graph(canonicalized, topology, repeats);

    sharedatlas::ParetoBeamOptions options;
    options.resolution = 512;
    options.input_texture_resolution = 64;
    options.gutter_px = 2;
    options.beam_width = 1;
    options.oracle_interval = 1;
    options.enable_merge_decisions = false;
    options.enable_pareto_pruning = true;
    options.enable_final_local_refinement = false;
    options.initialize_may_share_as_shared = false;
    options.normalize_chart_areas = false;
    options.minimize_texture_size = true;
    options.fixed_input_texel_scale = 0.5;
    options.texture_scale_steps = 8;
    options.max_paper_l2_stretch = 2.01;
    options.max_paper_linf_stretch = 2.01;
    options.packing_oracle = sharedatlas::PackingOracle::IntegerOnly;
    options.packing_multi_start_count = 1;

    const auto result = sharedatlas::run_hierarchical_pareto_beam_search(
        mesh, repeats, graph, options);
    INFO(result.failure_reason);
    REQUIRE(result.valid);
    REQUIRE(result.certified_unshared_fallback_state.has_value());
    REQUIRE(result.certified_fallback_reinsertion_count > 0);
    REQUIRE(result.pareto_rescue_evaluation_count > 0);
}

TEST_CASE("Beam rejects an out-of-range candidate merge orbit") {
    const BeamFixture data;
    auto options = beam_options();
    options.candidate_merge_orbits = {99};
    const auto result = sharedatlas::run_hierarchical_pareto_beam_search(
        data.mesh, data.repeats, data.graph, options);

    REQUIRE_FALSE(result.valid);
    REQUIRE(result.failure_reason.find("out of range") != std::string::npos);
}

TEST_CASE("Proxy-only beam remains certifiable at its final selected state") {
    const BeamFixture data;
    auto options = beam_options();
    options.enable_packing_feedback = false;
    options.enable_final_local_refinement = false;
    const auto result = sharedatlas::run_hierarchical_pareto_beam_search(
        data.mesh, data.repeats, data.graph, options);

    INFO(result.failure_reason);
    REQUIRE(result.valid);
    REQUIRE(result.best_scale.found_feasible);
    REQUIRE(result.best_scale.packing.validation.valid);
    REQUIRE(result.best_state.merged_boundary_orbits == std::vector<int>{0});
}

TEST_CASE("Beam ablation can disable topology decisions") {
    BeamFixture data;
    auto options = beam_options();
    options.enable_merge_decisions = false;
    options.enable_final_local_refinement = false;
    const auto result = sharedatlas::run_hierarchical_pareto_beam_search(
        data.mesh, data.repeats, data.graph, options);

    INFO(result.failure_reason);
    REQUIRE(result.valid);
    REQUIRE(result.best_state.merged_boundary_orbits.empty());
    REQUIRE(result.best_state.shared_repeat_groups == std::vector<bool>{true});
    REQUIRE(result.depths.size() == 1);
    REQUIRE(result.depths.front().decision_kind == "repeat_group");
}

TEST_CASE("Pareto-beam logs reproduce deterministic retained decisions") {
    const BeamFixture data;
    const auto options = beam_options();
    const auto first = sharedatlas::run_hierarchical_pareto_beam_search(
        data.mesh, data.repeats, data.graph, options);
    const auto second = sharedatlas::run_hierarchical_pareto_beam_search(
        data.mesh, data.repeats, data.graph, options);
    REQUIRE(first.valid);
    REQUIRE(second.valid);
    REQUIRE(first.best_state.merged_boundary_orbits ==
            second.best_state.merged_boundary_orbits);
    REQUIRE(first.best_state.shared_repeat_groups ==
            second.best_state.shared_repeat_groups);
    REQUIRE(first.best_state.max_common_texel_scale ==
            Catch::Approx(second.best_state.max_common_texel_scale));

    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        "sharedatlas_pareto_beam_test.json";
    sharedatlas::write_beam_search_log(first, data.repeats, options, path);
    std::ifstream input(path);
    nlohmann::json json;
    input >> json;
    REQUIRE(json.at("valid").get<bool>());
    REQUIRE(json.at("depths").size() == 2);
    REQUIRE(json.at("counts").at("packing_oracle_evaluations").get<int>() >= 2);
    REQUIRE(json.contains("certified_unshared_fallback_state"));
}
