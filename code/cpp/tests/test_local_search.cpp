#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>

#include "sharedatlas/search.hpp"

namespace {

std::filesystem::path fixture(const char* name) {
    return std::filesystem::path(SHAREDATLAS_SOURCE_DIR) / "data" / "synthetic" /
           name;
}

struct SearchFixture {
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

sharedatlas::LocalSearchOptions search_options() {
    sharedatlas::LocalSearchOptions options;
    options.resolution = 128;
    options.gutter_px = 4;
    options.max_iterations = 4;
    return options;
}

sharedatlas::Mesh overlapping_fan() {
    sharedatlas::Mesh mesh;
    mesh.positions.push_back({0.0, 0.0, 0.0});
    mesh.texcoords.push_back({0.0, 0.0});
    constexpr int boundary_count = 8;
    constexpr double pi = 3.14159265358979323846;
    for (int index = 0; index < boundary_count; ++index) {
        const double geometry_angle =
            2.0 * pi * static_cast<double>(index) / boundary_count;
        const double uv_angle =
            2.0 * geometry_angle;
        mesh.positions.push_back(
            {std::cos(geometry_angle), std::sin(geometry_angle), 0.0});
        mesh.texcoords.push_back({std::cos(uv_angle), std::sin(uv_angle)});
    }
    for (int index = 0; index < boundary_count; ++index) {
        const int first = index + 1;
        const int second = (index + 1) % boundary_count + 1;
        mesh.triangles.push_back({{0, first, second}, {0, first, second}});
    }
    return mesh;
}

}  // namespace

TEST_CASE("Actual-packing local search accepts the synchronized merge") {
    const SearchFixture data;
    const auto result = sharedatlas::run_packing_aware_local_search(
        data.mesh, data.repeats, data.graph, search_options());

    INFO(result.failure_reason);
    REQUIRE(result.valid);
    REQUIRE(result.best_state.merged_boundary_orbits == std::vector<int>{0});
    REQUIRE(result.best_state.max_common_texel_scale >
            result.initial_state.max_common_texel_scale);
    REQUIRE(result.best_state.gutter_aware_occupancy > 0.0);
    REQUIRE(result.best_state.allocated_atlas_pixels > 0);
    REQUIRE(result.best_state.physical_chart_count == 4);
    REQUIRE(result.best_state.canonical_chart_count == 1);
    REQUIRE(result.best_state.seam_length_raw == Catch::Approx(0.0));
    REQUIRE(result.accepted_move_count == 1);

    const auto accepted = std::find_if(
        result.moves.begin(), result.moves.end(),
        [](const sharedatlas::SearchMoveRecord& move) {
            return move.move == sharedatlas::SearchMoveType::Merge &&
                   move.target_id == 0 && move.accepted;
        });
    REQUIRE(accepted != result.moves.end());
    const auto rejected_restore = std::find_if(
        result.moves.begin(), result.moves.end(),
        [](const sharedatlas::SearchMoveRecord& move) {
            return move.move == sharedatlas::SearchMoveType::Restore &&
                   move.target_id == 0 && !move.accepted;
        });
    REQUIRE(rejected_restore != result.moves.end());
}

TEST_CASE("May-share groups generate a certified unshare neighbor") {
    SearchFixture data;
    data.repeats.groups.front().permission =
        sharedatlas::ReusePermission::MayShare;
    const auto result = sharedatlas::run_packing_aware_local_search(
        data.mesh, data.repeats, data.graph, search_options());

    INFO(result.failure_reason);
    REQUIRE(result.valid);
    REQUIRE(result.best_state.shared_repeat_groups == std::vector<bool>{true});
    const auto unshare = std::find_if(
        result.moves.begin(), result.moves.end(),
        [](const sharedatlas::SearchMoveRecord& move) {
            return move.move == sharedatlas::SearchMoveType::Unshare &&
                   move.target_id == 0;
        });
    REQUIRE(unshare != result.moves.end());
    REQUIRE(unshare->candidate_valid);
    REQUIRE_FALSE(unshare->accepted);
}

TEST_CASE("Parameterizations are cached by the rebuilt final face set") {
    const SearchFixture data;
    sharedatlas::ParameterizationCache cache;
    const auto first = sharedatlas::apply_synchronized_merge_set(
        data.mesh, data.repeats, data.graph, {0}, {}, &cache);
    REQUIRE(first.valid);
    REQUIRE(cache.misses > 0);
    const int misses = cache.misses;

    const auto second = sharedatlas::apply_synchronized_merge_set(
        data.mesh, data.repeats, data.graph, {0}, {}, &cache);
    REQUIRE(second.valid);
    REQUIRE(cache.misses == misses);
    REQUIRE(cache.hits > 0);
}

TEST_CASE("Local-search decisions and JSON logs are deterministic") {
    const SearchFixture data;
    const auto options = search_options();
    const auto first = sharedatlas::run_packing_aware_local_search(
        data.mesh, data.repeats, data.graph, options);
    const auto second = sharedatlas::run_packing_aware_local_search(
        data.mesh, data.repeats, data.graph, options);
    REQUIRE(first.valid);
    REQUIRE(second.valid);
    REQUIRE(first.best_state.merged_boundary_orbits ==
            second.best_state.merged_boundary_orbits);
    REQUIRE(first.best_state.shared_repeat_groups ==
            second.best_state.shared_repeat_groups);
    REQUIRE(first.best_state.max_common_texel_scale ==
            Catch::Approx(second.best_state.max_common_texel_scale));
    REQUIRE(first.moves.size() == second.moves.size());
    for (std::size_t index = 0; index < first.moves.size(); ++index) {
        REQUIRE(first.moves[index].move == second.moves[index].move);
        REQUIRE(first.moves[index].target_id == second.moves[index].target_id);
        REQUIRE(first.moves[index].candidate_valid ==
                second.moves[index].candidate_valid);
        REQUIRE(first.moves[index].accepted == second.moves[index].accepted);
    }

    const std::filesystem::path log_path =
        std::filesystem::temp_directory_path() /
        "sharedatlas_local_search_test.json";
    sharedatlas::write_search_log(first, data.repeats, options, log_path);
    std::ifstream input(log_path);
    nlohmann::json json;
    input >> json;
    REQUIRE(json.at("valid").get<bool>());
    REQUIRE(json.at("accepted_move_count").get<int>() == 1);
    REQUIRE(json.at("objective_order").at(2).get<std::string>() ==
            "gutter_aware_occupancy");
    REQUIRE(json.at("final_state").at("gutter_aware_occupancy").get<double>() >
            0.0);
    REQUIRE(json.at("moves").is_array());
    REQUIRE_FALSE(json.at("moves").empty());
}

TEST_CASE("Local search rejects a positive-area overlap before packing") {
    const sharedatlas::Mesh mesh = overlapping_fan();
    sharedatlas::RepeatModel repeats;
    repeats.components = sharedatlas::extract_mesh_components(mesh);
    const sharedatlas::ChartTopology topology =
        sharedatlas::extract_uv_charts(mesh);
    const sharedatlas::OrbitGraph graph =
        sharedatlas::build_orbit_graph(mesh, topology, repeats);
    auto options = search_options();
    options.merge_constraints.max_conformal_stretch = 100.0;
    options.merge_constraints.max_normalized_area_stretch = 100.0;

    const auto result = sharedatlas::run_packing_aware_local_search(
        mesh, repeats, graph, options);

    REQUIRE_FALSE(result.valid);
    REQUIRE(result.failure_reason.find("self-overlap") != std::string::npos);
}
