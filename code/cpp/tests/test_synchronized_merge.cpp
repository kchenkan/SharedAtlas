#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <filesystem>

#include "sharedatlas/parameterization.hpp"
#include "sharedatlas/reuse.hpp"
#include "sharedatlas/synchronized_merge.hpp"

namespace {

std::filesystem::path fixture(const char* name) {
    return std::filesystem::path(SHAREDATLAS_SOURCE_DIR) / "data" / "synthetic" /
           name;
}

struct MergeFixture {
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

std::vector<int> patch_pair_faces(const sharedatlas::OrbitGraph& graph,
                                  const sharedatlas::PatchBoundary& boundary) {
    std::vector<int> faces = graph.patches[static_cast<std::size_t>(boundary.patch_ids[0])].faces;
    const auto& other =
        graph.patches[static_cast<std::size_t>(boundary.patch_ids[1])].faces;
    faces.insert(faces.end(), other.begin(), other.end());
    return faces;
}

double total_uv_area(const sharedatlas::Mesh& mesh) {
    double area = 0.0;
    for (std::size_t face = 0; face < mesh.triangles.size(); ++face) {
        area += std::abs(sharedatlas::triangle_signed_area_uv(mesh, face));
    }
    return area;
}

sharedatlas::Mesh pyramid_with_two_uv_patches() {
    sharedatlas::Mesh mesh;
    mesh.positions = {{0.0, 0.0, 1.0}, {-1.0, -1.0, 0.0},
                      {1.0, -1.0, 0.0}, {1.0, 1.0, 0.0},
                      {-1.0, 1.0, 0.0}};
    mesh.texcoords = {{0.0, -1.0}, {-1.0, 0.0}, {0.0, 0.0}, {1.0, 0.0},
                      {0.0, -1.0}, {-1.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}};
    mesh.triangles = {
        {{0, 2, 1}, {0, 2, 1}}, {{0, 3, 2}, {0, 3, 2}},
        {{0, 4, 3}, {4, 6, 5}}, {{0, 1, 4}, {4, 7, 6}}};
    return mesh;
}

}  // namespace

TEST_CASE("One merge decision removes every boundary in its repeat orbit") {
    const MergeFixture data;
    const auto merged = sharedatlas::apply_synchronized_merge(
        data.mesh, data.repeats, data.graph, 0);

    REQUIRE(merged.valid);
    REQUIRE(merged.topology.chart_count == 4);
    REQUIRE(merged.affected_faces.size() == 16);
    REQUIRE(sharedatlas::boundary_orbit_is_merged(merged.topology, data.graph, 0));
}

TEST_CASE("Unshared synchronized merges retain independent UV indices") {
    MergeFixture data;
    data.repeats.groups.front().permission =
        sharedatlas::ReusePermission::MayShare;
    const auto merged = sharedatlas::apply_synchronized_merge_set(
        data.mesh, data.repeats, data.graph, {0}, {}, nullptr,
        std::vector<bool>{false});

    INFO(merged.failure_reason);
    REQUIRE(merged.valid);
    REQUIRE(merged.topology.chart_count == 4);
    REQUIRE(sharedatlas::boundary_orbit_is_merged(
        merged.topology, data.graph, 0));
    REQUIRE(merged.mesh.triangles[0].texcoord_indices !=
            merged.mesh.triangles[4].texcoord_indices);
}

TEST_CASE("Paper-protocol synchronized merge preserves input UV area") {
    MergeFixture data;
    data.repeats.groups.front().permission =
        sharedatlas::ReusePermission::MayShare;
    const double before = total_uv_area(data.mesh);
    const auto merged = sharedatlas::apply_synchronized_merge_set(
        data.mesh, data.repeats, data.graph, {0}, {}, nullptr,
        std::vector<bool>{false}, true);

    INFO(merged.failure_reason);
    REQUIRE(merged.valid);
    REQUIRE(total_uv_area(merged.mesh) ==
            Catch::Approx(before).epsilon(1e-10));
}

TEST_CASE("Baseline and merged canonical rectangle charts pack validly") {
    const MergeFixture data;
    const auto baseline_context =
        sharedatlas::prepare_reuse_packing(data.mesh, data.repeats);
    sharedatlas::PackOptions options;
    options.resolution = 256;
    options.gutter_px = 4;
    options.texels_per_unit = 32.0;
    const auto baseline = sharedatlas::pack_with_xatlas(
        baseline_context.canonical_packing_input, options);
    INFO(baseline.failure_reason);
    INFO(baseline.validation.self_overlap_pixels);
    INFO(baseline.validation.inter_chart_overlap_pixels);
    INFO(baseline.validation.minimum_gutter_px);
    REQUIRE(baseline.feasible);
    const auto baseline_scale = sharedatlas::find_max_common_texel_scale(
        baseline_context.canonical_packing_input, 256, 4);
    INFO(baseline_scale.max_common_texel_scale);
    INFO(baseline_scale.packing.failure_reason);
    REQUIRE(baseline_scale.found_feasible);

    const auto merged = sharedatlas::apply_synchronized_merge(
        data.mesh, data.repeats, data.graph, 0);
    REQUIRE(merged.valid);
    const auto merged_context =
        sharedatlas::prepare_reuse_packing(merged.mesh, data.repeats);
    const auto packed_merged = sharedatlas::pack_with_xatlas(
        merged_context.canonical_packing_input, options);
    INFO(packed_merged.failure_reason);
    INFO(packed_merged.validation.self_overlap_pixels);
    INFO(packed_merged.validation.inter_chart_overlap_pixels);
    INFO(packed_merged.validation.minimum_gutter_px);
    REQUIRE(packed_merged.feasible);
    const auto merged_scale = sharedatlas::find_max_common_texel_scale(
        merged_context.canonical_packing_input, 256, 4);
    INFO(merged_scale.max_common_texel_scale);
    INFO(merged_scale.packing.failure_reason);
    REQUIRE(merged_scale.found_feasible);
}

TEST_CASE("Changing only the canonical boundary fails synchronized invariants") {
    const MergeFixture data;
    sharedatlas::Mesh unsynchronized = data.canonicalized;
    const auto& orbit = data.graph.boundary_orbits.front();
    const auto canonical_boundary_id = orbit.physical_boundary_ids.front();
    const auto& boundary =
        data.graph.boundaries[static_cast<std::size_t>(canonical_boundary_id)];
    const auto faces = patch_pair_faces(data.graph, boundary);
    const auto parameterization =
        sharedatlas::parameterize_chart_lscm(unsynchronized, faces);
    REQUIRE(parameterization.valid);
    sharedatlas::apply_parameterization(unsynchronized, faces, parameterization);
    const auto topology = sharedatlas::extract_uv_charts(unsynchronized);

    REQUIRE_FALSE(sharedatlas::boundary_orbit_is_merged(topology, data.graph, 0));
}

TEST_CASE("A merge exceeding a strict local distortion limit is rejected") {
    const sharedatlas::Mesh mesh = pyramid_with_two_uv_patches();
    sharedatlas::RepeatModel repeats;
    repeats.components = sharedatlas::extract_mesh_components(mesh);
    const auto topology = sharedatlas::extract_uv_charts(mesh);
    const auto graph = sharedatlas::build_orbit_graph(mesh, topology, repeats);
    REQUIRE(graph.boundary_orbits.size() == 1);
    sharedatlas::MergeConstraints constraints;
    constraints.max_conformal_stretch = 1.01;
    constraints.max_normalized_area_stretch = 1.01;

    const auto merged = sharedatlas::apply_synchronized_merge(
        mesh, repeats, graph, 0, constraints);
    REQUIRE_FALSE(merged.valid);
    REQUIRE(merged.failure_reason.find("limit") != std::string::npos);
}
