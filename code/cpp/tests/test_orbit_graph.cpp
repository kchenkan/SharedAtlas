#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <filesystem>

#include "sharedatlas/orbit_graph.hpp"

namespace {

std::filesystem::path fixture(const char* name) {
    return std::filesystem::path(SHAREDATLAS_SOURCE_DIR) / "data" / "synthetic" /
           name;
}

struct OrbitFixture {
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

}  // namespace

TEST_CASE("Corresponding patch boundaries collapse into one synchronized orbit") {
    const OrbitFixture data;
    REQUIRE(data.topology.chart_count == 8);
    REQUIRE(data.graph.patches.size() == 8);
    REQUIRE(data.graph.boundaries.size() == 4);
    REQUIRE(data.graph.boundary_orbits.size() == 1);
    REQUIRE(data.graph.boundary_orbits.front().physical_boundary_ids.size() == 4);
    for (const auto& boundary : data.graph.boundaries) {
        REQUIRE(boundary.physical_edges.size() == 1);
        REQUIRE(boundary.length == Catch::Approx(1.0));
    }
}

