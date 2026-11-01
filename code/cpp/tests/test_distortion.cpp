#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "sharedatlas/distortion.hpp"
#include "sharedatlas/topology.hpp"

namespace {

sharedatlas::Mesh identity_square() {
    sharedatlas::Mesh mesh;
    mesh.positions = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                      {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}};
    mesh.texcoords = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
    mesh.triangles = {{{0, 1, 2}, {0, 1, 2}}, {{0, 2, 3}, {0, 2, 3}}};
    return mesh;
}

}  // namespace

TEST_CASE("A planar identity square has ideal distortion and no flips") {
    const sharedatlas::Mesh mesh = identity_square();
    const sharedatlas::ChartTopology topology = sharedatlas::extract_uv_charts(mesh);
    const sharedatlas::DistortionSummary distortion =
        sharedatlas::compute_distortion(mesh, topology);

    REQUIRE(topology.chart_count == 1);
    REQUIRE(distortion.flip_count == 0);
    REQUIRE(distortion.degenerate_3d_count == 0);
    REQUIRE(distortion.degenerate_uv_count == 0);
    REQUIRE(distortion.conformal.area_weighted_mean == Catch::Approx(1.0).margin(1e-12));
    REQUIRE(distortion.conformal.p95 == Catch::Approx(1.0).margin(1e-12));
    REQUIRE(distortion.area_stretch.maximum == Catch::Approx(1.0).margin(1e-12));
    REQUIRE(distortion.symmetric_dirichlet.area_weighted_mean ==
            Catch::Approx(2.0).margin(1e-12));
}

TEST_CASE("A consistently clockwise UV chart is not a foldover") {
    sharedatlas::Mesh mesh;
    mesh.positions = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    mesh.texcoords = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}};
    mesh.triangles = {{{0, 1, 2}, {0, 1, 2}}};

    const sharedatlas::ChartTopology topology = sharedatlas::extract_uv_charts(mesh);
    const sharedatlas::DistortionSummary distortion =
        sharedatlas::compute_distortion(mesh, topology);

    REQUIRE(distortion.flip_count == 0);
    REQUIRE_FALSE(distortion.triangles.front().flipped);
    REQUIRE(distortion.degenerate_uv_count == 0);
}

TEST_CASE("Inconsistent winding inside one connected chart is a foldover") {
    sharedatlas::Mesh mesh = identity_square();
    // Move the fourth UV vertex across the shared diagonal. Both faces retain
    // continuous UV indices on that diagonal, but their signed areas now
    // disagree and the two triangles fold onto one another.
    mesh.texcoords[3] = {1.0, 0.0};

    const sharedatlas::ChartTopology topology = sharedatlas::extract_uv_charts(mesh);
    const sharedatlas::DistortionSummary distortion =
        sharedatlas::compute_distortion(mesh, topology);

    REQUIRE(topology.chart_count == 1);
    REQUIRE(distortion.flip_count == 1);
    REQUIRE(distortion.degenerate_uv_count == 0);
}
