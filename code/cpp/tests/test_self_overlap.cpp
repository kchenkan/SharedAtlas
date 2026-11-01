#include <catch2/catch_test_macros.hpp>

#include "sharedatlas/self_overlap.hpp"

TEST_CASE("Positive-area geometric self-overlap is detected within a chart") {
    sharedatlas::Mesh mesh;
    mesh.positions = {{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 2.0, 0.0},
                      {0.0, 0.0, 1.0}, {2.0, 0.0, 1.0}, {0.0, 2.0, 1.0}};
    mesh.texcoords = {{0.0, 0.0}, {2.0, 0.0}, {0.0, 2.0}};
    mesh.triangles = {{{0, 1, 2}, {0, 1, 2}}, {{3, 4, 5}, {0, 1, 2}}};
    sharedatlas::ChartTopology topology;
    topology.triangle_chart_ids = {0, 0};
    topology.chart_count = 1;

    const auto overlap = sharedatlas::detect_self_overlap(mesh, topology);
    REQUIRE(overlap.overlapping_triangle_pairs.size() == 1);
    REQUIRE(overlap.overlap_area > 1.9);
}

TEST_CASE("A shared UV edge is not geometric self-overlap") {
    sharedatlas::Mesh mesh;
    mesh.positions = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                      {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}};
    mesh.texcoords = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
    mesh.triangles = {{{0, 1, 2}, {0, 1, 2}}, {{0, 2, 3}, {0, 2, 3}}};
    const auto topology = sharedatlas::extract_uv_charts(mesh);

    const auto overlap = sharedatlas::detect_self_overlap(mesh, topology);
    REQUIRE(overlap.overlapping_triangle_pairs.empty());
    REQUIRE(overlap.overlap_area == 0.0);
}

TEST_CASE("Broad-phase overlap detection handles many separated triangles") {
    sharedatlas::Mesh mesh;
    sharedatlas::ChartTopology topology;
    constexpr int triangle_count = 2000;
    mesh.positions.reserve(3 * triangle_count);
    mesh.texcoords.reserve(3 * triangle_count);
    mesh.triangles.reserve(triangle_count);
    topology.triangle_chart_ids.assign(triangle_count, 0);
    topology.chart_count = 1;
    for (int triangle = 0; triangle < triangle_count; ++triangle) {
        const double x = 2.0 * static_cast<double>(triangle);
        const int first = 3 * triangle;
        mesh.positions.push_back({x, 0.0, 0.0});
        mesh.positions.push_back({x + 0.5, 0.0, 0.0});
        mesh.positions.push_back({x, 0.5, 0.0});
        mesh.texcoords.push_back({x, 0.0});
        mesh.texcoords.push_back({x + 0.5, 0.0});
        mesh.texcoords.push_back({x, 0.5});
        mesh.triangles.push_back(
            {{first, first + 1, first + 2}, {first, first + 1, first + 2}});
    }

    const auto overlap = sharedatlas::detect_self_overlap(mesh, topology);
    REQUIRE(overlap.overlapping_triangle_pairs.empty());
    REQUIRE(overlap.overlap_area == 0.0);
}
