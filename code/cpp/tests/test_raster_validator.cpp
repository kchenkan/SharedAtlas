#include <catch2/catch_test_macros.hpp>

#include "sharedatlas/raster_validator.hpp"

namespace {

sharedatlas::PackedTriangle triangle(int chart, int id, double offset_x = 0.0) {
    return {{{Eigen::Vector2d(1.0 + offset_x, 1.0),
              Eigen::Vector2d(7.0 + offset_x, 1.0),
              Eigen::Vector2d(1.0 + offset_x, 7.0)}},
            chart,
            id};
}

}  // namespace

TEST_CASE("Different chart masks with positive-area overlap are rejected") {
    const std::vector<sharedatlas::PackedTriangle> triangles{
        triangle(0, 0), triangle(1, 1)};
    const auto validation = sharedatlas::validate_raster(triangles, 16, 16, 0);

    REQUIRE_FALSE(validation.valid);
    REQUIRE(validation.inter_chart_overlap_pixels > 0);
}

TEST_CASE("Positive-area overlap inside one chart is reported separately") {
    const std::vector<sharedatlas::PackedTriangle> triangles{
        triangle(0, 0), triangle(0, 1)};
    const auto validation = sharedatlas::validate_raster(triangles, 16, 16, 0);

    REQUIRE_FALSE(validation.valid);
    REQUIRE(validation.self_overlap_pixels > 0);
    REQUIRE(validation.inter_chart_overlap_pixels == 0);
}

TEST_CASE("A requested gutter larger than the measured gap is rejected") {
    const std::vector<sharedatlas::PackedTriangle> triangles{
        triangle(0, 0), triangle(1, 1, 8.0)};
    const auto validation = sharedatlas::validate_raster(triangles, 24, 16, 4);

    REQUIRE(validation.inter_chart_overlap_pixels == 0);
    REQUIRE(validation.minimum_gutter_px < 4);
    REQUIRE_FALSE(validation.valid);
}

TEST_CASE("Raster samples outside the atlas are reported") {
    const std::vector<sharedatlas::PackedTriangle> triangles{triangle(0, 0, -3.0)};
    const auto validation = sharedatlas::validate_raster(triangles, 16, 16, 0);
    REQUIRE(validation.out_of_bounds_pixels > 0);
    REQUIRE_FALSE(validation.valid);
}

