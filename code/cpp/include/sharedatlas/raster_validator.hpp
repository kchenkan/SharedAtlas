#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

namespace sharedatlas {

struct PackedTriangle {
    std::array<Eigen::Vector2d, 3> vertices{};
    int chart_id = -1;
    int triangle_id = -1;
    int source_face_id = -1;
};

struct RasterValidationResult {
    bool valid = false;
    std::uint64_t unique_covered_pixels = 0;
    std::uint64_t self_overlap_pixels = 0;
    std::uint64_t inter_chart_overlap_pixels = 0;
    std::uint64_t out_of_bounds_pixels = 0;
    bool geometry_out_of_bounds = false;
    int minimum_gutter_px = 0;
    double occupancy = 0.0;
};

// Pixel centers are rasterized with a deterministic top-left fill rule. The
// gutter is the number of completely empty pixel rows/columns (Chebyshev
// metric) between chart masks; adjacent occupied pixels therefore have a
// gutter of zero.
RasterValidationResult validate_raster(const std::vector<PackedTriangle>& triangles,
                                       int width, int height, int requested_gutter_px);

}  // namespace sharedatlas
