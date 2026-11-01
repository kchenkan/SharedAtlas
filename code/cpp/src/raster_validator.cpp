#include "sharedatlas/raster_validator.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace sharedatlas {
namespace {

struct Pixel {
    int chart = -1;
    int triangle = -1;
    bool self_overlap = false;
    bool inter_overlap = false;
};

double edge_function(const Eigen::Vector2d& a, const Eigen::Vector2d& b,
                     const Eigen::Vector2d& point) {
    const Eigen::Vector2d edge = b - a;
    const Eigen::Vector2d offset = point - a;
    return edge.x() * offset.y() - edge.y() * offset.x();
}

bool top_left_edge(const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
    const Eigen::Vector2d edge = b - a;
    constexpr double epsilon = 1e-12;
    return edge.y() > epsilon ||
           (std::abs(edge.y()) <= epsilon && edge.x() < 0.0);
}

bool covered_by_triangle(const std::array<Eigen::Vector2d, 3>& triangle,
                         const Eigen::Vector2d& point) {
    constexpr double epsilon = 1e-10;
    for (int i = 0; i < 3; ++i) {
        const Eigen::Vector2d& a = triangle[static_cast<std::size_t>(i)];
        const Eigen::Vector2d& b = triangle[static_cast<std::size_t>((i + 1) % 3)];
        const double edge = edge_function(a, b, point);
        if (edge < -epsilon) {
            return false;
        }
        if (std::abs(edge) <= epsilon && !top_left_edge(a, b)) {
            return false;
        }
    }
    return true;
}

std::uint64_t coordinate_key(int x, int y) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(x)) << 32U) |
           static_cast<std::uint32_t>(y);
}

int compute_minimum_gutter(const std::vector<Pixel>& pixels, int width, int height) {
    const std::size_t pixel_count = static_cast<std::size_t>(width) * height;
    std::vector<int> labels(pixel_count, -1);
    std::vector<int> distance(pixel_count, -1);
    std::deque<int> queue;
    int first_chart = -1;
    bool multiple_charts = false;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int index = y * width + x;
            const int chart = pixels[static_cast<std::size_t>(index)].chart;
            if (chart < 0) {
                continue;
            }
            labels[static_cast<std::size_t>(index)] = chart;
            distance[static_cast<std::size_t>(index)] = 0;
            queue.push_back(index);
            if (first_chart < 0) {
                first_chart = chart;
            } else if (chart != first_chart) {
                multiple_charts = true;
            }
        }
    }
    if (!multiple_charts) {
        return std::max(width, height);
    }

    int minimum_distance = std::numeric_limits<int>::max();
    constexpr int offsets[8][2] = {
        {-1, -1}, {0, -1}, {1, -1}, {-1, 0},
        {1, 0},   {-1, 1}, {0, 1},  {1, 1}};
    while (!queue.empty()) {
        const int current = queue.front();
        queue.pop_front();
        const int x = current % width;
        const int y = current / width;
        for (const auto& offset : offsets) {
            const int nx = x + offset[0];
            const int ny = y + offset[1];
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                continue;
            }
            const int neighbor = ny * width + nx;
            if (distance[static_cast<std::size_t>(neighbor)] < 0) {
                distance[static_cast<std::size_t>(neighbor)] =
                    distance[static_cast<std::size_t>(current)] + 1;
                labels[static_cast<std::size_t>(neighbor)] =
                    labels[static_cast<std::size_t>(current)];
                queue.push_back(neighbor);
            } else if (labels[static_cast<std::size_t>(neighbor)] !=
                       labels[static_cast<std::size_t>(current)]) {
                const int candidate = distance[static_cast<std::size_t>(neighbor)] +
                                      distance[static_cast<std::size_t>(current)] + 1;
                minimum_distance = std::min(minimum_distance, candidate);
            }
        }
    }
    return minimum_distance == std::numeric_limits<int>::max()
               ? std::max(width, height)
               : std::max(0, minimum_distance - 1);
}

}  // namespace

RasterValidationResult validate_raster(const std::vector<PackedTriangle>& triangles,
                                       int width, int height,
                                       int requested_gutter_px) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Raster dimensions must be positive");
    }
    if (requested_gutter_px < 0) {
        throw std::invalid_argument("Requested gutter cannot be negative");
    }
    const std::uint64_t pixel_count = static_cast<std::uint64_t>(width) * height;
    if (pixel_count > 500'000'000ULL) {
        throw std::invalid_argument("Raster is too large for independent validation");
    }

    std::vector<Pixel> pixels(static_cast<std::size_t>(pixel_count));
    std::unordered_set<std::uint64_t> outside_pixels;
    bool geometry_out_of_bounds = false;
    for (const PackedTriangle& packed : triangles) {
        if (packed.chart_id < 0 || packed.triangle_id < 0) {
            throw std::invalid_argument("Packed triangle has a negative identifier");
        }
        std::array<Eigen::Vector2d, 3> triangle = packed.vertices;
        for (const Eigen::Vector2d& vertex : triangle) {
            if (vertex.x() < -1e-7 || vertex.y() < -1e-7 ||
                vertex.x() > static_cast<double>(width) + 1e-7 ||
                vertex.y() > static_cast<double>(height) + 1e-7) {
                geometry_out_of_bounds = true;
            }
        }
        const double signed_twice_area =
            edge_function(triangle[0], triangle[1], triangle[2]);
        if (std::abs(signed_twice_area) <= 1e-14) {
            continue;
        }
        if (signed_twice_area < 0.0) {
            std::swap(triangle[1], triangle[2]);
        }
        Eigen::Vector2d minimum = triangle[0];
        Eigen::Vector2d maximum = triangle[0];
        for (int i = 1; i < 3; ++i) {
            minimum = minimum.cwiseMin(triangle[static_cast<std::size_t>(i)]);
            maximum = maximum.cwiseMax(triangle[static_cast<std::size_t>(i)]);
        }
        int min_x = static_cast<int>(std::ceil(minimum.x() - 0.5));
        int max_x = static_cast<int>(std::floor(maximum.x() - 0.5));
        int min_y = static_cast<int>(std::ceil(minimum.y() - 0.5));
        int max_y = static_cast<int>(std::floor(maximum.y() - 0.5));

        // A malformed packer result must not make validation unbounded.
        const int x_limit = std::max(width * 2, 16);
        const int y_limit = std::max(height * 2, 16);
        min_x = std::max(min_x, -x_limit);
        max_x = std::min(max_x, x_limit);
        min_y = std::max(min_y, -y_limit);
        max_y = std::min(max_y, y_limit);

        for (int y = min_y; y <= max_y; ++y) {
            for (int x = min_x; x <= max_x; ++x) {
                const Eigen::Vector2d center(static_cast<double>(x) + 0.5,
                                             static_cast<double>(y) + 0.5);
                if (!covered_by_triangle(triangle, center)) {
                    continue;
                }
                if (x < 0 || x >= width || y < 0 || y >= height) {
                    outside_pixels.insert(coordinate_key(x, y));
                    continue;
                }
                Pixel& pixel = pixels[static_cast<std::size_t>(y * width + x)];
                if (pixel.chart < 0) {
                    pixel.chart = packed.chart_id;
                    pixel.triangle = packed.triangle_id;
                } else if (pixel.chart != packed.chart_id) {
                    pixel.inter_overlap = true;
                } else if (pixel.triangle != packed.triangle_id) {
                    pixel.self_overlap = true;
                }
            }
        }
    }

    RasterValidationResult result;
    result.out_of_bounds_pixels = outside_pixels.size();
    result.geometry_out_of_bounds = geometry_out_of_bounds;
    for (const Pixel& pixel : pixels) {
        if (pixel.chart >= 0) {
            ++result.unique_covered_pixels;
        }
        if (pixel.self_overlap) {
            ++result.self_overlap_pixels;
        }
        if (pixel.inter_overlap) {
            ++result.inter_chart_overlap_pixels;
        }
    }
    result.occupancy = static_cast<double>(result.unique_covered_pixels) /
                       static_cast<double>(pixel_count);
    result.minimum_gutter_px =
        result.inter_chart_overlap_pixels > 0
            ? -1
            : compute_minimum_gutter(pixels, width, height);
    result.valid = result.self_overlap_pixels == 0 &&
                   result.inter_chart_overlap_pixels == 0 &&
                   result.out_of_bounds_pixels == 0 &&
                   !result.geometry_out_of_bounds &&
                   result.minimum_gutter_px >= requested_gutter_px;
    return result;
}

}  // namespace sharedatlas
