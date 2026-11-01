#include "sharedatlas/self_overlap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace sharedatlas {
namespace {

double cross(const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
    return a.x() * b.y() - a.y() * b.x();
}

double polygon_signed_area(const std::vector<Eigen::Vector2d>& polygon) {
    double twice_area = 0.0;
    for (std::size_t i = 0; i < polygon.size(); ++i) {
        twice_area += cross(polygon[i], polygon[(i + 1) % polygon.size()]);
    }
    return 0.5 * twice_area;
}

std::vector<Eigen::Vector2d> triangle_polygon(const Mesh& mesh, std::size_t index) {
    const Triangle& triangle = mesh.triangles[index];
    std::vector<Eigen::Vector2d> polygon{
        mesh.texcoords.at(triangle.texcoord_indices[0]),
        mesh.texcoords.at(triangle.texcoord_indices[1]),
        mesh.texcoords.at(triangle.texcoord_indices[2])};
    if (polygon_signed_area(polygon) < 0.0) {
        std::swap(polygon[1], polygon[2]);
    }
    return polygon;
}

Eigen::Vector2d segment_line_intersection(const Eigen::Vector2d& start,
                                          const Eigen::Vector2d& end,
                                          const Eigen::Vector2d& clip_a,
                                          const Eigen::Vector2d& clip_b) {
    const Eigen::Vector2d segment = end - start;
    const Eigen::Vector2d line = clip_b - clip_a;
    const double denominator = cross(segment, line);
    if (std::abs(denominator) < 1e-20) {
        return 0.5 * (start + end);
    }
    const double t = cross(clip_a - start, line) / denominator;
    return start + std::clamp(t, 0.0, 1.0) * segment;
}

double triangle_intersection_area(const std::vector<Eigen::Vector2d>& subject,
                                  const std::vector<Eigen::Vector2d>& clip) {
    std::vector<Eigen::Vector2d> polygon = subject;
    constexpr double inside_epsilon = 1e-14;
    for (int edge = 0; edge < 3 && !polygon.empty(); ++edge) {
        const Eigen::Vector2d& a = clip[static_cast<std::size_t>(edge)];
        const Eigen::Vector2d& b = clip[static_cast<std::size_t>((edge + 1) % 3)];
        std::vector<Eigen::Vector2d> output;
        for (std::size_t i = 0; i < polygon.size(); ++i) {
            const Eigen::Vector2d& current = polygon[i];
            const Eigen::Vector2d& previous =
                polygon[(i + polygon.size() - 1) % polygon.size()];
            const bool current_inside = cross(b - a, current - a) >= -inside_epsilon;
            const bool previous_inside = cross(b - a, previous - a) >= -inside_epsilon;
            if (current_inside != previous_inside) {
                output.push_back(segment_line_intersection(previous, current, a, b));
            }
            if (current_inside) {
                output.push_back(current);
            }
        }
        polygon = std::move(output);
    }
    if (polygon.size() < 3) {
        return 0.0;
    }
    return std::abs(polygon_signed_area(polygon));
}

}  // namespace

SelfOverlapResult detect_self_overlap(const Mesh& mesh, const ChartTopology& topology,
                                      double area_epsilon) {
    struct TriangleProxy {
        std::size_t index = 0;
        std::vector<Eigen::Vector2d> polygon;
        Eigen::Vector2d minimum = Eigen::Vector2d::Zero();
        Eigen::Vector2d maximum = Eigen::Vector2d::Zero();
    };
    struct Intersection {
        std::size_t first = 0;
        std::size_t second = 0;
        double area = 0.0;
    };

    if (topology.triangle_chart_ids.size() != mesh.triangles.size() ||
        topology.chart_count < 0) {
        throw std::invalid_argument(
            "Self-overlap detection requires one valid chart ID per triangle");
    }
    std::vector<std::vector<TriangleProxy>> charts(
        static_cast<std::size_t>(topology.chart_count));
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
        const int chart_id = topology.triangle_chart_ids[index];
        if (chart_id < 0 || chart_id >= topology.chart_count) {
            throw std::invalid_argument(
                "Self-overlap detection received an out-of-range chart ID");
        }
        TriangleProxy proxy;
        proxy.index = index;
        proxy.polygon = triangle_polygon(mesh, index);
        proxy.minimum = proxy.polygon[0]
                            .cwiseMin(proxy.polygon[1])
                            .cwiseMin(proxy.polygon[2]);
        proxy.maximum = proxy.polygon[0]
                            .cwiseMax(proxy.polygon[1])
                            .cwiseMax(proxy.polygon[2]);
        charts[static_cast<std::size_t>(chart_id)].push_back(std::move(proxy));
    }

    std::vector<Intersection> intersections;
    for (auto& chart : charts) {
        std::sort(chart.begin(), chart.end(), [](const TriangleProxy& left,
                                                  const TriangleProxy& right) {
            if (left.minimum.x() != right.minimum.x()) {
                return left.minimum.x() < right.minimum.x();
            }
            return left.index < right.index;
        });
        std::vector<std::size_t> active;
        for (std::size_t current_index = 0; current_index < chart.size();
             ++current_index) {
            const TriangleProxy& current = chart[current_index];
            active.erase(
                std::remove_if(
                    active.begin(), active.end(),
                    [&](std::size_t candidate_index) {
                        return chart[candidate_index].maximum.x() <=
                               current.minimum.x();
                    }),
                active.end());
            for (const std::size_t candidate_index : active) {
                const TriangleProxy& candidate = chart[candidate_index];
                if (candidate.maximum.y() <= current.minimum.y() ||
                    current.maximum.y() <= candidate.minimum.y()) {
                    continue;
                }
                const double area = triangle_intersection_area(
                    candidate.polygon, current.polygon);
                if (area <= area_epsilon) {
                    continue;
                }
                intersections.push_back(
                    {std::min(candidate.index, current.index),
                     std::max(candidate.index, current.index), area});
            }
            active.push_back(current_index);
        }
    }

    std::sort(intersections.begin(), intersections.end(),
              [](const Intersection& left, const Intersection& right) {
                  return std::tie(left.first, left.second) <
                         std::tie(right.first, right.second);
              });
    SelfOverlapResult result;
    result.overlapping_triangle_pairs.reserve(intersections.size());
    for (const Intersection& intersection : intersections) {
        result.overlapping_triangle_pairs.emplace_back(
            intersection.first, intersection.second);
        result.overlap_area += intersection.area;
    }
    return result;
}

}  // namespace sharedatlas
