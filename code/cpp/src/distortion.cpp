#include "sharedatlas/distortion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include <Eigen/SVD>
#include <Eigen/LU>

namespace sharedatlas {
namespace {

constexpr double kDegenerateEpsilon = 1e-14;

DistributionSummary summarize(const std::vector<std::pair<double, double>>& values) {
    DistributionSummary result;
    if (values.empty()) {
        return result;
    }
    double total_weight = 0.0;
    double weighted_sum = 0.0;
    std::vector<std::pair<double, double>> sorted = values;
    for (const auto& [value, weight] : values) {
        weighted_sum += value * weight;
        total_weight += weight;
        result.maximum = std::max(result.maximum, value);
    }
    if (!(total_weight > 0.0)) {
        return {};
    }
    result.area_weighted_mean = weighted_sum / total_weight;
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    const double target = 0.95 * total_weight;
    double cumulative = 0.0;
    result.p95 = sorted.back().first;
    for (const auto& [value, weight] : sorted) {
        cumulative += weight;
        if (cumulative >= target) {
            result.p95 = value;
            break;
        }
    }
    return result;
}

struct RawTriangle {
    Eigen::Matrix2d jacobian = Eigen::Matrix2d::Zero();
    double world_area = 0.0;
    double uv_signed_area = 0.0;
    bool degenerate_3d = false;
    bool degenerate_uv = false;
};

}  // namespace

DistortionSummary compute_distortion(const Mesh& mesh, const ChartTopology& topology) {
    if (topology.triangle_chart_ids.size() != mesh.triangles.size()) {
        throw std::invalid_argument("Chart topology does not match mesh triangle count");
    }
    if (topology.chart_count <= 0) {
        throw std::invalid_argument("Chart topology contains no charts");
    }

    std::vector<RawTriangle> raw(mesh.triangles.size());
    std::vector<double> chart_world_area(static_cast<std::size_t>(topology.chart_count), 0.0);
    std::vector<double> chart_uv_area(static_cast<std::size_t>(topology.chart_count), 0.0);
    std::vector<double> chart_oriented_world_area(
        static_cast<std::size_t>(topology.chart_count), 0.0);

    for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
        const Triangle& triangle = mesh.triangles[i];
        const Eigen::Vector3d& p0 = mesh.positions.at(triangle.position_indices[0]);
        const Eigen::Vector3d& p1 = mesh.positions.at(triangle.position_indices[1]);
        const Eigen::Vector3d& p2 = mesh.positions.at(triangle.position_indices[2]);
        const Eigen::Vector2d& u0 = mesh.texcoords.at(triangle.texcoord_indices[0]);
        const Eigen::Vector2d& u1 = mesh.texcoords.at(triangle.texcoord_indices[1]);
        const Eigen::Vector2d& u2 = mesh.texcoords.at(triangle.texcoord_indices[2]);

        RawTriangle& current = raw[i];
        const Eigen::Vector3d e1 = p1 - p0;
        const Eigen::Vector3d e2 = p2 - p0;
        const double edge_length = e1.norm();
        current.world_area = 0.5 * e1.cross(e2).norm();
        current.uv_signed_area = 0.5 * ((u1 - u0).x() * (u2 - u0).y() -
                                        (u1 - u0).y() * (u2 - u0).x());
        current.degenerate_3d = edge_length <= kDegenerateEpsilon ||
                                current.world_area <= kDegenerateEpsilon;
        current.degenerate_uv = std::abs(current.uv_signed_area) <= kDegenerateEpsilon;
        if (!current.degenerate_3d) {
            const double x2 = e1.dot(e2) / edge_length;
            const double y2 = 2.0 * current.world_area / edge_length;
            Eigen::Matrix2d tangent;
            tangent << edge_length, x2, 0.0, y2;
            Eigen::Matrix2d uv;
            uv.col(0) = u1 - u0;
            uv.col(1) = u2 - u0;
            current.jacobian = uv * tangent.inverse();
        }

        const int chart = topology.triangle_chart_ids[i];
        chart_world_area.at(static_cast<std::size_t>(chart)) += current.world_area;
        chart_uv_area.at(static_cast<std::size_t>(chart)) +=
            std::abs(current.uv_signed_area);
        if (!current.degenerate_3d && !current.degenerate_uv) {
            chart_oriented_world_area.at(static_cast<std::size_t>(chart)) +=
                std::copysign(current.world_area, current.uv_signed_area);
        }
    }

    std::vector<double> chart_scales(static_cast<std::size_t>(topology.chart_count), 0.0);
    for (int chart = 0; chart < topology.chart_count; ++chart) {
        const double world = chart_world_area[static_cast<std::size_t>(chart)];
        const double uv = chart_uv_area[static_cast<std::size_t>(chart)];
        if (world > kDegenerateEpsilon && uv > kDegenerateEpsilon) {
            chart_scales[static_cast<std::size_t>(chart)] = std::sqrt(world / uv);
        }
    }

    DistortionSummary result;
    result.triangles.resize(mesh.triangles.size());
    std::vector<std::pair<double, double>> conformal_values;
    std::vector<std::pair<double, double>> area_values;
    std::vector<std::pair<double, double>> dirichlet_values;

    for (std::size_t i = 0; i < raw.size(); ++i) {
        const RawTriangle& source = raw[i];
        TriangleDistortion& target = result.triangles[i];
        target.world_area = source.world_area;
        target.uv_signed_area = source.uv_signed_area;
        target.degenerate_3d = source.degenerate_3d;
        target.degenerate_uv = source.degenerate_uv;
        if (target.degenerate_3d) {
            ++result.degenerate_3d_count;
        }
        if (target.degenerate_uv) {
            ++result.degenerate_uv_count;
        }
        if (target.degenerate_3d || target.degenerate_uv) {
            continue;
        }

        const double chart_scale = chart_scales.at(
            static_cast<std::size_t>(topology.triangle_chart_ids[i]));
        const Eigen::Matrix2d normalized_jacobian = source.jacobian * chart_scale;
        target.determinant = normalized_jacobian.determinant();
        const int chart = topology.triangle_chart_ids[i];
        const double chart_orientation =
            chart_oriented_world_area.at(static_cast<std::size_t>(chart)) < 0.0
                ? -1.0
                : 1.0;
        // A UV chart may be consistently clockwise or counter-clockwise; a
        // rigid chart reflection is still a bijective parameterization.  A
        // foldover is a triangle whose orientation disagrees with the
        // area-majority orientation of its own connected UV chart.
        target.flipped = target.determinant * chart_orientation < 0.0;
        if (target.flipped) {
            ++result.flip_count;
        }

        Eigen::JacobiSVD<Eigen::Matrix2d> svd(normalized_jacobian);
        target.sigma_max = svd.singularValues()(0);
        target.sigma_min = svd.singularValues()(1);
        if (!(target.sigma_min > kDegenerateEpsilon)) {
            target.degenerate_uv = true;
            ++result.degenerate_uv_count;
            continue;
        }
        target.conformal_stretch = target.sigma_max / target.sigma_min;
        const double area_ratio = std::abs(target.determinant);
        target.normalized_area_stretch = std::max(area_ratio, 1.0 / area_ratio);
        const double s1_sq = target.sigma_max * target.sigma_max;
        const double s2_sq = target.sigma_min * target.sigma_min;
        target.symmetric_dirichlet =
            0.5 * (s1_sq + s2_sq + 1.0 / s1_sq + 1.0 / s2_sq);

        conformal_values.emplace_back(target.conformal_stretch, target.world_area);
        area_values.emplace_back(target.normalized_area_stretch, target.world_area);
        dirichlet_values.emplace_back(target.symmetric_dirichlet, target.world_area);
    }

    result.conformal = summarize(conformal_values);
    result.area_stretch = summarize(area_values);
    result.symmetric_dirichlet = summarize(dirichlet_values);
    return result;
}

}  // namespace sharedatlas
