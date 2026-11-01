#pragma once

#include <string>
#include <vector>

#include <Eigen/Core>

#include "sharedatlas/mesh.hpp"

namespace sharedatlas {

struct ParameterizationResult {
    bool valid = false;
    std::vector<int> vertices;
    std::vector<Eigen::Vector2d> uv;
    std::string failure_reason;
};

// Least-squares conformal maps with two boundary pins. A numerically planar
// chart uses its best-fit plane projection, which is the exact conformal
// solution for the planar M2 fixtures. Output area is uniformly normalized to
// the chart's world-space area and oriented to positive aggregate UV winding.
ParameterizationResult parameterize_chart_lscm(
    const Mesh& mesh, const std::vector<int>& faces,
    double planar_relative_tolerance = 1e-10);

// Appends one UV vertex for every geometry vertex in the chart and assigns all
// supplied face corners. This removes internal UV seams inside that chart.
void apply_parameterization(Mesh& mesh, const std::vector<int>& faces,
                            const ParameterizationResult& parameterization);

}  // namespace sharedatlas
