#pragma once

#include <cstddef>
#include <vector>

#include "sharedatlas/mesh.hpp"
#include "sharedatlas/topology.hpp"

namespace sharedatlas {

struct TriangleDistortion {
    double world_area = 0.0;
    double uv_signed_area = 0.0;
    double determinant = 0.0;
    double sigma_max = 0.0;
    double sigma_min = 0.0;
    double conformal_stretch = 0.0;
    double normalized_area_stretch = 0.0;
    double symmetric_dirichlet = 0.0;
    bool flipped = false;
    bool degenerate_3d = false;
    bool degenerate_uv = false;
};

struct DistributionSummary {
    double area_weighted_mean = 0.0;
    double p95 = 0.0;
    double maximum = 0.0;
};

struct DistortionSummary {
    std::vector<TriangleDistortion> triangles;
    DistributionSummary conformal;
    DistributionSummary area_stretch;
    DistributionSummary symmetric_dirichlet;
    int flip_count = 0;
    int degenerate_3d_count = 0;
    int degenerate_uv_count = 0;
};

// J maps a triangle's orthonormal 3D tangent coordinates to UV coordinates.
// Each chart receives one uniform scale normalization so total absolute UV
// area equals total world-space area. The reported singular values and
// scale-dependent energies use this normalized J.
DistortionSummary compute_distortion(const Mesh& mesh, const ChartTopology& topology);

}  // namespace sharedatlas

