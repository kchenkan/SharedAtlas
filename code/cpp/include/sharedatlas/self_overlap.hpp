#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "sharedatlas/mesh.hpp"
#include "sharedatlas/topology.hpp"

namespace sharedatlas {

struct SelfOverlapResult {
    std::vector<std::pair<std::size_t, std::size_t>> overlapping_triangle_pairs;
    double overlap_area = 0.0;
};

// Computes positive-area triangle intersections within each chart. Shared
// edges and point contacts have zero area and are not overlaps.
SelfOverlapResult detect_self_overlap(const Mesh& mesh, const ChartTopology& topology,
                                      double area_epsilon = 1e-12);

}  // namespace sharedatlas

