#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "sharedatlas/mesh.hpp"

namespace sharedatlas {

struct SeamEdge {
    std::array<int, 2> position_indices{};
    std::array<std::size_t, 2> incident_triangles{};
    double length = 0.0;
};

struct ChartTopology {
    std::vector<int> triangle_chart_ids;
    int chart_count = 0;
    std::vector<SeamEdge> seams;
    double seam_length_raw = 0.0;
    double seam_length_normalized = 0.0;
};

// Two triangles are in the same chart exactly when they are connected across
// manifold geometry edges whose endpoint texture-coordinate indices agree.
// Mesh boundary edges separate topology but are not counted as cut seams.
ChartTopology extract_uv_charts(const Mesh& mesh);

}  // namespace sharedatlas

