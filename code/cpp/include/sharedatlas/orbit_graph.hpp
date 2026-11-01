#pragma once

#include <array>
#include <filesystem>
#include <vector>

#include "sharedatlas/correspondence.hpp"
#include "sharedatlas/topology.hpp"

namespace sharedatlas {

struct AtomicPatch {
    int id = -1;
    int component_id = -1;
    std::vector<int> faces;
};

struct PatchBoundary {
    int id = -1;
    int component_id = -1;
    std::array<int, 2> patch_ids{-1, -1};
    std::vector<std::array<int, 2>> physical_edges;
    double length = 0.0;
};

struct BoundaryOrbit {
    int id = -1;
    std::vector<int> physical_boundary_ids;
};

struct OrbitGraph {
    std::vector<AtomicPatch> patches;
    std::vector<PatchBoundary> boundaries;
    std::vector<BoundaryOrbit> boundary_orbits;
    std::vector<int> face_patch_ids;
};

// Atomic patches are the existing UV charts. All seam edges between one patch
// pair form a physical boundary. Corresponding physical boundaries across an
// exact-repeat group collapse into one decision orbit.
OrbitGraph build_orbit_graph(const Mesh& canonicalized_physical_mesh,
                             const ChartTopology& topology,
                             const RepeatModel& repeats);

void write_orbit_graph(const OrbitGraph& graph,
                       const std::filesystem::path& path);

}  // namespace sharedatlas

