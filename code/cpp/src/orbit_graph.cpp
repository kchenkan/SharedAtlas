#include "sharedatlas/orbit_graph.hpp"

#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

#include <nlohmann/json.hpp>

namespace sharedatlas {

OrbitGraph build_orbit_graph(const Mesh& mesh, const ChartTopology& topology,
                             const RepeatModel& repeats) {
    if (topology.triangle_chart_ids.size() != mesh.triangles.size()) {
        throw std::invalid_argument("Orbit graph topology does not match the mesh");
    }
    if (repeats.components.empty()) {
        throw std::invalid_argument(
            "Orbit graph requires deterministic connected-component metadata");
    }

    std::vector<int> face_component(mesh.triangles.size(), -1);
    for (const MeshComponent& component : repeats.components) {
        for (const int face : component.faces) {
            if (face < 0 || face >= static_cast<int>(mesh.triangles.size()) ||
                face_component[static_cast<std::size_t>(face)] >= 0) {
                throw std::runtime_error("Invalid component face partition");
            }
            face_component[static_cast<std::size_t>(face)] = component.id;
        }
    }

    OrbitGraph graph;
    graph.face_patch_ids = topology.triangle_chart_ids;
    graph.patches.resize(static_cast<std::size_t>(topology.chart_count));
    for (int patch = 0; patch < topology.chart_count; ++patch) {
        graph.patches[static_cast<std::size_t>(patch)].id = patch;
    }
    for (std::size_t face = 0; face < mesh.triangles.size(); ++face) {
        const int patch = topology.triangle_chart_ids[face];
        AtomicPatch& atomic = graph.patches.at(static_cast<std::size_t>(patch));
        atomic.faces.push_back(static_cast<int>(face));
        if (atomic.component_id < 0) {
            atomic.component_id = face_component[face];
        } else if (atomic.component_id != face_component[face]) {
            throw std::runtime_error("One UV chart spans disconnected components");
        }
    }

    struct BoundaryAccumulator {
        int component = -1;
        std::vector<std::array<int, 2>> edges;
        double length = 0.0;
    };
    std::map<std::pair<int, int>, BoundaryAccumulator> accumulators;
    for (const SeamEdge& seam : topology.seams) {
        const int patch_a = topology.triangle_chart_ids.at(seam.incident_triangles[0]);
        const int patch_b = topology.triangle_chart_ids.at(seam.incident_triangles[1]);
        if (patch_a == patch_b) {
            // A partial cut can have a continuous route around its endpoints,
            // leaving both incident faces in the same connected UV patch.  It
            // contributes to seam metrics but is not a mergeable patch-pair
            // boundary.
            continue;
        }
        const std::pair<int, int> key{std::min(patch_a, patch_b),
                                      std::max(patch_a, patch_b)};
        BoundaryAccumulator& accumulator = accumulators[key];
        const int component =
            face_component.at(seam.incident_triangles[0]);
        if (component != face_component.at(seam.incident_triangles[1])) {
            throw std::runtime_error("A seam connects different components");
        }
        if (accumulator.component < 0) {
            accumulator.component = component;
        } else if (accumulator.component != component) {
            throw std::runtime_error("Patch-pair boundary crosses components");
        }
        accumulator.edges.push_back(seam.position_indices);
        accumulator.length += seam.length;
    }
    for (auto& [patch_pair, accumulator] : accumulators) {
        std::sort(accumulator.edges.begin(), accumulator.edges.end());
        PatchBoundary boundary;
        boundary.id = static_cast<int>(graph.boundaries.size());
        boundary.component_id = accumulator.component;
        boundary.patch_ids = {patch_pair.first, patch_pair.second};
        boundary.physical_edges = std::move(accumulator.edges);
        boundary.length = accumulator.length;
        graph.boundaries.push_back(std::move(boundary));
    }

    std::vector<int> component_group(repeats.components.size(), -1);
    std::vector<int> representative_face(mesh.triangles.size());
    for (std::size_t face = 0; face < mesh.triangles.size(); ++face) {
        representative_face[face] = static_cast<int>(face);
    }
    for (std::size_t group_index = 0; group_index < repeats.groups.size();
         ++group_index) {
        const RepeatGroup& group = repeats.groups[group_index];
        component_group.at(static_cast<std::size_t>(group.canonical_component_id)) =
            static_cast<int>(group_index);
        const MeshComponent& canonical = repeats.components.at(
            static_cast<std::size_t>(group.canonical_component_id));
        for (const RepeatMember& member : group.members) {
            component_group.at(static_cast<std::size_t>(member.component_id)) =
                static_cast<int>(group_index);
            const MeshComponent& physical =
                repeats.components.at(static_cast<std::size_t>(member.component_id));
            for (std::size_t local_face = 0; local_face < physical.faces.size();
                 ++local_face) {
                representative_face.at(
                    static_cast<std::size_t>(physical.faces[local_face])) =
                    canonical.faces.at(static_cast<std::size_t>(
                        member.face_to_canonical[local_face]));
            }
        }
    }

    using OrbitKey = std::tuple<int, int, int>;
    std::map<OrbitKey, std::vector<int>> orbit_boundaries;
    for (const PatchBoundary& boundary : graph.boundaries) {
        const int group = component_group.at(
            static_cast<std::size_t>(boundary.component_id));
        if (group < 0) {
            orbit_boundaries[{ -1, boundary.id, boundary.id }].push_back(boundary.id);
            continue;
        }
        const AtomicPatch& patch_a =
            graph.patches.at(static_cast<std::size_t>(boundary.patch_ids[0]));
        const AtomicPatch& patch_b =
            graph.patches.at(static_cast<std::size_t>(boundary.patch_ids[1]));
        const int representative_patch_a = topology.triangle_chart_ids.at(
            static_cast<std::size_t>(
                representative_face.at(static_cast<std::size_t>(patch_a.faces.front()))));
        const int representative_patch_b = topology.triangle_chart_ids.at(
            static_cast<std::size_t>(
                representative_face.at(static_cast<std::size_t>(patch_b.faces.front()))));
        orbit_boundaries[{group, std::min(representative_patch_a, representative_patch_b),
                          std::max(representative_patch_a, representative_patch_b)}]
            .push_back(boundary.id);
    }

    for (auto& [key, physical_boundaries] : orbit_boundaries) {
        std::sort(physical_boundaries.begin(), physical_boundaries.end());
        BoundaryOrbit orbit;
        orbit.id = static_cast<int>(graph.boundary_orbits.size());
        orbit.physical_boundary_ids = std::move(physical_boundaries);
        const int group_index = std::get<0>(key);
        if (group_index >= 0) {
            const std::size_t expected =
                repeats.groups.at(static_cast<std::size_t>(group_index)).members.size() + 1;
            if (orbit.physical_boundary_ids.size() != expected) {
                throw std::runtime_error(
                    "Corresponding patch boundary is missing from a repeat member");
            }
            std::set<int> components;
            for (const int boundary_id : orbit.physical_boundary_ids) {
                components.insert(graph.boundaries.at(
                    static_cast<std::size_t>(boundary_id)).component_id);
            }
            if (components.size() != expected) {
                throw std::runtime_error(
                    "Boundary orbit contains duplicate decisions for one component");
            }
        }
        graph.boundary_orbits.push_back(std::move(orbit));
    }
    return graph;
}

void write_orbit_graph(const OrbitGraph& graph,
                       const std::filesystem::path& path) {
    nlohmann::ordered_json json;
    json["atomic_patch_count"] = graph.patches.size();
    json["physical_boundary_count"] = graph.boundaries.size();
    json["boundary_orbit_count"] = graph.boundary_orbits.size();
    json["boundary_orbits"] = nlohmann::ordered_json::array();
    for (const BoundaryOrbit& orbit : graph.boundary_orbits) {
        nlohmann::ordered_json boundaries = nlohmann::ordered_json::array();
        double physical_length = 0.0;
        for (const int boundary_id : orbit.physical_boundary_ids) {
            const PatchBoundary& boundary =
                graph.boundaries.at(static_cast<std::size_t>(boundary_id));
            boundaries.push_back(
                {{"boundary_id", boundary.id},
                 {"component_id", boundary.component_id},
                 {"patch_ids", boundary.patch_ids},
                 {"edge_count", boundary.physical_edges.size()},
                 {"physical_edges", boundary.physical_edges},
                 {"length", boundary.length}});
            physical_length += boundary.length;
        }
        json["boundary_orbits"].push_back(
            {{"orbit_id", orbit.id},
             {"physical_boundary_count", orbit.physical_boundary_ids.size()},
             {"physical_length", physical_length},
             {"boundaries", std::move(boundaries)}});
    }
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Unable to open orbit graph output: " + path.string());
    }
    output << json.dump(2) << '\n';
    if (!output) {
        throw std::runtime_error("Failed while writing orbit graph: " + path.string());
    }
}

}  // namespace sharedatlas
