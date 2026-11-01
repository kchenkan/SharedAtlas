#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "sharedatlas/mesh.hpp"

namespace sharedatlas {

struct MeshComponent {
    int id = -1;
    std::vector<int> vertices;
    std::vector<int> faces;
};

struct RepeatMember {
    int component_id = -1;
    // Entry i maps member-local vertex/face i to a canonical-local index.
    std::vector<int> vertex_to_canonical;
    std::vector<int> face_to_canonical;
};

enum class ReusePermission {
    MustShare,
    MayShare,
    MustBeUnique,
};

struct RepeatGroup {
    std::string id;
    int canonical_component_id = -1;
    std::vector<RepeatMember> members;
    ReusePermission permission = ReusePermission::MustShare;
};

struct RepeatModel {
    std::vector<MeshComponent> components;
    std::vector<RepeatGroup> groups;
    double relative_tolerance = 1e-8;
};

// Components are connected through shared position indices. Component vertex
// and face lists are in ascending global-index order; repeat manifests address
// these lists with zero-based local indices.
std::vector<MeshComponent> extract_mesh_components(const Mesh& mesh);

// Loads and fully validates an exact-repeat manifest. Maps must be bijective,
// face-compatible, orientation preserving, and related by a proper rigid
// transform within relative_tolerance. A physical component can participate
// in at most one repeat group.
RepeatModel load_repeat_manifest(const std::filesystem::path& path,
                                 const Mesh& mesh);

// Replaces selected repeat members' face-corner UV indices with the
// corresponding canonical indices. Geometry and face order remain unchanged.
// An empty decision vector selects every group for backwards compatibility.
Mesh transfer_canonical_uvs(
    const Mesh& mesh, const RepeatModel& repeats,
    const std::vector<bool>& shared_repeat_groups = {});

// Returns one canonical component ID per repeat group.
std::vector<int> default_repeat_canonical_components(
    const RepeatModel& repeats);

// Re-expresses every correspondence through the selected component of each
// repeat group. Choices must name a component already present in that group.
// Geometry, permissions, and group membership are unchanged.
RepeatModel rebase_repeat_canonicals(
    const RepeatModel& repeats,
    const std::vector<int>& canonical_component_ids);

}  // namespace sharedatlas
