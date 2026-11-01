#include "sharedatlas/correspondence.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include <Eigen/SVD>
#include <nlohmann/json.hpp>

namespace sharedatlas {
namespace {

class DisjointSet {
public:
    explicit DisjointSet(std::size_t count) : parent_(count), rank_(count, 0) {
        std::iota(parent_.begin(), parent_.end(), std::size_t{0});
    }

    std::size_t find(std::size_t value) {
        if (parent_[value] != value) {
            parent_[value] = find(parent_[value]);
        }
        return parent_[value];
    }

    void unite(std::size_t a, std::size_t b) {
        a = find(a);
        b = find(b);
        if (a == b) {
            return;
        }
        if (rank_[a] < rank_[b]) {
            std::swap(a, b);
        }
        parent_[b] = a;
        if (rank_[a] == rank_[b]) {
            ++rank_[a];
        }
    }

private:
    std::vector<std::size_t> parent_;
    std::vector<int> rank_;
};

std::vector<int> read_index_array(const nlohmann::json& object, const char* key,
                                  const std::string& context) {
    if (!object.contains(key) || !object.at(key).is_array()) {
        throw std::runtime_error(context + ": '" + key + "' must be an array");
    }
    std::vector<int> values;
    values.reserve(object.at(key).size());
    for (const auto& value : object.at(key)) {
        if (!value.is_number_integer()) {
            throw std::runtime_error(context + ": '" + key +
                                     "' entries must be integers");
        }
        values.push_back(value.get<int>());
    }
    return values;
}

void validate_permutation(const std::vector<int>& mapping, std::size_t expected_size,
                          const std::string& context) {
    if (mapping.size() != expected_size) {
        throw std::runtime_error(context + ": map has " +
                                 std::to_string(mapping.size()) + " entries; expected " +
                                 std::to_string(expected_size));
    }
    std::vector<bool> seen(expected_size, false);
    for (const int value : mapping) {
        if (value < 0 || value >= static_cast<int>(expected_size)) {
            throw std::runtime_error(context + ": map index is out of range");
        }
        if (seen[static_cast<std::size_t>(value)]) {
            throw std::runtime_error(context + ": map is not bijective");
        }
        seen[static_cast<std::size_t>(value)] = true;
    }
}

std::unordered_map<int, int> global_to_local_vertices(const MeshComponent& component) {
    std::unordered_map<int, int> result;
    result.reserve(component.vertices.size());
    for (std::size_t local = 0; local < component.vertices.size(); ++local) {
        result.emplace(component.vertices[local], static_cast<int>(local));
    }
    return result;
}

bool cyclically_equal(const std::array<int, 3>& mapped,
                      const std::array<int, 3>& canonical) {
    for (int offset = 0; offset < 3; ++offset) {
        bool equal = true;
        for (int corner = 0; corner < 3; ++corner) {
            if (mapped[static_cast<std::size_t>(corner)] !=
                canonical[static_cast<std::size_t>((corner + offset) % 3)]) {
                equal = false;
                break;
            }
        }
        if (equal) {
            return true;
        }
    }
    return false;
}

void validate_rigid_correspondence(const Mesh& mesh,
                                   const MeshComponent& canonical,
                                   const MeshComponent& member,
                                   const RepeatMember& correspondence,
                                   double tolerance,
                                   const std::string& context) {
    Eigen::Vector3d canonical_center = Eigen::Vector3d::Zero();
    Eigen::Vector3d member_center = Eigen::Vector3d::Zero();
    for (std::size_t member_local = 0; member_local < member.vertices.size();
         ++member_local) {
        member_center += mesh.positions.at(member.vertices[member_local]);
        canonical_center += mesh.positions.at(canonical.vertices.at(
            static_cast<std::size_t>(correspondence.vertex_to_canonical[member_local])));
    }
    const double count = static_cast<double>(member.vertices.size());
    canonical_center /= count;
    member_center /= count;

    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    double canonical_radius = 0.0;
    for (std::size_t member_local = 0; member_local < member.vertices.size();
         ++member_local) {
        const Eigen::Vector3d member_offset =
            mesh.positions.at(member.vertices[member_local]) - member_center;
        const int canonical_local =
            correspondence.vertex_to_canonical[member_local];
        const Eigen::Vector3d canonical_offset =
            mesh.positions.at(canonical.vertices.at(static_cast<std::size_t>(canonical_local))) -
            canonical_center;
        covariance += member_offset * canonical_offset.transpose();
        canonical_radius = std::max(canonical_radius, canonical_offset.norm());
    }
    if (!(canonical_radius > 1e-14)) {
        throw std::runtime_error(context + ": component has zero spatial extent");
    }

    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Matrix3d improper_or_proper =
        svd.matrixV() * svd.matrixU().transpose();
    Eigen::Matrix3d corrected_v = svd.matrixV();
    if (improper_or_proper.determinant() < 0.0) {
        // A rank-deficient planar component can give either SVD sign even
        // though a zero-error proper rotation exists.  Enforce SO(3) first;
        // classify a reflection only when the corrected fit actually fails.
        corrected_v.col(2) *= -1.0;
    }
    const Eigen::Matrix3d rotation = corrected_v * svd.matrixU().transpose();
    double maximum_error = 0.0;
    for (std::size_t member_local = 0; member_local < member.vertices.size();
         ++member_local) {
        const int canonical_local = correspondence.vertex_to_canonical[member_local];
        const Eigen::Vector3d predicted =
            rotation * (mesh.positions.at(member.vertices[member_local]) - member_center) +
            canonical_center;
        const Eigen::Vector3d expected =
            mesh.positions.at(canonical.vertices.at(static_cast<std::size_t>(canonical_local)));
        maximum_error = std::max(maximum_error, (predicted - expected).norm());
    }
    if (maximum_error > tolerance * canonical_radius + 1e-12) {
        if (improper_or_proper.determinant() < 0.0) {
            double improper_error = 0.0;
            for (std::size_t member_local = 0;
                 member_local < member.vertices.size(); ++member_local) {
                const int canonical_local =
                    correspondence.vertex_to_canonical[member_local];
                const Eigen::Vector3d predicted =
                    improper_or_proper *
                        (mesh.positions.at(member.vertices[member_local]) -
                         member_center) +
                    canonical_center;
                const Eigen::Vector3d expected = mesh.positions.at(
                    canonical.vertices.at(
                        static_cast<std::size_t>(canonical_local)));
                improper_error =
                    std::max(improper_error, (predicted - expected).norm());
            }
            if (improper_error <= tolerance * canonical_radius + 1e-12) {
                throw std::runtime_error(
                    context +
                    ": correspondence requires a reflection; mirrored reuse is deferred");
            }
        }
        throw std::runtime_error(context + ": geometry is not an exact rigid repeat; max error " +
                                 std::to_string(maximum_error));
    }
}

void validate_member(const Mesh& mesh, const RepeatModel& model,
                     const RepeatGroup& group, const RepeatMember& member,
                     const std::string& context) {
    if (member.component_id < 0 ||
        member.component_id >= static_cast<int>(model.components.size())) {
        throw std::runtime_error(context + ": component index is out of range");
    }
    if (member.component_id == group.canonical_component_id) {
        throw std::runtime_error(context + ": canonical component cannot also be a member");
    }
    const MeshComponent& canonical =
        model.components.at(static_cast<std::size_t>(group.canonical_component_id));
    const MeshComponent& physical =
        model.components.at(static_cast<std::size_t>(member.component_id));
    validate_permutation(member.vertex_to_canonical, physical.vertices.size(),
                         context + " vertex_to_canonical");
    validate_permutation(member.face_to_canonical, physical.faces.size(),
                         context + " face_to_canonical");
    if (physical.vertices.size() != canonical.vertices.size() ||
        physical.faces.size() != canonical.faces.size()) {
        throw std::runtime_error(context + ": component counts differ from canonical");
    }

    const auto physical_vertex_local = global_to_local_vertices(physical);
    const auto canonical_vertex_local = global_to_local_vertices(canonical);
    for (std::size_t physical_face_local = 0;
         physical_face_local < physical.faces.size(); ++physical_face_local) {
        const Triangle& physical_face =
            mesh.triangles.at(physical.faces[physical_face_local]);
        const int canonical_face_local =
            member.face_to_canonical[physical_face_local];
        const Triangle& canonical_face = mesh.triangles.at(
            canonical.faces.at(static_cast<std::size_t>(canonical_face_local)));
        std::array<int, 3> mapped_vertices{};
        std::array<int, 3> canonical_vertices{};
        for (int corner = 0; corner < 3; ++corner) {
            const int physical_global =
                physical_face.position_indices[static_cast<std::size_t>(corner)];
            const int physical_local = physical_vertex_local.at(physical_global);
            mapped_vertices[static_cast<std::size_t>(corner)] =
                member.vertex_to_canonical.at(static_cast<std::size_t>(physical_local));
            canonical_vertices[static_cast<std::size_t>(corner)] =
                canonical_vertex_local.at(
                    canonical_face.position_indices[static_cast<std::size_t>(corner)]);
        }
        if (!cyclically_equal(mapped_vertices, canonical_vertices)) {
            throw std::runtime_error(context + ": face map is topologically incompatible or reverses winding");
        }
    }
    validate_rigid_correspondence(mesh, canonical, physical, member,
                                  model.relative_tolerance, context);
}

}  // namespace

std::vector<MeshComponent> extract_mesh_components(const Mesh& mesh) {
    if (mesh.positions.empty() || mesh.triangles.empty()) {
        throw std::invalid_argument("Cannot extract components from an empty mesh");
    }
    DisjointSet sets(mesh.positions.size());
    for (const Triangle& triangle : mesh.triangles) {
        sets.unite(static_cast<std::size_t>(triangle.position_indices[0]),
                   static_cast<std::size_t>(triangle.position_indices[1]));
        sets.unite(static_cast<std::size_t>(triangle.position_indices[1]),
                   static_cast<std::size_t>(triangle.position_indices[2]));
    }

    std::unordered_map<std::size_t, int> root_to_component;
    std::vector<MeshComponent> components;
    for (std::size_t face = 0; face < mesh.triangles.size(); ++face) {
        const std::size_t root =
            sets.find(static_cast<std::size_t>(mesh.triangles[face].position_indices[0]));
        auto iterator = root_to_component.find(root);
        if (iterator == root_to_component.end()) {
            const int id = static_cast<int>(components.size());
            components.push_back(MeshComponent{id, {}, {}});
            iterator = root_to_component.emplace(root, id).first;
        }
        components[static_cast<std::size_t>(iterator->second)].faces.push_back(
            static_cast<int>(face));
    }
    for (std::size_t vertex = 0; vertex < mesh.positions.size(); ++vertex) {
        const std::size_t root = sets.find(vertex);
        const auto iterator = root_to_component.find(root);
        if (iterator != root_to_component.end()) {
            components[static_cast<std::size_t>(iterator->second)].vertices.push_back(
                static_cast<int>(vertex));
        }
    }
    return components;
}

RepeatModel load_repeat_manifest(const std::filesystem::path& path,
                                 const Mesh& mesh) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Unable to open repeat manifest: " + path.string());
    }
    nlohmann::json json;
    try {
        input >> json;
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error("Invalid repeat manifest JSON: " +
                                 std::string(error.what()));
    }
    if (!json.is_object() || json.value("version", 0) != 1) {
        throw std::runtime_error("Repeat manifest must be an object with version 1");
    }
    if (!json.contains("repeat_groups") || !json.at("repeat_groups").is_array()) {
        throw std::runtime_error("Repeat manifest 'repeat_groups' must be an array");
    }

    RepeatModel model;
    model.components = extract_mesh_components(mesh);
    model.relative_tolerance = json.value("relative_tolerance", 1e-8);
    if (!(model.relative_tolerance > 0.0) ||
        !(model.relative_tolerance <= 1e-3) ||
        !std::isfinite(model.relative_tolerance)) {
        throw std::runtime_error("relative_tolerance must be finite and in (0, 1e-3]");
    }

    std::set<std::string> group_ids;
    std::unordered_set<int> used_components;
    std::size_t group_index = 0;
    for (const auto& group_json : json.at("repeat_groups")) {
        const std::string context = "repeat_groups[" + std::to_string(group_index) + "]";
        if (!group_json.is_object() || !group_json.contains("id") ||
            !group_json.at("id").is_string()) {
            throw std::runtime_error(context + ": id must be a string");
        }
        RepeatGroup group;
        group.id = group_json.at("id").get<std::string>();
        if (group.id.empty() || !group_ids.insert(group.id).second) {
            throw std::runtime_error(context + ": id must be non-empty and unique");
        }
        if (!group_json.contains("canonical_component") ||
            !group_json.at("canonical_component").is_number_integer()) {
            throw std::runtime_error(context + ": canonical_component must be an integer");
        }
        group.canonical_component_id =
            group_json.at("canonical_component").get<int>();
        if (group.canonical_component_id < 0 ||
            group.canonical_component_id >= static_cast<int>(model.components.size())) {
            throw std::runtime_error(context + ": canonical_component is out of range");
        }
        if (!used_components.insert(group.canonical_component_id).second) {
            throw std::runtime_error(context + ": canonical component is already in a repeat group");
        }
        const std::string permission =
            group_json.value("permission", std::string("must_share"));
        if (permission == "must_share") {
            group.permission = ReusePermission::MustShare;
        } else if (permission == "may_share") {
            group.permission = ReusePermission::MayShare;
        } else if (permission == "must_be_unique") {
            group.permission = ReusePermission::MustBeUnique;
        } else {
            throw std::runtime_error(
                context +
                ": permission must be must_share, may_share, or must_be_unique");
        }
        if (!group_json.contains("members") || !group_json.at("members").is_array() ||
            group_json.at("members").empty()) {
            throw std::runtime_error(context + ": members must be a non-empty array");
        }
        std::size_t member_index = 0;
        for (const auto& member_json : group_json.at("members")) {
            const std::string member_context =
                context + ".members[" + std::to_string(member_index) + "]";
            if (!member_json.is_object() || !member_json.contains("component") ||
                !member_json.at("component").is_number_integer()) {
                throw std::runtime_error(member_context + ": component must be an integer");
            }
            RepeatMember member;
            member.component_id = member_json.at("component").get<int>();
            member.vertex_to_canonical =
                read_index_array(member_json, "vertex_to_canonical", member_context);
            member.face_to_canonical =
                read_index_array(member_json, "face_to_canonical", member_context);
            validate_member(mesh, model, group, member, member_context);
            if (!used_components.insert(member.component_id).second) {
                throw std::runtime_error(member_context +
                                         ": component is already in a repeat group");
            }
            group.members.push_back(std::move(member));
            ++member_index;
        }
        model.groups.push_back(std::move(group));
        ++group_index;
    }
    return model;
}

Mesh transfer_canonical_uvs(
    const Mesh& mesh, const RepeatModel& repeats,
    const std::vector<bool>& shared_repeat_groups) {
    if (!shared_repeat_groups.empty() &&
        shared_repeat_groups.size() != repeats.groups.size()) {
        throw std::invalid_argument(
            "Share-decision count does not match repeat groups");
    }
    Mesh result = mesh;
    for (std::size_t group_index = 0; group_index < repeats.groups.size();
         ++group_index) {
        if (!shared_repeat_groups.empty() &&
            !shared_repeat_groups[group_index]) {
            continue;
        }
        const RepeatGroup& group = repeats.groups[group_index];
        const MeshComponent& canonical = repeats.components.at(
            static_cast<std::size_t>(group.canonical_component_id));
        for (const RepeatMember& member : group.members) {
            const MeshComponent& physical =
                repeats.components.at(static_cast<std::size_t>(member.component_id));
            const auto physical_vertex_local = global_to_local_vertices(physical);
            for (std::size_t physical_face_local = 0;
                 physical_face_local < physical.faces.size(); ++physical_face_local) {
                const int physical_face_global = physical.faces[physical_face_local];
                const int canonical_face_local =
                    member.face_to_canonical[physical_face_local];
                const int canonical_face_global =
                    canonical.faces.at(static_cast<std::size_t>(canonical_face_local));
                const Triangle& canonical_face =
                    mesh.triangles.at(static_cast<std::size_t>(canonical_face_global));
                Triangle& physical_face =
                    result.triangles.at(static_cast<std::size_t>(physical_face_global));
                for (int physical_corner = 0; physical_corner < 3; ++physical_corner) {
                    const int physical_vertex_global =
                        physical_face.position_indices[static_cast<std::size_t>(physical_corner)];
                    const int physical_local = physical_vertex_local.at(physical_vertex_global);
                    const int canonical_local =
                        member.vertex_to_canonical.at(static_cast<std::size_t>(physical_local));
                    const int canonical_vertex_global =
                        canonical.vertices.at(static_cast<std::size_t>(canonical_local));
                    int canonical_corner = -1;
                    for (int corner = 0; corner < 3; ++corner) {
                        if (canonical_face.position_indices[static_cast<std::size_t>(corner)] ==
                            canonical_vertex_global) {
                            canonical_corner = corner;
                            break;
                        }
                    }
                    if (canonical_corner < 0) {
                        throw std::logic_error(
                            "Validated correspondence lost face-corner compatibility");
                    }
                    physical_face.texcoord_indices[static_cast<std::size_t>(physical_corner)] =
                        canonical_face.texcoord_indices[static_cast<std::size_t>(canonical_corner)];
                }
            }
        }
    }
    return result;
}

std::vector<int> default_repeat_canonical_components(
    const RepeatModel& repeats) {
    std::vector<int> result;
    result.reserve(repeats.groups.size());
    for (const RepeatGroup& group : repeats.groups) {
        result.push_back(group.canonical_component_id);
    }
    return result;
}

RepeatModel rebase_repeat_canonicals(
    const RepeatModel& repeats,
    const std::vector<int>& canonical_component_ids) {
    if (canonical_component_ids.size() != repeats.groups.size()) {
        throw std::invalid_argument(
            "Canonical-choice count does not match repeat groups");
    }
    RepeatModel result = repeats;
    for (std::size_t group_index = 0; group_index < repeats.groups.size();
         ++group_index) {
        const RepeatGroup& source = repeats.groups[group_index];
        const int selected_component = canonical_component_ids[group_index];
        const MeshComponent& source_canonical = repeats.components.at(
            static_cast<std::size_t>(source.canonical_component_id));

        std::vector<RepeatMember> maps_to_source;
        RepeatMember source_identity;
        source_identity.component_id = source.canonical_component_id;
        source_identity.vertex_to_canonical.resize(
            source_canonical.vertices.size());
        source_identity.face_to_canonical.resize(source_canonical.faces.size());
        std::iota(source_identity.vertex_to_canonical.begin(),
                  source_identity.vertex_to_canonical.end(), 0);
        std::iota(source_identity.face_to_canonical.begin(),
                  source_identity.face_to_canonical.end(), 0);
        maps_to_source.push_back(std::move(source_identity));
        maps_to_source.insert(maps_to_source.end(), source.members.begin(),
                              source.members.end());
        std::sort(maps_to_source.begin(), maps_to_source.end(),
                  [](const RepeatMember& a, const RepeatMember& b) {
                      return a.component_id < b.component_id;
                  });
        const auto selected = std::find_if(
            maps_to_source.begin(), maps_to_source.end(),
            [&](const RepeatMember& member) {
                return member.component_id == selected_component;
            });
        if (selected == maps_to_source.end()) {
            throw std::invalid_argument(
                "Selected canonical component is not in its repeat group");
        }

        std::vector<int> source_vertex_to_selected(
            selected->vertex_to_canonical.size(), -1);
        std::vector<int> source_face_to_selected(
            selected->face_to_canonical.size(), -1);
        for (std::size_t local = 0;
             local < selected->vertex_to_canonical.size(); ++local) {
            source_vertex_to_selected.at(static_cast<std::size_t>(
                selected->vertex_to_canonical[local])) =
                static_cast<int>(local);
        }
        for (std::size_t local = 0;
             local < selected->face_to_canonical.size(); ++local) {
            source_face_to_selected.at(static_cast<std::size_t>(
                selected->face_to_canonical[local])) =
                static_cast<int>(local);
        }

        RepeatGroup rebased;
        rebased.id = source.id;
        rebased.permission = source.permission;
        rebased.canonical_component_id = selected_component;
        for (const RepeatMember& member : maps_to_source) {
            if (member.component_id == selected_component) {
                continue;
            }
            RepeatMember mapped;
            mapped.component_id = member.component_id;
            mapped.vertex_to_canonical.reserve(
                member.vertex_to_canonical.size());
            mapped.face_to_canonical.reserve(member.face_to_canonical.size());
            for (const int source_local : member.vertex_to_canonical) {
                mapped.vertex_to_canonical.push_back(
                    source_vertex_to_selected.at(
                        static_cast<std::size_t>(source_local)));
            }
            for (const int source_local : member.face_to_canonical) {
                mapped.face_to_canonical.push_back(
                    source_face_to_selected.at(
                        static_cast<std::size_t>(source_local)));
            }
            rebased.members.push_back(std::move(mapped));
        }
        result.groups[group_index] = std::move(rebased);
    }
    return result;
}

}  // namespace sharedatlas
