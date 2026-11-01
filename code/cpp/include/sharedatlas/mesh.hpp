#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace sharedatlas {

struct Triangle {
    std::array<int, 3> position_indices{};
    std::array<int, 3> texcoord_indices{};
};

struct Mesh {
    std::vector<Eigen::Vector3d> positions;
    std::vector<Eigen::Vector2d> texcoords;
    std::vector<Triangle> triangles;
    std::string source_name;
};

// Strictly loads triangulated OBJ geometry with one texture-coordinate index
// for every face corner. Polygonal faces, missing UVs, invalid indices, and
// non-finite coordinates are rejected with descriptive exceptions.
Mesh load_obj(const std::filesystem::path& path);

double triangle_area_3d(const Mesh& mesh, std::size_t triangle_index);
double triangle_signed_area_uv(const Mesh& mesh, std::size_t triangle_index);
double total_surface_area(const Mesh& mesh);

}  // namespace sharedatlas
