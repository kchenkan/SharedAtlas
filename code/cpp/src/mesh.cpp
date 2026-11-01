#include "sharedatlas/mesh.hpp"

#include <charconv>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace sharedatlas {
namespace {

int parse_integer(std::string_view text, const std::filesystem::path& path,
                  std::size_t line_number, const char* field_name) {
    if (text.empty()) {
        throw std::runtime_error(path.string() + ":" + std::to_string(line_number) +
                                 ": missing " + field_name + " index");
    }
    int value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value == 0) {
        throw std::runtime_error(path.string() + ":" + std::to_string(line_number) +
                                 ": invalid " + field_name + " index '" +
                                 std::string(text) + "'");
    }
    return value;
}

int resolve_obj_index(int obj_index, std::size_t count,
                      const std::filesystem::path& path, std::size_t line_number,
                      const char* field_name) {
    const long long resolved = obj_index > 0
                                   ? static_cast<long long>(obj_index - 1)
                                   : static_cast<long long>(count) + obj_index;
    if (resolved < 0 || resolved >= static_cast<long long>(count)) {
        throw std::runtime_error(path.string() + ":" + std::to_string(line_number) +
                                 ": " + field_name + " index is out of range");
    }
    return static_cast<int>(resolved);
}

std::pair<int, int> parse_face_corner(const std::string& token,
                                      std::size_t position_count,
                                      std::size_t texcoord_count,
                                      const std::filesystem::path& path,
                                      std::size_t line_number) {
    const std::size_t first_slash = token.find('/');
    if (first_slash == std::string::npos) {
        throw std::runtime_error(path.string() + ":" + std::to_string(line_number) +
                                 ": every face corner must contain a texture-coordinate index");
    }
    const std::size_t second_slash = token.find('/', first_slash + 1);
    const std::string_view position_text(token.data(), first_slash);
    const std::size_t uv_end = second_slash == std::string::npos ? token.size() : second_slash;
    const std::string_view uv_text(token.data() + first_slash + 1,
                                   uv_end - first_slash - 1);
    const int position_obj = parse_integer(position_text, path, line_number, "position");
    const int uv_obj = parse_integer(uv_text, path, line_number, "texture-coordinate");
    return {resolve_obj_index(position_obj, position_count, path, line_number, "position"),
            resolve_obj_index(uv_obj, texcoord_count, path, line_number,
                              "texture-coordinate")};
}

void require_finite(double value, const std::filesystem::path& path,
                    std::size_t line_number, const char* kind) {
    if (!std::isfinite(value)) {
        throw std::runtime_error(path.string() + ":" + std::to_string(line_number) +
                                 ": non-finite " + kind + " coordinate");
    }
}

}  // namespace

Mesh load_obj(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Unable to open OBJ file: " + path.string());
    }

    Mesh mesh;
    mesh.source_name = path.filename().string();
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const std::size_t comment = line.find('#');
        if (comment != std::string::npos) {
            line.resize(comment);
        }
        std::istringstream stream(line);
        std::string tag;
        if (!(stream >> tag)) {
            continue;
        }
        if (tag == "v") {
            Eigen::Vector3d position;
            if (!(stream >> position.x() >> position.y() >> position.z())) {
                throw std::runtime_error(path.string() + ":" +
                                         std::to_string(line_number) +
                                         ": malformed vertex position");
            }
            require_finite(position.x(), path, line_number, "position");
            require_finite(position.y(), path, line_number, "position");
            require_finite(position.z(), path, line_number, "position");
            mesh.positions.push_back(position);
        } else if (tag == "vt") {
            Eigen::Vector2d uv;
            if (!(stream >> uv.x() >> uv.y())) {
                throw std::runtime_error(path.string() + ":" +
                                         std::to_string(line_number) +
                                         ": malformed texture coordinate");
            }
            require_finite(uv.x(), path, line_number, "texture");
            require_finite(uv.y(), path, line_number, "texture");
            mesh.texcoords.push_back(uv);
        } else if (tag == "f") {
            std::vector<std::string> corners;
            std::string corner;
            while (stream >> corner) {
                corners.push_back(corner);
            }
            if (corners.size() != 3) {
                throw std::runtime_error(path.string() + ":" +
                                         std::to_string(line_number) +
                                         ": expected a triangulated face with exactly 3 corners, got " +
                                         std::to_string(corners.size()));
            }
            Triangle triangle;
            for (int i = 0; i < 3; ++i) {
                const auto [position, uv] = parse_face_corner(
                    corners[static_cast<std::size_t>(i)], mesh.positions.size(),
                    mesh.texcoords.size(), path, line_number);
                triangle.position_indices[static_cast<std::size_t>(i)] = position;
                triangle.texcoord_indices[static_cast<std::size_t>(i)] = uv;
            }
            mesh.triangles.push_back(triangle);
        }
    }

    if (mesh.positions.empty()) {
        throw std::runtime_error("OBJ contains no vertex positions: " + path.string());
    }
    if (mesh.texcoords.empty()) {
        throw std::runtime_error("OBJ contains no texture coordinates: " + path.string());
    }
    if (mesh.triangles.empty()) {
        throw std::runtime_error("OBJ contains no triangulated faces: " + path.string());
    }
    return mesh;
}

double triangle_area_3d(const Mesh& mesh, std::size_t triangle_index) {
    const Triangle& triangle = mesh.triangles.at(triangle_index);
    const Eigen::Vector3d& p0 = mesh.positions.at(triangle.position_indices[0]);
    const Eigen::Vector3d& p1 = mesh.positions.at(triangle.position_indices[1]);
    const Eigen::Vector3d& p2 = mesh.positions.at(triangle.position_indices[2]);
    return 0.5 * (p1 - p0).cross(p2 - p0).norm();
}

double triangle_signed_area_uv(const Mesh& mesh, std::size_t triangle_index) {
    const Triangle& triangle = mesh.triangles.at(triangle_index);
    const Eigen::Vector2d& u0 = mesh.texcoords.at(triangle.texcoord_indices[0]);
    const Eigen::Vector2d& u1 = mesh.texcoords.at(triangle.texcoord_indices[1]);
    const Eigen::Vector2d& u2 = mesh.texcoords.at(triangle.texcoord_indices[2]);
    const Eigen::Vector2d a = u1 - u0;
    const Eigen::Vector2d b = u2 - u0;
    return 0.5 * (a.x() * b.y() - a.y() * b.x());
}

double total_surface_area(const Mesh& mesh) {
    double area = 0.0;
    for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
        area += triangle_area_3d(mesh, i);
    }
    return area;
}

}  // namespace sharedatlas

