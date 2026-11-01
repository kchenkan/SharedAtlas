#include "sharedatlas/parameterization.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>

#include <Eigen/Eigenvalues>
#include <Eigen/SparseCore>
#include <Eigen/SparseQR>

namespace sharedatlas {
namespace {

double signed_area(const Eigen::Vector2d& a, const Eigen::Vector2d& b,
                   const Eigen::Vector2d& c) {
    const Eigen::Vector2d ab = b - a;
    const Eigen::Vector2d ac = c - a;
    return 0.5 * (ab.x() * ac.y() - ab.y() * ac.x());
}

std::vector<int> collect_vertices(const Mesh& mesh, const std::vector<int>& faces) {
    std::set<int> unique;
    for (const int face : faces) {
        if (face < 0 || face >= static_cast<int>(mesh.triangles.size())) {
            throw std::invalid_argument("Parameterization face index is out of range");
        }
        for (const int vertex : mesh.triangles[static_cast<std::size_t>(face)].position_indices) {
            unique.insert(vertex);
        }
    }
    return {unique.begin(), unique.end()};
}

std::unordered_map<int, int> make_local_map(const std::vector<int>& vertices) {
    std::unordered_map<int, int> result;
    result.reserve(vertices.size());
    for (std::size_t local = 0; local < vertices.size(); ++local) {
        result.emplace(vertices[local], static_cast<int>(local));
    }
    return result;
}

std::vector<int> boundary_vertices(const Mesh& mesh, const std::vector<int>& faces) {
    std::map<std::pair<int, int>, int> edge_counts;
    for (const int face : faces) {
        const Triangle& triangle = mesh.triangles.at(static_cast<std::size_t>(face));
        for (int edge = 0; edge < 3; ++edge) {
            const int a = triangle.position_indices[static_cast<std::size_t>(edge)];
            const int b = triangle.position_indices[static_cast<std::size_t>((edge + 1) % 3)];
            ++edge_counts[{std::min(a, b), std::max(a, b)}];
        }
    }
    std::set<int> boundary;
    for (const auto& [edge, count] : edge_counts) {
        if (count == 1) {
            boundary.insert(edge.first);
            boundary.insert(edge.second);
        } else if (count > 2) {
            throw std::runtime_error("Chart parameterization encountered a non-manifold edge");
        }
    }
    return {boundary.begin(), boundary.end()};
}

std::pair<int, int> choose_pins(const Mesh& mesh,
                                const std::vector<int>& boundary) {
    if (boundary.size() < 2) {
        throw std::runtime_error("LSCM requires a chart with a boundary");
    }
    auto farthest_from = [&](int source) {
        int farthest = boundary.front();
        double maximum_distance = -1.0;
        for (const int candidate : boundary) {
            const double distance =
                (mesh.positions.at(static_cast<std::size_t>(candidate)) -
                 mesh.positions.at(static_cast<std::size_t>(source)))
                    .squaredNorm();
            if (distance > maximum_distance) {
                maximum_distance = distance;
                farthest = candidate;
            }
        }
        return farthest;
    };
    const int first = farthest_from(boundary.front());
    const int second = farthest_from(first);
    if (first == second) {
        throw std::runtime_error("Unable to choose distinct LSCM boundary pins");
    }
    return {first, second};
}

bool try_planar_projection(const Mesh& mesh, const std::vector<int>& vertices,
                           double relative_tolerance,
                           std::vector<Eigen::Vector2d>& uv) {
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (const int vertex : vertices) {
        center += mesh.positions.at(static_cast<std::size_t>(vertex));
    }
    center /= static_cast<double>(vertices.size());
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (const int vertex : vertices) {
        const Eigen::Vector3d offset =
            mesh.positions.at(static_cast<std::size_t>(vertex)) - center;
        covariance += offset * offset.transpose();
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
    if (solver.info() != Eigen::Success) {
        return false;
    }
    const double largest = solver.eigenvalues()(2);
    if (!(largest > 1e-20) ||
        std::abs(solver.eigenvalues()(0)) > relative_tolerance * largest) {
        return false;
    }
    const Eigen::Vector3d axis_u = solver.eigenvectors().col(2);
    const Eigen::Vector3d axis_v = solver.eigenvectors().col(1);
    uv.resize(vertices.size());
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const Eigen::Vector3d offset =
            mesh.positions.at(static_cast<std::size_t>(vertices[i])) - center;
        uv[i] = Eigen::Vector2d(offset.dot(axis_u), offset.dot(axis_v));
    }
    return true;
}

std::vector<Eigen::Vector2d> solve_lscm(const Mesh& mesh,
                                        const std::vector<int>& faces,
                                        const std::vector<int>& vertices,
                                        const std::unordered_map<int, int>& local) {
    const auto boundary = boundary_vertices(mesh, faces);
    const auto [pin_global_a, pin_global_b] = choose_pins(mesh, boundary);
    const int pin_a = local.at(pin_global_a);
    const int pin_b = local.at(pin_global_b);
    const int vertex_count = static_cast<int>(vertices.size());
    const int variable_count = vertex_count * 2;
    std::vector<bool> fixed(static_cast<std::size_t>(variable_count), false);
    std::vector<double> fixed_value(static_cast<std::size_t>(variable_count), 0.0);
    fixed[static_cast<std::size_t>(pin_a)] = true;
    fixed[static_cast<std::size_t>(pin_b)] = true;
    fixed[static_cast<std::size_t>(vertex_count + pin_a)] = true;
    fixed[static_cast<std::size_t>(vertex_count + pin_b)] = true;
    fixed_value[static_cast<std::size_t>(pin_b)] =
        (mesh.positions.at(static_cast<std::size_t>(pin_global_b)) -
         mesh.positions.at(static_cast<std::size_t>(pin_global_a)))
            .norm();

    std::vector<int> free_index(static_cast<std::size_t>(variable_count), -1);
    int free_count = 0;
    for (int variable = 0; variable < variable_count; ++variable) {
        if (!fixed[static_cast<std::size_t>(variable)]) {
            free_index[static_cast<std::size_t>(variable)] = free_count++;
        }
    }
    const int row_count = static_cast<int>(faces.size()) * 2;
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(faces.size() * 12);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(row_count);

    auto add_coefficient = [&](int row, int variable, double coefficient) {
        if (fixed[static_cast<std::size_t>(variable)]) {
            rhs(row) -= coefficient * fixed_value[static_cast<std::size_t>(variable)];
        } else {
            triplets.emplace_back(row,
                                  free_index[static_cast<std::size_t>(variable)],
                                  coefficient);
        }
    };

    for (std::size_t face_index = 0; face_index < faces.size(); ++face_index) {
        const Triangle& triangle =
            mesh.triangles.at(static_cast<std::size_t>(faces[face_index]));
        const Eigen::Vector3d& p0 =
            mesh.positions.at(static_cast<std::size_t>(triangle.position_indices[0]));
        const Eigen::Vector3d& p1 =
            mesh.positions.at(static_cast<std::size_t>(triangle.position_indices[1]));
        const Eigen::Vector3d& p2 =
            mesh.positions.at(static_cast<std::size_t>(triangle.position_indices[2]));
        const Eigen::Vector3d e1 = p1 - p0;
        const Eigen::Vector3d e2 = p2 - p0;
        const double length = e1.norm();
        const double twice_area = e1.cross(e2).norm();
        if (!(length > 1e-14) || !(twice_area > 1e-14)) {
            throw std::runtime_error("LSCM encountered a degenerate 3D triangle");
        }
        const double x = e1.dot(e2) / length;
        const double y = twice_area / length;
        const std::array<double, 3> gradient_x{-y / twice_area,
                                                y / twice_area, 0.0};
        const std::array<double, 3> gradient_y{(x - length) / twice_area,
                                                -x / twice_area,
                                                length / twice_area};
        const double weight = std::sqrt(0.5 * twice_area);
        const int row_real = static_cast<int>(face_index) * 2;
        const int row_imaginary = row_real + 1;
        for (int corner = 0; corner < 3; ++corner) {
            const int vertex = local.at(
                triangle.position_indices[static_cast<std::size_t>(corner)]);
            const double gx = gradient_x[static_cast<std::size_t>(corner)] * weight;
            const double gy = gradient_y[static_cast<std::size_t>(corner)] * weight;
            add_coefficient(row_real, vertex, gx);
            add_coefficient(row_real, vertex_count + vertex, -gy);
            add_coefficient(row_imaginary, vertex, gy);
            add_coefficient(row_imaginary, vertex_count + vertex, gx);
        }
    }

    Eigen::SparseMatrix<double> system(row_count, free_count);
    system.setFromTriplets(triplets.begin(), triplets.end());
    Eigen::SparseQR<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>> solver;
    solver.compute(system);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("LSCM sparse factorization failed");
    }
    const Eigen::VectorXd solution = solver.solve(rhs);
    if (solver.info() != Eigen::Success || !solution.allFinite()) {
        throw std::runtime_error("LSCM least-squares solve failed");
    }

    std::vector<Eigen::Vector2d> uv(vertices.size(), Eigen::Vector2d::Zero());
    for (int vertex = 0; vertex < vertex_count; ++vertex) {
        const int u_variable = vertex;
        const int v_variable = vertex_count + vertex;
        uv[static_cast<std::size_t>(vertex)].x() =
            fixed[static_cast<std::size_t>(u_variable)]
                ? fixed_value[static_cast<std::size_t>(u_variable)]
                : solution(free_index[static_cast<std::size_t>(u_variable)]);
        uv[static_cast<std::size_t>(vertex)].y() =
            fixed[static_cast<std::size_t>(v_variable)]
                ? fixed_value[static_cast<std::size_t>(v_variable)]
                : solution(free_index[static_cast<std::size_t>(v_variable)]);
    }
    return uv;
}

}  // namespace

ParameterizationResult parameterize_chart_lscm(const Mesh& mesh,
                                                const std::vector<int>& faces,
                                                double planar_relative_tolerance) {
    ParameterizationResult result;
    if (faces.empty()) {
        result.failure_reason = "Cannot parameterize an empty chart";
        return result;
    }
    try {
        result.vertices = collect_vertices(mesh, faces);
        const auto local = make_local_map(result.vertices);
        if (!try_planar_projection(mesh, result.vertices, planar_relative_tolerance,
                                   result.uv)) {
            result.uv = solve_lscm(mesh, faces, result.vertices, local);
        }

        double signed_uv_area = 0.0;
        double absolute_uv_area = 0.0;
        double world_area = 0.0;
        for (const int face : faces) {
            const Triangle& triangle = mesh.triangles.at(static_cast<std::size_t>(face));
            const Eigen::Vector2d& a =
                result.uv.at(static_cast<std::size_t>(local.at(triangle.position_indices[0])));
            const Eigen::Vector2d& b =
                result.uv.at(static_cast<std::size_t>(local.at(triangle.position_indices[1])));
            const Eigen::Vector2d& c =
                result.uv.at(static_cast<std::size_t>(local.at(triangle.position_indices[2])));
            const double area = signed_area(a, b, c);
            signed_uv_area += area;
            absolute_uv_area += std::abs(area);
            world_area += triangle_area_3d(mesh, static_cast<std::size_t>(face));
        }
        if (!(absolute_uv_area > 1e-14) || !(world_area > 1e-14)) {
            throw std::runtime_error("Parameterization has zero UV or world area");
        }
        if (signed_uv_area < 0.0) {
            for (Eigen::Vector2d& uv : result.uv) {
                uv.y() = -uv.y();
            }
        }
        const double scale = std::sqrt(world_area / absolute_uv_area);
        Eigen::Vector2d minimum = result.uv.front() * scale;
        for (Eigen::Vector2d& uv : result.uv) {
            uv *= scale;
            minimum = minimum.cwiseMin(uv);
        }
        for (Eigen::Vector2d& uv : result.uv) {
            uv -= minimum;
            if (!uv.allFinite()) {
                throw std::runtime_error("Parameterization produced non-finite UVs");
            }
        }
        result.valid = true;
    } catch (const std::exception& error) {
        result.valid = false;
        result.failure_reason = error.what();
    }
    return result;
}

void apply_parameterization(Mesh& mesh, const std::vector<int>& faces,
                            const ParameterizationResult& parameterization) {
    if (!parameterization.valid ||
        parameterization.vertices.size() != parameterization.uv.size()) {
        throw std::invalid_argument("Cannot apply an invalid parameterization");
    }
    std::unordered_map<int, int> uv_index;
    uv_index.reserve(parameterization.vertices.size());
    for (std::size_t local = 0; local < parameterization.vertices.size(); ++local) {
        const int index = static_cast<int>(mesh.texcoords.size());
        mesh.texcoords.push_back(parameterization.uv[local]);
        uv_index.emplace(parameterization.vertices[local], index);
    }
    for (const int face : faces) {
        Triangle& triangle = mesh.triangles.at(static_cast<std::size_t>(face));
        for (int corner = 0; corner < 3; ++corner) {
            triangle.texcoord_indices[static_cast<std::size_t>(corner)] =
                uv_index.at(triangle.position_indices[static_cast<std::size_t>(corner)]);
        }
    }
}

}  // namespace sharedatlas

