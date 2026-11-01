#include "sharedatlas/packer.hpp"

#include "sharedatlas/fastatlas_shader_port.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#include <Eigen/SVD>
#include <xatlas.h>

namespace sharedatlas {

const char* packing_oracle_name(PackingOracle oracle) {
    switch (oracle) {
        case PackingOracle::Hybrid:
            return "hybrid";
        case PackingOracle::XatlasOnly:
            return "xatlas";
        case PackingOracle::XatlasCommonScale:
            return "xatlas-common";
        case PackingOracle::IntegerOnly:
            return "integer";
        case PackingOracle::QualityEnsemble:
            return "quality-ensemble";
        case PackingOracle::ChameleonReference:
            return "chameleon-reference";
        case PackingOracle::FastAtlasOfficialShaderPort:
            return "fastatlas-official-shader";
        case PackingOracle::ChameleonLockedRepack:
            return "chameleon-locked-repack";
        case PackingOracle::FastAtlasLockedRepack:
            return "fastatlas-locked-repack";
        case PackingOracle::TabiCpuPort:
            return "tabi-cpu-port";
        case PackingOracle::TabiInspiredProxy:
            return "tabi-inspired-proxy";
    }
    return "unknown";
}

namespace {

constexpr int kMaximumSilhouetteChartCount = 1024;

struct VertexKey {
    int chart = -1;
    int position = -1;
    int texcoord = -1;

    bool operator==(const VertexKey&) const = default;
};

struct VertexKeyHash {
    std::size_t operator()(const VertexKey& key) const noexcept {
        std::size_t value = static_cast<std::size_t>(key.chart);
        value = value * 1'000'003U + static_cast<std::size_t>(key.position);
        value = value * 1'000'003U + static_cast<std::size_t>(key.texcoord);
        return value;
    }
};

struct FaceKey {
    std::array<std::uint32_t, 3> vertices{};

    bool operator==(const FaceKey&) const = default;
};

struct FaceKeyHash {
    std::size_t operator()(const FaceKey& key) const noexcept {
        std::size_t value = key.vertices[0];
        value = value * 1'000'003U + key.vertices[1];
        value = value * 1'000'003U + key.vertices[2];
        return value;
    }
};

FaceKey make_face_key(std::array<std::uint32_t, 3> vertices) {
    std::sort(vertices.begin(), vertices.end());
    return FaceKey{vertices};
}

struct AtlasDeleter {
    void operator()(xatlas::Atlas* atlas) const { xatlas::Destroy(atlas); }
};

double signed_twice_area(const Eigen::Vector2d& a, const Eigen::Vector2d& b,
                         const Eigen::Vector2d& c) {
    const Eigen::Vector2d ab = b - a;
    const Eigen::Vector2d ac = c - a;
    return ab.x() * ac.y() - ab.y() * ac.x();
}

void compact_to_padded_rectangle(PackResult& result, int outer_padding_px) {
    if (result.triangles.empty()) {
        return;
    }
    Eigen::Vector2d minimum = Eigen::Vector2d::Constant(
        std::numeric_limits<double>::infinity());
    Eigen::Vector2d maximum = Eigen::Vector2d::Constant(
        -std::numeric_limits<double>::infinity());
    for (const PackedTriangle& triangle : result.triangles) {
        for (const Eigen::Vector2d& vertex : triangle.vertices) {
            minimum = minimum.cwiseMin(vertex);
            maximum = maximum.cwiseMax(vertex);
        }
    }
    const Eigen::Vector2d extent = maximum - minimum;
    result.width = static_cast<int>(
        std::ceil(extent.x() + 2.0 * static_cast<double>(outer_padding_px)));
    result.height = static_cast<int>(
        std::ceil(extent.y() + 2.0 * static_cast<double>(outer_padding_px)));
    const Eigen::Vector2d available(
        static_cast<double>(result.width) - extent.x(),
        static_cast<double>(result.height) - extent.y());
    const Eigen::Vector2d translation = 0.5 * available - minimum;
    for (PackedTriangle& triangle : result.triangles) {
        for (Eigen::Vector2d& vertex : triangle.vertices) {
            vertex += translation;
        }
    }
}

bool inflate_certified_layout(PackResult& result, int resolution,
                              int outer_padding_px) {
    if (!result.feasible || result.triangles.empty() || resolution <= 0) {
        return false;
    }
    Eigen::Vector2d minimum = Eigen::Vector2d::Constant(
        std::numeric_limits<double>::infinity());
    Eigen::Vector2d maximum = Eigen::Vector2d::Constant(
        -std::numeric_limits<double>::infinity());
    for (const PackedTriangle& triangle : result.triangles) {
        for (const Eigen::Vector2d& vertex : triangle.vertices) {
            minimum = minimum.cwiseMin(vertex);
            maximum = maximum.cwiseMax(vertex);
        }
    }
    const Eigen::Vector2d extent = maximum - minimum;
    const double available = static_cast<double>(
        resolution - 2 * outer_padding_px) - 1e-6;
    if (!(available > 0.0) || !(extent.x() > 0.0) || !(extent.y() > 0.0)) {
        return false;
    }
    const double factor =
        std::min(available / extent.x(), available / extent.y());
    if (!(factor > 1.0) || !std::isfinite(factor)) {
        return true;
    }

    PackResult inflated = result;
    for (PackedTriangle& triangle : inflated.triangles) {
        for (Eigen::Vector2d& vertex : triangle.vertices) {
            vertex = (vertex - minimum) * factor;
        }
    }
    inflated.texels_per_unit *= factor;
    compact_to_padded_rectangle(inflated, outer_padding_px);
    if (inflated.width > resolution || inflated.height > resolution) {
        return true;
    }
    inflated.validation = validate_raster(
        inflated.triangles, inflated.width, inflated.height, outer_padding_px);
    if (!inflated.validation.valid) {
        return true;
    }
    result = std::move(inflated);
    return true;
}

PackingInput lock_chart_orientations(const PackingInput& source,
                                     const PackResult& oriented) {
    if (!oriented.feasible || oriented.triangles.empty() ||
        !(oriented.texels_per_unit > 0.0)) {
        throw std::invalid_argument(
            "Cannot lock chart orientations from an infeasible packing");
    }
    PackingInput result;
    result.total_world_area = source.total_world_area;
    result.chart_count = source.chart_count;
    result.cap_texel_scale_to_resolution =
        source.cap_texel_scale_to_resolution;
    result.discrete_scale_steps = source.discrete_scale_steps;
    result.vertices.reserve(oriented.triangles.size() * 3);
    result.vertex_chart_ids.reserve(oriented.triangles.size() * 3);
    result.indices.reserve(oriented.triangles.size() * 3);
    result.face_chart_ids.reserve(oriented.triangles.size());
    result.face_source_ids.reserve(oriented.triangles.size());

    const double inverse_scale = 1.0 / oriented.texels_per_unit;
    for (const PackedTriangle& triangle : oriented.triangles) {
        if (triangle.chart_id < 0 || triangle.chart_id >= source.chart_count) {
            throw std::runtime_error(
                "Reference packing contains an invalid chart ID");
        }
        result.face_chart_ids.push_back(
            static_cast<std::uint32_t>(triangle.chart_id));
        result.face_source_ids.push_back(triangle.source_face_id);
        for (const Eigen::Vector2d& vertex : triangle.vertices) {
            const auto index =
                static_cast<std::uint32_t>(result.vertices.size());
            result.vertices.push_back(PackingVertex{inverse_scale * vertex});
            result.vertex_chart_ids.push_back(triangle.chart_id);
            result.indices.push_back(index);
        }
    }
    return result;
}

bool fit_native_layout_to_resolution(PackResult& result, int resolution,
                                     int outer_padding_px) {
    if (result.triangles.empty() || resolution <= 0 ||
        result.atlas_count != 1) {
        return false;
    }
    Eigen::Vector2d minimum = Eigen::Vector2d::Constant(
        std::numeric_limits<double>::infinity());
    Eigen::Vector2d maximum = Eigen::Vector2d::Constant(
        -std::numeric_limits<double>::infinity());
    for (const PackedTriangle& triangle : result.triangles) {
        for (const Eigen::Vector2d& vertex : triangle.vertices) {
            minimum = minimum.cwiseMin(vertex);
            maximum = maximum.cwiseMax(vertex);
        }
    }
    const Eigen::Vector2d extent = maximum - minimum;
    const double available = static_cast<double>(
        resolution - 2 * outer_padding_px) - 1e-6;
    if (!(available > 0.0) || !(extent.x() > 0.0) ||
        !(extent.y() > 0.0)) {
        return false;
    }
    const double factor =
        std::min(available / extent.x(), available / extent.y());
    if (!(factor > 0.0) || !std::isfinite(factor)) {
        return false;
    }
    for (PackedTriangle& triangle : result.triangles) {
        for (Eigen::Vector2d& vertex : triangle.vertices) {
            vertex = (vertex - minimum) * factor;
        }
    }
    compact_to_padded_rectangle(result, outer_padding_px);
    if (result.width > resolution || result.height > resolution) {
        return false;
    }
    result.validation = validate_raster(
        result.triangles, result.width, result.height, outer_padding_px);
    result.feasible = result.validation.valid;
    if (!result.feasible) {
        result.failure_reason =
            "Fitted xatlas native layout failed raster/gutter validation";
    } else {
        result.failure_reason.clear();
    }
    return result.feasible;
}

struct FittedChartTransform {
    Eigen::Matrix2d rotation = Eigen::Matrix2d::Identity();
    double minimum_scale = 0.0;
};

FittedChartTransform fit_xatlas_chart_transform(
    const PackingInput& input, const xatlas::Mesh& output,
    const std::vector<std::uint32_t>& vertices,
    bool allow_quarter_turn_rotation, bool allow_free_rotation) {
    Eigen::Vector2d source_center = Eigen::Vector2d::Zero();
    Eigen::Vector2d output_center = Eigen::Vector2d::Zero();
    for (const std::uint32_t output_vertex : vertices) {
        const xatlas::Vertex& vertex = output.vertexArray[output_vertex];
        source_center += input.vertices[vertex.xref].uv.cast<double>();
        output_center += Eigen::Vector2d(vertex.uv[0], vertex.uv[1]);
    }
    source_center /= static_cast<double>(vertices.size());
    output_center /= static_cast<double>(vertices.size());
    Eigen::Matrix2d source_covariance = Eigen::Matrix2d::Zero();
    Eigen::Matrix2d cross_covariance = Eigen::Matrix2d::Zero();
    for (const std::uint32_t output_vertex : vertices) {
        const xatlas::Vertex& vertex = output.vertexArray[output_vertex];
        const Eigen::Vector2d source =
            input.vertices[vertex.xref].uv.cast<double>() - source_center;
        const Eigen::Vector2d packed =
            Eigen::Vector2d(vertex.uv[0], vertex.uv[1]) - output_center;
        source_covariance += source * source.transpose();
        cross_covariance += packed * source.transpose();
    }
    const Eigen::JacobiSVD<Eigen::Matrix2d> source_svd(
        source_covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Vector2d source_singular = source_svd.singularValues();
    if (!(source_singular.minCoeff() >
          1e-12 * std::max(1.0, source_singular.maxCoeff()))) {
        throw std::runtime_error(
            "Cannot recover the packing transform of a degenerate chart");
    }
    const Eigen::Matrix2d affine =
        cross_covariance * source_covariance.inverse();
    const Eigen::JacobiSVD<Eigen::Matrix2d> affine_svd(
        affine, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix2d fitted_transform =
        affine_svd.matrixU() * affine_svd.matrixV().transpose();
    const bool axis_swap = fitted_transform.determinant() < 0.0;

    FittedChartTransform result;
    result.minimum_scale = affine_svd.singularValues().minCoeff();
    if (allow_free_rotation) {
        result.rotation = fitted_transform;
        if (axis_swap) {
            Eigen::Matrix2d repair = Eigen::Matrix2d::Identity();
            repair(0, 0) = -1.0;
            result.rotation = repair * result.rotation;
        }
    } else {
        constexpr double kHalfPi = 1.57079632679489661923;
        if (axis_swap && !allow_quarter_turn_rotation) {
            throw std::runtime_error(
                "xatlas swapped chart axes while packing rotation was disabled");
        }
        const double angle = axis_swap ? kHalfPi : 0.0;
        result.rotation << std::cos(angle), -std::sin(angle),
                           std::sin(angle), std::cos(angle);
    }
    return result;
}

double maximum_uniform_scale_for_xatlas_layout(
    const PackingInput& input, const xatlas::Mesh& output,
    bool allow_quarter_turn_rotation, bool allow_free_rotation) {
    std::vector<std::vector<std::uint32_t>> chart_vertices(
        static_cast<std::size_t>(input.chart_count));
    for (std::uint32_t output_vertex = 0; output_vertex < output.vertexCount;
         ++output_vertex) {
        const xatlas::Vertex& vertex = output.vertexArray[output_vertex];
        if (vertex.xref >= input.vertices.size()) {
            throw std::runtime_error(
                "xatlas returned an out-of-range source reference");
        }
        const int chart = input.vertex_chart_ids[vertex.xref];
        if (chart < 0 || chart >= input.chart_count) {
            throw std::runtime_error("Packing input contains an invalid chart ID");
        }
        chart_vertices[static_cast<std::size_t>(chart)].push_back(output_vertex);
    }
    double common_scale = std::numeric_limits<double>::infinity();
    for (const auto& vertices : chart_vertices) {
        if (vertices.empty()) {
            throw std::runtime_error("xatlas omitted a chart from its output");
        }
        const FittedChartTransform fitted = fit_xatlas_chart_transform(
            input, output, vertices, allow_quarter_turn_rotation,
            allow_free_rotation);
        common_scale = std::min(common_scale, fitted.minimum_scale);
    }
    if (!(common_scale > 0.0) || !std::isfinite(common_scale)) {
        throw std::runtime_error(
            "Unable to infer a common scale from the xatlas layout");
    }
    return common_scale * (1.0 - 1e-6);
}

std::vector<Eigen::Vector2d> restore_exact_chart_scales(
    const PackingInput& input, const xatlas::Mesh& output,
    double requested_scale, bool allow_quarter_turn_rotation,
    bool allow_free_rotation,
    bool& scale_preserved) {
    std::vector<std::vector<std::uint32_t>> chart_vertices(
        static_cast<std::size_t>(input.chart_count));
    for (std::uint32_t output_vertex = 0; output_vertex < output.vertexCount;
         ++output_vertex) {
        const xatlas::Vertex& vertex = output.vertexArray[output_vertex];
        if (vertex.xref >= input.vertices.size()) {
            throw std::runtime_error("xatlas returned an out-of-range source reference");
        }
        const int chart = input.vertex_chart_ids[vertex.xref];
        if (chart < 0 || chart >= input.chart_count) {
            throw std::runtime_error("Packing input contains an invalid chart ID");
        }
        chart_vertices[static_cast<std::size_t>(chart)].push_back(output_vertex);
    }

    std::vector<Eigen::Vector2d> restored(output.vertexCount);
    scale_preserved = true;
    for (int chart = 0; chart < input.chart_count; ++chart) {
        const auto& vertices = chart_vertices[static_cast<std::size_t>(chart)];
        if (vertices.empty()) {
            throw std::runtime_error("xatlas omitted a chart from its output");
        }
        const FittedChartTransform fitted = fit_xatlas_chart_transform(
            input, output, vertices, allow_quarter_turn_rotation,
            allow_free_rotation);
        const Eigen::Matrix2d& rotation = fitted.rotation;

        Eigen::Vector2d output_min(std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity());
        Eigen::Vector2d output_max(-std::numeric_limits<double>::infinity(),
                                   -std::numeric_limits<double>::infinity());
        Eigen::Vector2d exact_min = output_min;
        Eigen::Vector2d exact_max = output_max;
        std::vector<Eigen::Vector2d> exact(vertices.size());
        for (std::size_t i = 0; i < vertices.size(); ++i) {
            const xatlas::Vertex& vertex = output.vertexArray[vertices[i]];
            const Eigen::Vector2d packed(vertex.uv[0], vertex.uv[1]);
            output_min = output_min.cwiseMin(packed);
            output_max = output_max.cwiseMax(packed);
            exact[i] = requested_scale * rotation *
                       input.vertices[vertex.xref].uv.cast<double>();
            exact_min = exact_min.cwiseMin(exact[i]);
            exact_max = exact_max.cwiseMax(exact[i]);
        }
        const Eigen::Vector2d output_extent = output_max - output_min;
        const Eigen::Vector2d exact_extent = exact_max - exact_min;
        const double extent_tolerance =
            1e-5 * std::max(1.0, exact_extent.maxCoeff());
        if ((exact_extent.array() > output_extent.array() + extent_tolerance).any()) {
            scale_preserved = false;
        }
        const Eigen::Vector2d translation =
            0.5 * (output_min + output_max - exact_min - exact_max);
        for (std::size_t i = 0; i < vertices.size(); ++i) {
            restored[vertices[i]] = exact[i] + translation;
        }
    }
    return restored;
}

struct IntegerRectangle {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

bool rectangles_intersect(const IntegerRectangle& left,
                          const IntegerRectangle& right) {
    return left.x < right.x + right.width &&
           right.x < left.x + left.width &&
           left.y < right.y + right.height &&
           right.y < left.y + left.height;
}

bool rectangle_contains(const IntegerRectangle& outer,
                        const IntegerRectangle& inner) {
    return inner.x >= outer.x && inner.y >= outer.y &&
           inner.x + inner.width <= outer.x + outer.width &&
           inner.y + inner.height <= outer.y + outer.height;
}

void subtract_rectangle(std::vector<IntegerRectangle>& free_rectangles,
                        const IntegerRectangle& placed) {
    std::vector<IntegerRectangle> split;
    for (const IntegerRectangle& free : free_rectangles) {
        if (!rectangles_intersect(free, placed)) {
            split.push_back(free);
            continue;
        }
        if (placed.x > free.x) {
            split.push_back(
                {free.x, free.y, placed.x - free.x, free.height});
        }
        const int free_right = free.x + free.width;
        const int placed_right = placed.x + placed.width;
        if (placed_right < free_right) {
            split.push_back(
                {placed_right, free.y, free_right - placed_right, free.height});
        }
        if (placed.y > free.y) {
            split.push_back(
                {free.x, free.y, free.width, placed.y - free.y});
        }
        const int free_bottom = free.y + free.height;
        const int placed_bottom = placed.y + placed.height;
        if (placed_bottom < free_bottom) {
            split.push_back(
                {free.x, placed_bottom, free.width, free_bottom - placed_bottom});
        }
    }
    split.erase(std::remove_if(split.begin(), split.end(),
                               [](const IntegerRectangle& rectangle) {
                                   return rectangle.width <= 0 ||
                                          rectangle.height <= 0;
                               }),
                split.end());
    std::vector<bool> remove(split.size(), false);
    for (std::size_t i = 0; i < split.size(); ++i) {
        for (std::size_t j = 0; j < split.size(); ++j) {
            if (i != j && rectangle_contains(split[j], split[i])) {
                remove[i] = true;
                break;
            }
        }
    }
    free_rectangles.clear();
    for (std::size_t i = 0; i < split.size(); ++i) {
        if (!remove[i]) {
            free_rectangles.push_back(split[i]);
        }
    }
}

PackResult pack_with_integer_rectangles(const PackingInput& input,
                                        const PackOptions& options,
                                        const std::vector<int>& order) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<Eigen::Vector2d> minimum(
        static_cast<std::size_t>(input.chart_count),
        Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity()));
    std::vector<Eigen::Vector2d> maximum(
        static_cast<std::size_t>(input.chart_count),
        Eigen::Vector2d::Constant(-std::numeric_limits<double>::infinity()));
    for (std::size_t vertex = 0; vertex < input.vertices.size(); ++vertex) {
        const int chart = input.vertex_chart_ids.at(vertex);
        const Eigen::Vector2d uv = input.vertices[vertex].uv.cast<double>();
        minimum[static_cast<std::size_t>(chart)] =
            minimum[static_cast<std::size_t>(chart)].cwiseMin(uv);
        maximum[static_cast<std::size_t>(chart)] =
            maximum[static_cast<std::size_t>(chart)].cwiseMax(uv);
    }

    // A rectangle layout cannot fit if the sum of its padded rectangle areas
    // already exceeds the atlas. Reject that scale before running MaxRects;
    // this is a strict lower bound and is especially valuable for thousands
    // of gutter-dominated micro-charts.
    std::uint64_t padded_rectangle_area = 0;
    const std::uint64_t atlas_area =
        static_cast<std::uint64_t>(options.resolution) * options.resolution;
    for (int chart = 0; chart < input.chart_count; ++chart) {
        const Eigen::Vector2d extent =
            maximum[static_cast<std::size_t>(chart)] -
            minimum[static_cast<std::size_t>(chart)];
        const int width = static_cast<int>(
                              std::ceil(extent.x() * options.texels_per_unit)) +
                          2 * options.gutter_px;
        const int height = static_cast<int>(
                               std::ceil(extent.y() * options.texels_per_unit)) +
                           2 * options.gutter_px;
        if (width > options.resolution || height > options.resolution) {
            PackResult failure;
            failure.texels_per_unit = options.texels_per_unit;
            failure.failure_reason =
                "integer rectangle exceeds atlas dimensions";
            failure.packer_time_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start)
                    .count();
            return failure;
        }
        padded_rectangle_area +=
            static_cast<std::uint64_t>(width) * height;
        if (padded_rectangle_area > atlas_area) {
            PackResult failure;
            failure.texels_per_unit = options.texels_per_unit;
            failure.failure_reason =
                "padded rectangle area exceeds atlas area";
            failure.packer_time_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start)
                    .count();
            return failure;
        }
    }

    struct Placement {
        IntegerRectangle rectangle;
        bool rotated = false;
    };
    std::vector<Placement> placements(
        static_cast<std::size_t>(input.chart_count));
    bool all_placed = true;
    if (input.chart_count > kMaximumSilhouetteChartCount) {
        struct Shelf {
            int y = 0;
            int height = 0;
            int next_x = 0;
        };
        std::vector<Shelf> shelves;
        int used_width = 0;
        int used_height = 0;
        for (const int chart : order) {
            const Eigen::Vector2d extent =
                maximum[static_cast<std::size_t>(chart)] -
                minimum[static_cast<std::size_t>(chart)];
            const int width = static_cast<int>(
                                  std::ceil(extent.x() *
                                            options.texels_per_unit)) +
                              2 * options.gutter_px;
            const int height = static_cast<int>(
                                   std::ceil(extent.y() *
                                             options.texels_per_unit)) +
                               2 * options.gutter_px;
            bool found = false;
            int selected_shelf = -1;
            int selected_width = 0;
            int selected_height = 0;
            bool selected_rotation = false;
            std::tuple<std::uint64_t, int, int, int, int, int>
                selected_score;
            for (int rotation = 0;
                 rotation < (options.allow_quarter_turn_rotation ? 2 : 1);
                 ++rotation) {
                const int candidate_width = rotation ? height : width;
                const int candidate_height = rotation ? width : height;
                for (int shelf_index = 0;
                     shelf_index < static_cast<int>(shelves.size());
                     ++shelf_index) {
                    const Shelf& shelf =
                        shelves[static_cast<std::size_t>(shelf_index)];
                    if (candidate_height > shelf.height ||
                        shelf.next_x + candidate_width > options.resolution) {
                        continue;
                    }
                    const int new_width =
                        std::max(used_width, shelf.next_x + candidate_width);
                    const auto score = std::make_tuple(
                        static_cast<std::uint64_t>(new_width) * used_height,
                        std::max(new_width, used_height),
                        shelf.height - candidate_height,
                        options.resolution - shelf.next_x - candidate_width,
                        rotation, shelf_index);
                    if (!found || score < selected_score) {
                        found = true;
                        selected_shelf = shelf_index;
                        selected_width = candidate_width;
                        selected_height = candidate_height;
                        selected_rotation = rotation != 0;
                        selected_score = score;
                    }
                }
                if (used_height + candidate_height <= options.resolution) {
                    const int new_width = std::max(used_width, candidate_width);
                    const int new_height = used_height + candidate_height;
                    const auto score = std::make_tuple(
                        static_cast<std::uint64_t>(new_width) * new_height,
                        std::max(new_width, new_height), 0,
                        options.resolution - candidate_width, rotation,
                        static_cast<int>(shelves.size()));
                    if (!found || score < selected_score) {
                        found = true;
                        selected_shelf = static_cast<int>(shelves.size());
                        selected_width = candidate_width;
                        selected_height = candidate_height;
                        selected_rotation = rotation != 0;
                        selected_score = score;
                    }
                }
            }
            if (!found) {
                all_placed = false;
                break;
            }
            IntegerRectangle selected;
            if (selected_shelf == static_cast<int>(shelves.size())) {
                selected = {0, used_height, selected_width, selected_height};
                shelves.push_back(
                    {used_height, selected_height, selected_width});
                used_height += selected_height;
            } else {
                Shelf& shelf =
                    shelves[static_cast<std::size_t>(selected_shelf)];
                selected = {shelf.next_x, shelf.y, selected_width,
                            selected_height};
                shelf.next_x += selected_width;
            }
            used_width = std::max(used_width, selected.x + selected.width);
            placements[static_cast<std::size_t>(chart)] =
                {selected, selected_rotation};
        }
    } else {
        std::vector<IntegerRectangle> free_rectangles{
            {0, 0, options.resolution, options.resolution}};
        for (const int chart : order) {
            const Eigen::Vector2d extent =
                maximum[static_cast<std::size_t>(chart)] -
                minimum[static_cast<std::size_t>(chart)];
            const int content_width = static_cast<int>(
                std::ceil(extent.x() * options.texels_per_unit));
            const int content_height = static_cast<int>(
                std::ceil(extent.y() * options.texels_per_unit));
            const int width = content_width + 2 * options.gutter_px;
            const int height = content_height + 2 * options.gutter_px;

            bool found = false;
            IntegerRectangle selected;
            bool selected_rotation = false;
            std::tuple<int, int, int, int, int> selected_score;
            for (const IntegerRectangle& free : free_rectangles) {
                for (int rotation = 0;
                     rotation <
                         (options.allow_quarter_turn_rotation ? 2 : 1);
                     ++rotation) {
                    const int candidate_width = rotation ? height : width;
                    const int candidate_height = rotation ? width : height;
                    if (candidate_width > free.width ||
                        candidate_height > free.height) {
                        continue;
                    }
                    const int leftover_x = free.width - candidate_width;
                    const int leftover_y = free.height - candidate_height;
                    const auto score = std::make_tuple(
                        std::min(leftover_x, leftover_y),
                        std::max(leftover_x, leftover_y), free.y, free.x,
                        rotation);
                    if (!found || score < selected_score) {
                        found = true;
                        selected = {free.x, free.y, candidate_width,
                                    candidate_height};
                        selected_rotation = rotation != 0;
                        selected_score = score;
                    }
                }
            }
            if (!found) {
                all_placed = false;
                break;
            }
            placements[static_cast<std::size_t>(chart)] =
                {selected, selected_rotation};
            subtract_rectangle(free_rectangles, selected);
        }
    }

    PackResult result;
    result.texels_per_unit = options.texels_per_unit;
    result.atlas_count = all_placed ? 1 : 0;
    result.scale_preserved = true;
    if (!all_placed) {
        result.failure_reason =
            "integer rectangle layout could not place every chart";
    } else {
        result.triangles.reserve(input.face_chart_ids.size());
        for (std::size_t face = 0; face < input.face_chart_ids.size(); ++face) {
            const int chart = static_cast<int>(input.face_chart_ids[face]);
            const Placement& placement =
                placements.at(static_cast<std::size_t>(chart));
            const Eigen::Vector2d extent =
                (maximum[static_cast<std::size_t>(chart)] -
                 minimum[static_cast<std::size_t>(chart)]) *
                options.texels_per_unit;
            PackedTriangle triangle;
            triangle.triangle_id = static_cast<int>(face);
            triangle.source_face_id = input.face_source_ids[face];
            triangle.chart_id = chart;
            for (int corner = 0; corner < 3; ++corner) {
                const std::uint32_t vertex =
                    input.indices[face * 3 + static_cast<std::size_t>(corner)];
                Eigen::Vector2d local =
                    (input.vertices[vertex].uv.cast<double>() -
                     minimum[static_cast<std::size_t>(chart)]) *
                    options.texels_per_unit;
                if (placement.rotated) {
                    local = Eigen::Vector2d(extent.y() - local.y(), local.x());
                }
                triangle.vertices[static_cast<std::size_t>(corner)] =
                    local + Eigen::Vector2d(
                                placement.rectangle.x + options.gutter_px,
                                placement.rectangle.y + options.gutter_px);
            }
            result.triangles.push_back(triangle);
        }
        compact_to_padded_rectangle(result, options.gutter_px);
        if (result.width <= options.resolution &&
            result.height <= options.resolution) {
            result.validation = validate_raster(
                result.triangles, result.width, result.height,
                options.gutter_px);
            result.feasible = result.validation.valid;
        }
        if (!result.feasible) {
            result.failure_reason =
                "integer rectangle layout failed raster validation";
        }
    }
    result.packer_time_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();
    return result;
}

PackResult pack_with_integer_rectangles_multistart(
    const PackingInput& input, const PackOptions& options, int max_starts) {
    std::vector<Eigen::Vector2d> minimum(
        static_cast<std::size_t>(input.chart_count),
        Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity()));
    std::vector<Eigen::Vector2d> maximum(
        static_cast<std::size_t>(input.chart_count),
        Eigen::Vector2d::Constant(-std::numeric_limits<double>::infinity()));
    for (std::size_t vertex = 0; vertex < input.vertices.size(); ++vertex) {
        const int chart = input.vertex_chart_ids.at(vertex);
        const Eigen::Vector2d uv = input.vertices[vertex].uv.cast<double>();
        minimum[static_cast<std::size_t>(chart)] =
            minimum[static_cast<std::size_t>(chart)].cwiseMin(uv);
        maximum[static_cast<std::size_t>(chart)] =
            maximum[static_cast<std::size_t>(chart)].cwiseMax(uv);
    }
    std::vector<int> identity(static_cast<std::size_t>(input.chart_count));
    std::iota(identity.begin(), identity.end(), 0);
    std::vector<std::vector<int>> orders;
    const auto add_order = [&](const auto& score, bool descending = true) {
        std::vector<int> order = identity;
        std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
            const double left_score = static_cast<double>(score(left));
            const double right_score = static_cast<double>(score(right));
            return descending
                       ? std::make_pair(-left_score, left) <
                             std::make_pair(-right_score, right)
                       : std::make_pair(left_score, left) <
                             std::make_pair(right_score, right);
        });
        if (std::find(orders.begin(), orders.end(), order) == orders.end()) {
            orders.push_back(std::move(order));
        }
    };
    const auto extent = [&](int chart) {
        return maximum[static_cast<std::size_t>(chart)] -
               minimum[static_cast<std::size_t>(chart)];
    };
    add_order([&](int chart) { return extent(chart).prod(); });
    add_order([&](int chart) { return extent(chart).maxCoeff(); });
    add_order([&](int chart) { return extent(chart).sum(); });
    orders.push_back(identity);
    // Standalone packing cannot borrow chart orderings or orientations from
    // external methods. Broaden its deterministic order portfolio using only
    // chart geometry, including padding-aware priorities for micro charts.
    add_order([&](int chart) { return extent(chart).x(); });
    add_order([&](int chart) { return extent(chart).y(); });
    add_order([&](int chart) { return extent(chart).minCoeff(); });
    add_order([&](int chart) {
        const Eigen::Vector2d value = extent(chart);
        return value.maxCoeff() / std::max(value.minCoeff(), 1e-12);
    });
    add_order([&](int chart) {
        const Eigen::Vector2d value = extent(chart) * options.texels_per_unit;
        const double width = std::ceil(value.x()) + 2 * options.gutter_px;
        const double height = std::ceil(value.y()) + 2 * options.gutter_px;
        return width * height;
    });
    add_order([&](int chart) {
        const Eigen::Vector2d value = extent(chart) * options.texels_per_unit;
        return std::ceil(value.x()) + std::ceil(value.y()) +
               4.0 * options.gutter_px;
    });
    add_order([&](int chart) { return extent(chart).prod(); }, false);
    add_order([&](int chart) { return extent(chart).maxCoeff(); }, false);

    PackResult best;
    PackResult first_failure;
    bool have_failure = false;
    double accumulated_time_ms = 0.0;
    const int starts = std::min(max_starts, static_cast<int>(orders.size()));
    for (int start = 0; start < starts; ++start) {
        PackResult candidate = pack_with_integer_rectangles(
            input, options, orders[static_cast<std::size_t>(start)]);
        accumulated_time_ms += candidate.packer_time_ms;
        if (!candidate.feasible) {
            if (!have_failure) {
                first_failure = candidate;
                have_failure = true;
            }
            continue;
        }
        const auto score = [](const PackResult& packed) {
            return std::tuple<std::uint64_t, int, int>(
                static_cast<std::uint64_t>(packed.width) * packed.height,
                std::max(packed.width, packed.height), packed.width);
        };
        if (!best.feasible || score(candidate) < score(best)) {
            best = std::move(candidate);
        }
    }
    if (!best.feasible) {
        best = std::move(first_failure);
    }
    best.packer_time_ms = accumulated_time_ms;
    return best;
}

double silhouette_edge_function(const Eigen::Vector2d& a,
                                const Eigen::Vector2d& b,
                                const Eigen::Vector2d& point) {
    const Eigen::Vector2d edge = b - a;
    const Eigen::Vector2d offset = point - a;
    return edge.x() * offset.y() - edge.y() * offset.x();
}

bool silhouette_top_left_edge(const Eigen::Vector2d& a,
                              const Eigen::Vector2d& b) {
    const Eigen::Vector2d edge = b - a;
    constexpr double epsilon = 1e-12;
    return edge.y() > epsilon ||
           (std::abs(edge.y()) <= epsilon && edge.x() < 0.0);
}

bool silhouette_covers(const std::array<Eigen::Vector2d, 3>& triangle,
                       const Eigen::Vector2d& point) {
    constexpr double epsilon = 1e-10;
    for (int edge = 0; edge < 3; ++edge) {
        const Eigen::Vector2d& a = triangle[static_cast<std::size_t>(edge)];
        const Eigen::Vector2d& b =
            triangle[static_cast<std::size_t>((edge + 1) % 3)];
        const double value = silhouette_edge_function(a, b, point);
        if (value < -epsilon ||
            (std::abs(value) <= epsilon &&
             !silhouette_top_left_edge(a, b))) {
            return false;
        }
    }
    return true;
}

struct SilhouetteRun {
    int first = 0;
    int last = -1;
};

struct SilhouetteVariant {
    double angle = 0.0;
    Eigen::Matrix2d rotation = Eigen::Matrix2d::Identity();
    Eigen::Vector2d transformed_minimum = Eigen::Vector2d::Zero();
    int width = 0;
    int height = 0;
    std::uint64_t occupied_pixels = 0;
    std::vector<std::vector<SilhouetteRun>> rows;
};

struct SilhouettePlacement {
    bool placed = false;
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    int variant = 0;
};

std::vector<SilhouetteVariant> build_silhouette_variants(
    const PackingInput& input, int chart, const std::vector<std::size_t>& faces,
    const PackOptions& options) {
    std::vector<std::uint32_t> vertices;
    for (const std::size_t face : faces) {
        for (int corner = 0; corner < 3; ++corner) {
            vertices.push_back(
                input.indices[face * 3 + static_cast<std::size_t>(corner)]);
        }
    }
    std::sort(vertices.begin(), vertices.end());
    vertices.erase(std::unique(vertices.begin(), vertices.end()), vertices.end());
    if (vertices.empty()) {
        throw std::runtime_error("Cannot rasterize an empty packing chart");
    }

    Eigen::Vector2d center = Eigen::Vector2d::Zero();
    for (const std::uint32_t vertex : vertices) {
        center += input.vertices[vertex].uv.cast<double>();
    }
    center /= static_cast<double>(vertices.size());
    Eigen::Matrix2d covariance = Eigen::Matrix2d::Zero();
    for (const std::uint32_t vertex : vertices) {
        const Eigen::Vector2d offset =
            input.vertices[vertex].uv.cast<double>() - center;
        covariance += offset * offset.transpose();
    }
    const double principal_angle =
        -0.5 * std::atan2(2.0 * covariance(0, 1),
                          covariance(0, 0) - covariance(1, 1));
    constexpr double kHalfPi = 1.57079632679489661923;
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kFifteenDegrees = kPi / 12.0;
    std::vector<double> angles{0.0};
    if (options.allow_quarter_turn_rotation) {
        angles.push_back(kHalfPi);
    }
    if (options.allow_free_rotation) {
        angles.insert(angles.end(),
                      {principal_angle, principal_angle + kHalfPi,
                       principal_angle - kFifteenDegrees,
                       principal_angle + kFifteenDegrees,
                       principal_angle + kHalfPi - kFifteenDegrees,
                       principal_angle + kHalfPi + kFifteenDegrees});
    }
    for (double& angle : angles) {
        angle = std::fmod(angle, kPi);
        if (angle < 0.0) {
            angle += kPi;
        }
    }
    std::sort(angles.begin(), angles.end());
    angles.erase(std::unique(angles.begin(), angles.end(),
                             [](double left, double right) {
                                 return std::abs(left - right) < 1e-7;
                             }),
                 angles.end());

    std::vector<SilhouetteVariant> variants;
    variants.reserve(angles.size());
    for (const double angle : angles) {
        SilhouetteVariant variant;
        variant.angle = angle;
        variant.rotation << std::cos(angle), -std::sin(angle),
                            std::sin(angle), std::cos(angle);
        Eigen::Vector2d minimum = Eigen::Vector2d::Constant(
            std::numeric_limits<double>::infinity());
        Eigen::Vector2d maximum = Eigen::Vector2d::Constant(
            -std::numeric_limits<double>::infinity());
        for (const std::uint32_t vertex : vertices) {
            const Eigen::Vector2d transformed =
                options.texels_per_unit * variant.rotation *
                input.vertices[vertex].uv.cast<double>();
            minimum = minimum.cwiseMin(transformed);
            maximum = maximum.cwiseMax(transformed);
        }
        variant.transformed_minimum = minimum;
        const Eigen::Vector2d extent = maximum - minimum;
        variant.width =
            std::max(1, static_cast<int>(std::ceil(extent.x()))) +
            2 * options.gutter_px;
        variant.height =
            std::max(1, static_cast<int>(std::ceil(extent.y()))) +
            2 * options.gutter_px;
        if (variant.width > options.resolution ||
            variant.height > options.resolution) {
            continue;
        }
        std::vector<std::uint8_t> mask(
            static_cast<std::size_t>(variant.width) * variant.height, 0);
        for (const std::size_t face : faces) {
            std::array<Eigen::Vector2d, 3> triangle{};
            for (int corner = 0; corner < 3; ++corner) {
                const std::uint32_t vertex =
                    input.indices[face * 3 + static_cast<std::size_t>(corner)];
                triangle[static_cast<std::size_t>(corner)] =
                    options.texels_per_unit * variant.rotation *
                        input.vertices[vertex].uv.cast<double>() -
                    minimum + Eigen::Vector2d::Constant(options.gutter_px);
            }
            const double twice_area = silhouette_edge_function(
                triangle[0], triangle[1], triangle[2]);
            if (std::abs(twice_area) <= 1e-14) {
                continue;
            }
            if (twice_area < 0.0) {
                std::swap(triangle[1], triangle[2]);
            }
            Eigen::Vector2d triangle_min = triangle[0];
            Eigen::Vector2d triangle_max = triangle[0];
            for (int corner = 1; corner < 3; ++corner) {
                triangle_min = triangle_min.cwiseMin(
                    triangle[static_cast<std::size_t>(corner)]);
                triangle_max = triangle_max.cwiseMax(
                    triangle[static_cast<std::size_t>(corner)]);
            }
            const int min_x = std::max(
                0, static_cast<int>(std::ceil(triangle_min.x() - 0.5)));
            const int max_x = std::min(
                variant.width - 1,
                static_cast<int>(std::floor(triangle_max.x() - 0.5)));
            const int min_y = std::max(
                0, static_cast<int>(std::ceil(triangle_min.y() - 0.5)));
            const int max_y = std::min(
                variant.height - 1,
                static_cast<int>(std::floor(triangle_max.y() - 0.5)));
            for (int y = min_y; y <= max_y; ++y) {
                for (int x = min_x; x <= max_x; ++x) {
                    if (silhouette_covers(
                            triangle,
                            Eigen::Vector2d(static_cast<double>(x) + 0.5,
                                            static_cast<double>(y) + 0.5))) {
                        mask[static_cast<std::size_t>(y * variant.width + x)] =
                            1;
                    }
                }
            }
        }
        variant.rows.resize(static_cast<std::size_t>(variant.height));
        for (int y = 0; y < variant.height; ++y) {
            int x = 0;
            while (x < variant.width) {
                while (x < variant.width &&
                       mask[static_cast<std::size_t>(y * variant.width + x)] ==
                           0) {
                    ++x;
                }
                if (x == variant.width) {
                    break;
                }
                const int first = x;
                while (x + 1 < variant.width &&
                       mask[static_cast<std::size_t>(
                           y * variant.width + x + 1)] != 0) {
                    ++x;
                }
                variant.rows[static_cast<std::size_t>(y)].push_back(
                    {first, x});
                variant.occupied_pixels +=
                    static_cast<std::uint64_t>(x - first + 1);
                ++x;
            }
        }
        if (variant.occupied_pixels == 0) {
            const int first_x = options.gutter_px;
            const int last_x = variant.width - options.gutter_px - 1;
            const int first_y = options.gutter_px;
            const int last_y = variant.height - options.gutter_px - 1;
            for (int y = first_y; y <= last_y; ++y) {
                variant.rows[static_cast<std::size_t>(y)].push_back(
                    {first_x, last_x});
                variant.occupied_pixels +=
                    static_cast<std::uint64_t>(last_x - first_x + 1);
            }
        }
        variants.push_back(std::move(variant));
    }
    if (variants.empty()) {
        throw std::runtime_error("Every rotated chart footprint exceeds the atlas");
    }
    (void)chart;
    return variants;
}

// Rasterize one explicitly supplied orthogonal chart transform.  TABI's OBB
// orientation/reflection decisions cannot be represented by the angle-only
// candidate generator above, so the independent CPU port uses this path and
// carries the chosen matrix all the way to the exported atlas UVs.
SilhouetteVariant build_silhouette_variant_for_transform(
    const PackingInput& input, const std::vector<std::size_t>& faces,
    const PackOptions& options, const Eigen::Matrix2d& transform,
    double angle) {
    std::vector<std::uint32_t> vertices;
    for (const std::size_t face : faces) {
        for (int corner = 0; corner < 3; ++corner) {
            vertices.push_back(
                input.indices[face * 3 + static_cast<std::size_t>(corner)]);
        }
    }
    std::sort(vertices.begin(), vertices.end());
    vertices.erase(std::unique(vertices.begin(), vertices.end()), vertices.end());
    if (vertices.empty()) {
        throw std::runtime_error("Cannot rasterize an empty packing chart");
    }

    SilhouetteVariant variant;
    variant.angle = angle;
    variant.rotation = transform;
    Eigen::Vector2d minimum = Eigen::Vector2d::Constant(
        std::numeric_limits<double>::infinity());
    Eigen::Vector2d maximum = Eigen::Vector2d::Constant(
        -std::numeric_limits<double>::infinity());
    for (const std::uint32_t vertex : vertices) {
        const Eigen::Vector2d transformed =
            options.texels_per_unit * transform *
            input.vertices[vertex].uv.cast<double>();
        minimum = minimum.cwiseMin(transformed);
        maximum = maximum.cwiseMax(transformed);
    }
    variant.transformed_minimum = minimum;
    const Eigen::Vector2d extent = maximum - minimum;
    variant.width = std::max(1, static_cast<int>(std::ceil(extent.x()))) +
                    2 * options.gutter_px;
    variant.height = std::max(1, static_cast<int>(std::ceil(extent.y()))) +
                     2 * options.gutter_px;
    if (variant.width > options.resolution ||
        variant.height > options.resolution) {
        throw std::runtime_error("TABI OBB chart footprint exceeds the atlas");
    }

    std::vector<std::uint8_t> mask(
        static_cast<std::size_t>(variant.width) * variant.height, 0);
    for (const std::size_t face : faces) {
        std::array<Eigen::Vector2d, 3> triangle{};
        for (int corner = 0; corner < 3; ++corner) {
            const std::uint32_t vertex =
                input.indices[face * 3 + static_cast<std::size_t>(corner)];
            triangle[static_cast<std::size_t>(corner)] =
                options.texels_per_unit * transform *
                    input.vertices[vertex].uv.cast<double>() -
                minimum + Eigen::Vector2d::Constant(options.gutter_px);
        }
        const double twice_area =
            silhouette_edge_function(triangle[0], triangle[1], triangle[2]);
        if (std::abs(twice_area) <= 1e-14) {
            continue;
        }
        if (twice_area < 0.0) {
            std::swap(triangle[1], triangle[2]);
        }
        Eigen::Vector2d triangle_min = triangle[0];
        Eigen::Vector2d triangle_max = triangle[0];
        for (int corner = 1; corner < 3; ++corner) {
            triangle_min = triangle_min.cwiseMin(
                triangle[static_cast<std::size_t>(corner)]);
            triangle_max = triangle_max.cwiseMax(
                triangle[static_cast<std::size_t>(corner)]);
        }
        const int min_x = std::max(
            0, static_cast<int>(std::ceil(triangle_min.x() - 0.5)));
        const int max_x = std::min(
            variant.width - 1,
            static_cast<int>(std::floor(triangle_max.x() - 0.5)));
        const int min_y = std::max(
            0, static_cast<int>(std::ceil(triangle_min.y() - 0.5)));
        const int max_y = std::min(
            variant.height - 1,
            static_cast<int>(std::floor(triangle_max.y() - 0.5)));
        for (int y = min_y; y <= max_y; ++y) {
            for (int x = min_x; x <= max_x; ++x) {
                if (silhouette_covers(
                        triangle,
                        Eigen::Vector2d(static_cast<double>(x) + 0.5,
                                        static_cast<double>(y) + 0.5))) {
                    mask[static_cast<std::size_t>(y * variant.width + x)] = 1;
                }
            }
        }
    }
    variant.rows.resize(static_cast<std::size_t>(variant.height));
    for (int y = 0; y < variant.height; ++y) {
        int x = 0;
        while (x < variant.width) {
            while (x < variant.width &&
                   mask[static_cast<std::size_t>(y * variant.width + x)] == 0) {
                ++x;
            }
            if (x == variant.width) {
                break;
            }
            const int first = x;
            while (x + 1 < variant.width &&
                   mask[static_cast<std::size_t>(y * variant.width + x + 1)] !=
                       0) {
                ++x;
            }
            variant.rows[static_cast<std::size_t>(y)].push_back({first, x});
            variant.occupied_pixels +=
                static_cast<std::uint64_t>(x - first + 1);
            ++x;
        }
    }
    if (variant.occupied_pixels == 0) {
        const int first_x = options.gutter_px;
        const int last_x = variant.width - options.gutter_px - 1;
        const int first_y = options.gutter_px;
        const int last_y = variant.height - options.gutter_px - 1;
        for (int y = first_y; y <= last_y; ++y) {
            variant.rows[static_cast<std::size_t>(y)].push_back(
                {first_x, last_x});
            variant.occupied_pixels +=
                static_cast<std::uint64_t>(last_x - first_x + 1);
        }
    }
    return variant;
}

bool bit_row_has_range(const std::vector<std::uint64_t>& row, int first,
                       int last) {
    if (first > last) {
        return false;
    }
    const int first_word = first / 64;
    const int last_word = last / 64;
    const std::uint64_t first_mask =
        ~std::uint64_t{0} << static_cast<unsigned>(first % 64);
    const unsigned last_bit = static_cast<unsigned>(last % 64);
    const std::uint64_t last_mask =
        last_bit == 63 ? ~std::uint64_t{0}
                       : (std::uint64_t{1} << (last_bit + 1)) - 1;
    if (first_word == last_word) {
        return (row[static_cast<std::size_t>(first_word)] & first_mask &
                last_mask) != 0;
    }
    if ((row[static_cast<std::size_t>(first_word)] & first_mask) != 0 ||
        (row[static_cast<std::size_t>(last_word)] & last_mask) != 0) {
        return true;
    }
    for (int word = first_word + 1; word < last_word; ++word) {
        if (row[static_cast<std::size_t>(word)] != 0) {
            return true;
        }
    }
    return false;
}

void bit_row_set_range(std::vector<std::uint64_t>& row, int first, int last) {
    if (first > last) {
        return;
    }
    const int first_word = first / 64;
    const int last_word = last / 64;
    const std::uint64_t first_mask =
        ~std::uint64_t{0} << static_cast<unsigned>(first % 64);
    const unsigned last_bit = static_cast<unsigned>(last % 64);
    const std::uint64_t last_mask =
        last_bit == 63 ? ~std::uint64_t{0}
                       : (std::uint64_t{1} << (last_bit + 1)) - 1;
    if (first_word == last_word) {
        row[static_cast<std::size_t>(first_word)] |= first_mask & last_mask;
        return;
    }
    row[static_cast<std::size_t>(first_word)] |= first_mask;
    for (int word = first_word + 1; word < last_word; ++word) {
        row[static_cast<std::size_t>(word)] = ~std::uint64_t{0};
    }
    row[static_cast<std::size_t>(last_word)] |= last_mask;
}

bool silhouette_fits(
    const SilhouetteVariant& variant, int x, int y,
    const std::vector<std::vector<std::uint64_t>>& blocked, int resolution) {
    if (x < 0 || y < 0 || x + variant.width > resolution ||
        y + variant.height > resolution) {
        return false;
    }
    for (int row = 0; row < variant.height; ++row) {
        const auto& blocked_row = blocked[static_cast<std::size_t>(y + row)];
        for (const SilhouetteRun& run :
             variant.rows[static_cast<std::size_t>(row)]) {
            if (bit_row_has_range(blocked_row, x + run.first,
                                  x + run.last)) {
                return false;
            }
        }
    }
    return true;
}

void add_silhouette_to_blocked(
    const SilhouetteVariant& variant, int x, int y, int gutter_px,
    std::vector<std::vector<std::uint64_t>>& blocked, int resolution) {
    for (int row = 0; row < variant.height; ++row) {
        for (const SilhouetteRun& run :
             variant.rows[static_cast<std::size_t>(row)]) {
            const int first_x = std::max(0, x + run.first - gutter_px);
            const int last_x =
                std::min(resolution - 1, x + run.last + gutter_px);
            const int first_y = std::max(0, y + row - gutter_px);
            const int last_y =
                std::min(resolution - 1, y + row + gutter_px);
            for (int target_y = first_y; target_y <= last_y; ++target_y) {
                bit_row_set_range(blocked[static_cast<std::size_t>(target_y)],
                                  first_x, last_x);
            }
        }
    }
}

std::vector<int> stepped_coordinates(int maximum, int step) {
    std::vector<int> values;
    if (maximum < 0) {
        return values;
    }
    for (int value = 0; value <= maximum; value += step) {
        values.push_back(value);
    }
    if (values.empty() || values.back() != maximum) {
        values.push_back(maximum);
    }
    return values;
}

PackResult pack_silhouette_order(
    const PackingInput& input,
    const std::vector<std::vector<std::size_t>>& chart_faces,
    const std::vector<std::vector<SilhouetteVariant>>& variants,
    const PackOptions& options, const std::vector<int>& order,
    bool minimize_allocated_area) {
    const int words = (options.resolution + 63) / 64;
    std::vector<std::vector<std::uint64_t>> blocked(
        static_cast<std::size_t>(options.resolution),
        std::vector<std::uint64_t>(static_cast<std::size_t>(words), 0));
    std::vector<SilhouettePlacement> placements(
        static_cast<std::size_t>(input.chart_count));
    std::vector<int> placed_charts;
    int used_width = 0;
    int used_height = 0;
    std::uint64_t remaining_scan_checks =
        input.chart_count > 128
            ? 20'000ULL
            : std::numeric_limits<std::uint64_t>::max();

    for (const int chart : order) {
        bool found = false;
        SilhouettePlacement selected;
        std::tuple<std::uint64_t, std::uint64_t, int, int, int, int, int>
            selected_score;
        const auto consider = [&](int variant_index, int x, int y) {
            const SilhouetteVariant& variant =
                variants[static_cast<std::size_t>(chart)]
                        [static_cast<std::size_t>(variant_index)];
            if (!silhouette_fits(variant, x, y, blocked,
                                 options.resolution)) {
                return;
            }
            const int new_width = std::max(used_width, x + variant.width);
            const int new_height = std::max(used_height, y + variant.height);
            const std::uint64_t allocated_area =
                static_cast<std::uint64_t>(new_width) * new_height;
            const std::uint64_t longest_side =
                static_cast<std::uint64_t>(
                    std::max(new_width, new_height));
            const auto score = std::make_tuple(
                minimize_allocated_area ? allocated_area : longest_side,
                minimize_allocated_area ? longest_side : allocated_area,
                new_width + new_height, y, x, variant_index, chart);
            if (!found || score < selected_score) {
                found = true;
                selected = {true, x, y, variant.width, variant.height,
                            variant_index};
                selected_score = score;
            }
        };

        // Small charts get a bounded raster scan over the already used area.
        // This is the step that allows insertion into concavities and holes.
        for (int variant_index = 0;
             variant_index < static_cast<int>(
                 variants[static_cast<std::size_t>(chart)].size());
             ++variant_index) {
            const SilhouetteVariant& variant =
                variants[static_cast<std::size_t>(chart)]
                        [static_cast<std::size_t>(variant_index)];
            const int longest = std::max(variant.width, variant.height);
            if (used_width == 0 || used_height == 0 || longest > 224) {
                continue;
            }
            const int max_x = std::min(options.resolution - variant.width,
                                       used_width - variant.width);
            const int max_y = std::min(options.resolution - variant.height,
                                       used_height - variant.height);
            const int step = longest <= 96 ? 2 : 4;
            bool interior_found = false;
            int coarse_x = 0;
            int coarse_y = 0;
            for (const int y : stepped_coordinates(max_y, step)) {
                for (const int x : stepped_coordinates(max_x, step)) {
                    if (remaining_scan_checks == 0) {
                        break;
                    }
                    --remaining_scan_checks;
                    if (silhouette_fits(variant, x, y, blocked,
                                        options.resolution)) {
                        interior_found = true;
                        coarse_x = x;
                        coarse_y = y;
                        break;
                    }
                }
                if (interior_found) {
                    break;
                }
                if (remaining_scan_checks == 0) {
                    break;
                }
            }
            if (interior_found) {
                const int first_y = std::max(0, coarse_y - step + 1);
                const int first_x = std::max(0, coarse_x - step + 1);
                for (int y = first_y; y <= coarse_y; ++y) {
                    for (int x = first_x; x <= coarse_x; ++x) {
                        consider(variant_index, x, y);
                    }
                }
            }
        }

        // Contact candidates cover the ordinary edge-to-edge packing case.
        std::vector<int> x_candidates{0};
        std::vector<int> y_candidates{0};
        for (const int placed_chart : placed_charts) {
            const SilhouettePlacement& placed =
                placements[static_cast<std::size_t>(placed_chart)];
            x_candidates.push_back(placed.x + placed.width);
            y_candidates.push_back(placed.y + placed.height);
            for (const SilhouetteVariant& variant :
                 variants[static_cast<std::size_t>(chart)]) {
                x_candidates.push_back(placed.x - variant.width);
                y_candidates.push_back(placed.y - variant.height);
            }
        }
        std::sort(x_candidates.begin(), x_candidates.end());
        x_candidates.erase(
            std::unique(x_candidates.begin(), x_candidates.end()),
            x_candidates.end());
        std::sort(y_candidates.begin(), y_candidates.end());
        y_candidates.erase(
            std::unique(y_candidates.begin(), y_candidates.end()),
            y_candidates.end());
        const std::uint64_t contact_product =
            static_cast<std::uint64_t>(x_candidates.size()) *
            y_candidates.size();
        for (int variant_index = 0;
             variant_index < static_cast<int>(
                 variants[static_cast<std::size_t>(chart)].size());
             ++variant_index) {
            if (input.chart_count <= 128 || contact_product <= 4096) {
                for (const int y : y_candidates) {
                    for (const int x : x_candidates) {
                        consider(variant_index, x, y);
                    }
                }
            } else {
                const SilhouetteVariant& variant =
                    variants[static_cast<std::size_t>(chart)]
                            [static_cast<std::size_t>(variant_index)];
                consider(variant_index, 0, 0);
                for (const int placed_chart : placed_charts) {
                    const SilhouettePlacement& placed =
                        placements[static_cast<std::size_t>(placed_chart)];
                    consider(variant_index, placed.x + placed.width,
                             placed.y);
                    consider(variant_index, placed.x,
                             placed.y + placed.height);
                    consider(variant_index, placed.x + placed.width, 0);
                    consider(variant_index, 0,
                             placed.y + placed.height);
                    consider(variant_index, placed.x - variant.width,
                             placed.y);
                    consider(variant_index, placed.x,
                             placed.y - variant.height);
                }
            }
        }

        // If contact positions miss a feasible irregular gap, use a coarse
        // full-atlas fallback and locally refine the first hit.
        if (!found) {
            for (int variant_index = 0;
                 variant_index < static_cast<int>(
                     variants[static_cast<std::size_t>(chart)].size());
                 ++variant_index) {
                const SilhouetteVariant& variant =
                    variants[static_cast<std::size_t>(chart)]
                            [static_cast<std::size_t>(variant_index)];
                constexpr int step = 8;
                bool coarse_found = false;
                int coarse_x = 0;
                int coarse_y = 0;
                for (const int y : stepped_coordinates(
                         options.resolution - variant.height, step)) {
                    for (const int x : stepped_coordinates(
                             options.resolution - variant.width, step)) {
                        if (remaining_scan_checks == 0) {
                            break;
                        }
                        --remaining_scan_checks;
                        if (silhouette_fits(variant, x, y, blocked,
                                            options.resolution)) {
                            coarse_found = true;
                            coarse_x = x;
                            coarse_y = y;
                            break;
                        }
                    }
                    if (coarse_found) {
                        break;
                    }
                    if (remaining_scan_checks == 0) {
                        break;
                    }
                }
                if (coarse_found) {
                    const int first_y = std::max(0, coarse_y - step + 1);
                    const int first_x = std::max(0, coarse_x - step + 1);
                    for (int y = first_y; y <= coarse_y; ++y) {
                        for (int x = first_x; x <= coarse_x; ++x) {
                            consider(variant_index, x, y);
                        }
                    }
                }
            }
        }

        if (!found) {
            PackResult failure;
            failure.texels_per_unit = options.texels_per_unit;
            failure.failure_reason =
                "raster silhouette layout could not place every chart";
            return failure;
        }
        placements[static_cast<std::size_t>(chart)] = selected;
        const SilhouetteVariant& selected_variant =
            variants[static_cast<std::size_t>(chart)]
                    [static_cast<std::size_t>(selected.variant)];
        add_silhouette_to_blocked(
            selected_variant, selected.x, selected.y, options.gutter_px,
            blocked, options.resolution);
        used_width = std::max(used_width, selected.x + selected.width);
        used_height = std::max(used_height, selected.y + selected.height);
        placed_charts.push_back(chart);
    }

    PackResult result;
    result.texels_per_unit = options.texels_per_unit;
    result.atlas_count = 1;
    result.width = used_width;
    result.height = used_height;
    result.scale_preserved = true;
    result.triangles.reserve(input.face_chart_ids.size());
    for (int chart = 0; chart < input.chart_count; ++chart) {
        const SilhouettePlacement& placement =
            placements[static_cast<std::size_t>(chart)];
        const SilhouetteVariant& variant =
            variants[static_cast<std::size_t>(chart)]
                    [static_cast<std::size_t>(placement.variant)];
        for (const std::size_t face :
             chart_faces[static_cast<std::size_t>(chart)]) {
            PackedTriangle triangle;
            triangle.triangle_id = static_cast<int>(face);
            triangle.source_face_id = input.face_source_ids[face];
            triangle.chart_id = chart;
            for (int corner = 0; corner < 3; ++corner) {
                const std::uint32_t vertex =
                    input.indices[face * 3 + static_cast<std::size_t>(corner)];
                triangle.vertices[static_cast<std::size_t>(corner)] =
                    options.texels_per_unit * variant.rotation *
                        input.vertices[vertex].uv.cast<double>() -
                    variant.transformed_minimum +
                    Eigen::Vector2d::Constant(options.gutter_px) +
                    Eigen::Vector2d(placement.x, placement.y);
            }
            result.triangles.push_back(triangle);
        }
    }
    result.validation = validate_raster(result.triangles, result.width,
                                        result.height, options.gutter_px);
    result.feasible = result.validation.valid;
    if (!result.feasible) {
        result.failure_reason =
            "raster silhouette layout failed independent validation";
    }
    return result;
}

PackResult pack_with_raster_silhouettes_multistart(
    const PackingInput& input, const PackOptions& options, int max_starts) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::vector<std::size_t>> chart_faces(
        static_cast<std::size_t>(input.chart_count));
    for (std::size_t face = 0; face < input.face_chart_ids.size(); ++face) {
        const int chart = static_cast<int>(input.face_chart_ids[face]);
        chart_faces.at(static_cast<std::size_t>(chart)).push_back(face);
    }
    std::vector<std::vector<SilhouetteVariant>> variants(
        static_cast<std::size_t>(input.chart_count));
    for (int chart = 0; chart < input.chart_count; ++chart) {
        variants[static_cast<std::size_t>(chart)] =
            build_silhouette_variants(
                input, chart, chart_faces[static_cast<std::size_t>(chart)],
                options);
    }

    std::vector<int> identity(static_cast<std::size_t>(input.chart_count));
    std::iota(identity.begin(), identity.end(), 0);
    std::vector<std::vector<int>> orders;
    const auto add_order = [&](const auto& score) {
        std::vector<int> order = identity;
        std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
            return std::make_pair(-score(left), left) <
                   std::make_pair(-score(right), right);
        });
        if (std::find(orders.begin(), orders.end(), order) == orders.end()) {
            orders.push_back(std::move(order));
        }
    };
    const auto first_variant = [&](int chart) -> const SilhouetteVariant& {
        return variants[static_cast<std::size_t>(chart)].front();
    };
    add_order([&](int chart) {
        return static_cast<double>(first_variant(chart).occupied_pixels);
    });
    add_order([&](int chart) {
        const SilhouetteVariant& variant = first_variant(chart);
        return static_cast<double>(variant.width) * variant.height;
    });
    add_order([&](int chart) {
        const SilhouetteVariant& variant = first_variant(chart);
        return static_cast<double>(std::max(variant.width, variant.height));
    });
    if (std::find(orders.begin(), orders.end(), identity) == orders.end()) {
        orders.push_back(identity);
    }

    // Preserve the original first four starts above, then add deterministic
    // orders aimed at awkward silhouettes. Large wasted bounding-box regions
    // are placed early so later small charts can use their concavities; the
    // axis orders expose different 0/90-degree frontier growth patterns.
    add_order([&](int chart) {
        const SilhouetteVariant& variant = first_variant(chart);
        return static_cast<double>(variant.width) * variant.height -
               static_cast<double>(variant.occupied_pixels);
    });
    add_order([&](int chart) {
        const SilhouetteVariant& variant = first_variant(chart);
        return static_cast<double>(variant.width + variant.height);
    });
    add_order([&](int chart) {
        return static_cast<double>(first_variant(chart).height);
    });
    add_order([&](int chart) {
        return static_cast<double>(first_variant(chart).width);
    });

    PackResult best;
    PackResult first_failure;
    bool have_failure = false;
    const int starts = std::min(
        std::max(1, max_starts), static_cast<int>(orders.size()));
    for (int attempt = 0; attempt < starts; ++attempt) {
        // Balanced growth is retained for square-atlas feasibility.  The
        // area-first variant directly follows the fixed-quality W*H objective
        // and can choose a longer but substantially smaller rectangle.
        for (const bool minimize_allocated_area : {false, true}) {
            PackResult candidate = pack_silhouette_order(
                input, chart_faces, variants, options,
                orders[static_cast<std::size_t>(attempt)],
                minimize_allocated_area);
            if (!candidate.feasible) {
                if (!have_failure) {
                    first_failure = candidate;
                    have_failure = true;
                }
                continue;
            }
            const auto score = [](const PackResult& packed) {
                // At a fixed certified scale every candidate contains the same
                // chart texels. Minimize atlas bounding area first so adding
                // strategies cannot retain a visually balanced but larger
                // texture rectangle.
                return std::tuple<std::uint64_t, int, int, int>(
                    static_cast<std::uint64_t>(packed.width) * packed.height,
                    std::max(packed.width, packed.height), packed.width,
                    packed.height);
            };
            if (!best.feasible || score(candidate) < score(best)) {
                best = std::move(candidate);
            }
        }
    }
    if (!best.feasible) {
        best = std::move(first_failure);
    }
    best.packer_time_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start)
                              .count();
    return best;
}

// Chameleon is an independent deterministic CPU reconstruction. FastAtlas is
// a CPU port checked against the authors' official supplemental packing
// shaders. The TABI path is intentionally named an inspired proxy: the public
// release does not contain the balanced-knee host/shader implementation needed
// for a faithful TABI baseline.
enum class PaperReferenceKind { Chameleon, FastAtlas, TabiCpu, TabiProxy };

PackResult make_reference_pack_result(
    const PackingInput& input,
    const std::vector<std::vector<std::size_t>>& chart_faces,
    const std::vector<std::vector<SilhouetteVariant>>& variants,
    const PackOptions& options,
    const std::vector<SilhouettePlacement>& placements, int used_width,
    int used_height, const char* failure_prefix) {
    PackResult result;
    result.texels_per_unit = options.texels_per_unit;
    result.atlas_count = 1;
    result.width = used_width;
    result.height = used_height;
    result.scale_preserved = true;
    result.triangles.reserve(input.face_chart_ids.size());
    for (int chart = 0; chart < input.chart_count; ++chart) {
        const SilhouettePlacement& placement =
            placements[static_cast<std::size_t>(chart)];
        if (!placement.placed) {
            result.failure_reason =
                std::string(failure_prefix) + " did not place every chart";
            return result;
        }
        const SilhouetteVariant& variant =
            variants[static_cast<std::size_t>(chart)]
                    [static_cast<std::size_t>(placement.variant)];
        for (const std::size_t face :
             chart_faces[static_cast<std::size_t>(chart)]) {
            PackedTriangle triangle;
            triangle.triangle_id = static_cast<int>(face);
            triangle.source_face_id = input.face_source_ids[face];
            triangle.chart_id = chart;
            for (int corner = 0; corner < 3; ++corner) {
                const std::uint32_t vertex =
                    input.indices[face * 3 + static_cast<std::size_t>(corner)];
                triangle.vertices[static_cast<std::size_t>(corner)] =
                    options.texels_per_unit * variant.rotation *
                        input.vertices[vertex].uv.cast<double>() -
                    variant.transformed_minimum +
                    Eigen::Vector2d::Constant(options.gutter_px) +
                    Eigen::Vector2d(placement.x, placement.y);
            }
            result.triangles.push_back(triangle);
        }
    }
    result.validation = validate_raster(result.triangles, result.width,
                                        result.height, options.gutter_px);
    result.feasible = result.validation.valid;
    if (!result.feasible) {
        result.failure_reason = std::string(failure_prefix) +
                                " failed independent raster validation";
    }
    return result;
}

int select_portrait_aabb_variant(
    const std::vector<SilhouetteVariant>& variants) {
    int selected = 0;
    auto score = [&](int index) {
        const SilhouetteVariant& variant =
            variants[static_cast<std::size_t>(index)];
        return std::tuple<int, int, int, int>(
            variant.height < variant.width ? 1 : 0, variant.width,
            -variant.height, index);
    };
    for (int index = 1; index < static_cast<int>(variants.size()); ++index) {
        if (score(index) < score(selected)) {
            selected = index;
        }
    }
    return selected;
}

PackResult pack_fold_frontline_reference(
    const PackingInput& input,
    const std::vector<std::vector<std::size_t>>& chart_faces,
    const std::vector<std::vector<SilhouetteVariant>>& variants,
    const PackOptions& options, PaperReferenceKind kind) {
    std::vector<int> selected_variant(
        static_cast<std::size_t>(input.chart_count));
    std::vector<int> order(static_cast<std::size_t>(input.chart_count));
    std::iota(order.begin(), order.end(), 0);
    for (int chart = 0; chart < input.chart_count; ++chart) {
        selected_variant[static_cast<std::size_t>(chart)] =
            select_portrait_aabb_variant(
                variants[static_cast<std::size_t>(chart)]);
    }
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        const SilhouetteVariant& left_variant =
            variants[static_cast<std::size_t>(left)]
                    [static_cast<std::size_t>(
                        selected_variant[static_cast<std::size_t>(left)])];
        const SilhouetteVariant& right_variant =
            variants[static_cast<std::size_t>(right)]
                    [static_cast<std::size_t>(
                        selected_variant[static_cast<std::size_t>(right)])];
        return std::tuple<int, int, int>(-left_variant.height,
                                         -left_variant.width, left) <
               std::tuple<int, int, int>(-right_variant.height,
                                         -right_variant.width, right);
    });

    // Both methods fold the height-sorted prefix into rows.  Chameleon
    // alternates row direction; the FastAtlas shader batches that operation
    // and uses its published two-from-right/one-from-left direction pattern.
    std::vector<std::vector<int>> rows(1);
    int row_width = 0;
    for (const int chart : order) {
        const SilhouetteVariant& variant =
            variants[static_cast<std::size_t>(chart)]
                    [static_cast<std::size_t>(
                        selected_variant[static_cast<std::size_t>(chart)])];
        if (variant.width > options.resolution) {
            PackResult failure;
            failure.texels_per_unit = options.texels_per_unit;
            failure.failure_reason = "reference fold contains an oversized chart";
            return failure;
        }
        if (!rows.back().empty() &&
            row_width + variant.width > options.resolution) {
            rows.emplace_back();
            row_width = 0;
        }
        rows.back().push_back(chart);
        row_width += variant.width;
    }

    std::vector<int> frontline(static_cast<std::size_t>(options.resolution),
                               0);
    std::vector<SilhouettePlacement> placements(
        static_cast<std::size_t>(input.chart_count));
    int used_width = 0;
    int used_height = 0;
    for (int row_index = 0; row_index < static_cast<int>(rows.size());
         ++row_index) {
        const bool right_to_left =
            kind == PaperReferenceKind::FastAtlas
                ? (row_index % 3 != 2)
                : (row_index % 2 == 1);
        int cursor = right_to_left ? options.resolution : 0;
        for (const int chart : rows[static_cast<std::size_t>(row_index)]) {
            const int variant_index =
                selected_variant[static_cast<std::size_t>(chart)];
            const SilhouetteVariant& variant =
                variants[static_cast<std::size_t>(chart)]
                        [static_cast<std::size_t>(variant_index)];
            const int x = right_to_left ? cursor - variant.width : cursor;
            cursor += right_to_left ? -variant.width : variant.width;
            int y = 0;
            for (int column = x; column < x + variant.width; ++column) {
                y = std::max(y, frontline[static_cast<std::size_t>(column)]);
            }
            if (y + variant.height > options.resolution) {
                PackResult failure;
                failure.texels_per_unit = options.texels_per_unit;
                failure.failure_reason =
                    "reference frontline exceeded the atlas height";
                return failure;
            }
            placements[static_cast<std::size_t>(chart)] = {
                true, x, y, variant.width, variant.height, variant_index};
            for (int column = x; column < x + variant.width; ++column) {
                frontline[static_cast<std::size_t>(column)] =
                    y + variant.height;
            }
            used_width = std::max(used_width, x + variant.width);
            used_height = std::max(used_height, y + variant.height);
        }
    }
    return make_reference_pack_result(
        input, chart_faces, variants, options, placements, used_width,
        used_height,
        kind == PaperReferenceKind::Chameleon ? "Chameleon reference"
                                               : "FastAtlas reference");
}

PackResult pack_fastatlas_official_shader_port(
    const PackingInput& input,
    const std::vector<std::vector<std::size_t>>& chart_faces,
    const std::vector<std::vector<SilhouetteVariant>>& candidate_variants,
    const PackOptions& options) {
    std::vector<int> selected_variant(
        static_cast<std::size_t>(input.chart_count));
    std::vector<int> order(static_cast<std::size_t>(input.chart_count));
    std::iota(order.begin(), order.end(), 0);
    for (int chart = 0; chart < input.chart_count; ++chart) {
        selected_variant[static_cast<std::size_t>(chart)] =
            select_portrait_aabb_variant(
                candidate_variants[static_cast<std::size_t>(chart)]);
    }
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        const SilhouetteVariant& a =
            candidate_variants[static_cast<std::size_t>(left)]
                              [static_cast<std::size_t>(selected_variant[
                                  static_cast<std::size_t>(left)])];
        const SilhouetteVariant& b =
            candidate_variants[static_cast<std::size_t>(right)]
                              [static_cast<std::size_t>(selected_variant[
                                  static_cast<std::size_t>(right)])];
        return std::tuple<int, int, int>(-a.height, -a.width, left) <
               std::tuple<int, int, int>(-b.height, -b.width, right);
    });

    std::vector<FastAtlasShaderBox> boxes;
    boxes.reserve(order.size());
    for (const int chart : order) {
        const SilhouetteVariant& variant =
            candidate_variants[static_cast<std::size_t>(chart)]
                              [static_cast<std::size_t>(selected_variant[
                                  static_cast<std::size_t>(chart)])];
        boxes.push_back({chart, variant.width, variant.height});
    }

    FastAtlasShaderFoldPlan plan;
    try {
        plan = plan_fastatlas_shader_fold(
            boxes, options.resolution, options.gutter_px);
    } catch (const std::invalid_argument& error) {
        PackResult failure;
        failure.texels_per_unit = options.texels_per_unit;
        failure.failure_reason =
            std::string("FastAtlas official-shader fold failed: ") +
            error.what();
        return failure;
    }
    if (!(plan.overfill_scale_factor > 0.0)) {
        PackResult failure;
        failure.texels_per_unit = options.texels_per_unit;
        failure.failure_reason =
            "FastAtlas official-shader overfill correction reached zero";
        return failure;
    }

    PackOptions effective_options = options;
    effective_options.texels_per_unit *= plan.overfill_scale_factor;
    std::vector<std::vector<SilhouetteVariant>> effective_variants;
    bool rows_fit = false;
    for (int correction_iteration = 0; correction_iteration < 4;
         ++correction_iteration) {
        effective_variants.assign(
            static_cast<std::size_t>(input.chart_count), {});
        for (int chart = 0; chart < input.chart_count; ++chart) {
            effective_variants[static_cast<std::size_t>(chart)] =
                build_silhouette_variants(
                    input, chart,
                    chart_faces[static_cast<std::size_t>(chart)],
                    effective_options);
            selected_variant[static_cast<std::size_t>(chart)] =
                select_portrait_aabb_variant(
                    effective_variants[static_cast<std::size_t>(chart)]);
        }

        double correction = 1.0;
        for (const std::vector<int>& row : plan.rows) {
            long long padded_width = 0;
            long long content_width = 0;
            for (const int chart : row) {
                const SilhouetteVariant& variant =
                    effective_variants[static_cast<std::size_t>(chart)]
                                      [static_cast<std::size_t>(selected_variant[
                                          static_cast<std::size_t>(chart)])];
                padded_width += variant.width;
                content_width += std::max(
                    1, variant.width - 2 * effective_options.gutter_px);
            }
            if (padded_width > effective_options.resolution) {
                const long long allowance =
                    static_cast<long long>(effective_options.resolution) -
                    2LL * effective_options.gutter_px *
                        static_cast<long long>(row.size());
                if (allowance <= 0) {
                    correction = 0.0;
                    break;
                }
                correction = std::min(
                    correction,
                    static_cast<double>(allowance) /
                        static_cast<double>(content_width));
            }
        }
        if (correction >= 1.0) {
            rows_fit = true;
            break;
        }
        if (!(correction > 0.0)) {
            break;
        }
        // Move just inside the rounded pixel limit. This mirrors the shader's
        // ceil-based correction while ensuring the certified CPU output fits.
        effective_options.texels_per_unit *= correction * (1.0 - 1e-9);
    }
    if (!rows_fit) {
        PackResult failure;
        failure.texels_per_unit = effective_options.texels_per_unit;
        failure.failure_reason =
            "FastAtlas official-shader rows remain overfilled after rounding";
        return failure;
    }

    std::vector<int> frontline(
        static_cast<std::size_t>(effective_options.resolution), 0);
    std::vector<SilhouettePlacement> placements(
        static_cast<std::size_t>(input.chart_count));
    int used_width = 0;
    int used_height = 0;
    for (int row_index = 0;
         row_index < static_cast<int>(plan.rows.size()); ++row_index) {
        const bool right_to_left =
            fastatlas_shader_row_is_right_to_left(row_index);
        int cursor = right_to_left ? effective_options.resolution : 0;
        for (const int chart : plan.rows[static_cast<std::size_t>(row_index)]) {
            const int variant_index =
                selected_variant[static_cast<std::size_t>(chart)];
            const SilhouetteVariant& variant =
                effective_variants[static_cast<std::size_t>(chart)]
                                  [static_cast<std::size_t>(variant_index)];
            const int x = right_to_left ? cursor - variant.width : cursor;
            cursor += right_to_left ? -variant.width : variant.width;
            if (x < 0 || x + variant.width > effective_options.resolution) {
                PackResult failure;
                failure.texels_per_unit =
                    effective_options.texels_per_unit;
                failure.failure_reason =
                    "FastAtlas official-shader row exceeded atlas width";
                return failure;
            }
            int y = 0;
            for (int column = x; column < x + variant.width; ++column) {
                y = std::max(y, frontline[static_cast<std::size_t>(column)]);
            }
            if (y + variant.height > effective_options.resolution) {
                PackResult failure;
                failure.texels_per_unit =
                    effective_options.texels_per_unit;
                failure.failure_reason =
                    "FastAtlas official-shader frontline exceeded atlas height";
                return failure;
            }
            placements[static_cast<std::size_t>(chart)] = {
                true, x, y, variant.width, variant.height, variant_index};
            for (int column = x; column < x + variant.width; ++column) {
                frontline[static_cast<std::size_t>(column)] =
                    y + variant.height;
            }
            used_width = std::max(used_width, x + variant.width);
            used_height = std::max(used_height, y + variant.height);
        }
    }
    return make_reference_pack_result(
        input, chart_faces, effective_variants, effective_options,
        placements, used_width, used_height,
        "FastAtlas official-shader CPU port");
}

SilhouetteVariant make_local_aabb_proxy(const SilhouetteVariant& source,
                                        int slice_count) {
    const int width = source.width;
    const int height = source.height;
    std::vector<std::uint8_t> occupied(
        static_cast<std::size_t>(width) * height, 0);
    for (int y = 0; y < height; ++y) {
        for (const SilhouetteRun& run :
             source.rows[static_cast<std::size_t>(y)]) {
            for (int x = run.first; x <= run.last; ++x) {
                occupied[static_cast<std::size_t>(y * width + x)] = 1;
            }
        }
    }
    const int x_slice_width = std::max(1, (width + slice_count - 1) /
                                              slice_count);
    const int y_slice_height = std::max(1, (height + slice_count - 1) /
                                               slice_count);
    const int x_slices = (width + x_slice_width - 1) / x_slice_width;
    const int y_slices = (height + y_slice_height - 1) / y_slice_height;
    std::vector<int> vertical_min(static_cast<std::size_t>(x_slices), height);
    std::vector<int> vertical_max(static_cast<std::size_t>(x_slices), -1);
    std::vector<int> horizontal_min(static_cast<std::size_t>(y_slices), width);
    std::vector<int> horizontal_max(static_cast<std::size_t>(y_slices), -1);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (occupied[static_cast<std::size_t>(y * width + x)] == 0) {
                continue;
            }
            const int x_slice = x / x_slice_width;
            const int y_slice = y / y_slice_height;
            vertical_min[static_cast<std::size_t>(x_slice)] =
                std::min(vertical_min[static_cast<std::size_t>(x_slice)], y);
            vertical_max[static_cast<std::size_t>(x_slice)] =
                std::max(vertical_max[static_cast<std::size_t>(x_slice)], y);
            horizontal_min[static_cast<std::size_t>(y_slice)] =
                std::min(horizontal_min[static_cast<std::size_t>(y_slice)], x);
            horizontal_max[static_cast<std::size_t>(y_slice)] =
                std::max(horizontal_max[static_cast<std::size_t>(y_slice)], x);
        }
    }

    SilhouetteVariant proxy = source;
    proxy.rows.assign(static_cast<std::size_t>(height), {});
    proxy.occupied_pixels = 0;
    for (int y = 0; y < height; ++y) {
        const int y_slice = y / y_slice_height;
        int x = 0;
        while (x < width) {
            const auto covered = [&](int candidate_x) {
                const int x_slice = candidate_x / x_slice_width;
                return vertical_min[static_cast<std::size_t>(x_slice)] <= y &&
                       y <= vertical_max[static_cast<std::size_t>(x_slice)] &&
                       horizontal_min[static_cast<std::size_t>(y_slice)] <=
                           candidate_x &&
                       candidate_x <=
                           horizontal_max[static_cast<std::size_t>(y_slice)];
            };
            while (x < width && !covered(x)) {
                ++x;
            }
            if (x == width) {
                break;
            }
            const int first = x;
            while (x + 1 < width && covered(x + 1)) {
                ++x;
            }
            proxy.rows[static_cast<std::size_t>(y)].push_back({first, x});
            proxy.occupied_pixels +=
                static_cast<std::uint64_t>(x - first + 1);
            ++x;
        }
    }
    return proxy;
}

SilhouetteVariant dilate_silhouette(const SilhouetteVariant& source,
                                    int radius) {
    if (radius <= 0) {
        return source;
    }
    std::vector<std::uint8_t> mask(
        static_cast<std::size_t>(source.width) * source.height, 0);
    for (int y = 0; y < source.height; ++y) {
        for (const SilhouetteRun& run :
             source.rows[static_cast<std::size_t>(y)]) {
            for (int yy = std::max(0, y - radius);
                 yy <= std::min(source.height - 1, y + radius); ++yy) {
                const int first = std::max(0, run.first - radius);
                const int last = std::min(source.width - 1, run.last + radius);
                for (int x = first; x <= last; ++x) {
                    mask[static_cast<std::size_t>(yy * source.width + x)] = 1;
                }
            }
        }
    }
    SilhouetteVariant result = source;
    result.rows.assign(static_cast<std::size_t>(source.height), {});
    result.occupied_pixels = 0;
    for (int y = 0; y < source.height; ++y) {
        int x = 0;
        while (x < source.width) {
            while (x < source.width &&
                   mask[static_cast<std::size_t>(y * source.width + x)] == 0) {
                ++x;
            }
            if (x == source.width) {
                break;
            }
            const int first = x;
            while (x + 1 < source.width &&
                   mask[static_cast<std::size_t>(y * source.width + x + 1)] !=
                       0) {
                ++x;
            }
            result.rows[static_cast<std::size_t>(y)].push_back({first, x});
            result.occupied_pixels +=
                static_cast<std::uint64_t>(x - first + 1);
            ++x;
        }
    }
    return result;
}

SilhouetteVariant make_full_aabb_proxy(const SilhouetteVariant& source) {
    SilhouetteVariant result = source;
    result.rows.assign(static_cast<std::size_t>(source.height), {});
    result.occupied_pixels =
        static_cast<std::uint64_t>(source.width) * source.height;
    for (int y = 0; y < source.height; ++y) {
        result.rows[static_cast<std::size_t>(y)].push_back(
            {0, source.width - 1});
    }
    return result;
}

bool silhouettes_overlap(const SilhouetteVariant& left, int left_x,
                         int left_y, const SilhouetteVariant& right,
                         int right_x, int right_y) {
    const int first_y = std::max(left_y, right_y);
    const int last_y = std::min(left_y + left.height,
                                right_y + right.height) - 1;
    if (first_y > last_y) {
        return false;
    }
    for (int y = first_y; y <= last_y; ++y) {
        const auto& left_runs =
            left.rows[static_cast<std::size_t>(y - left_y)];
        const auto& right_runs =
            right.rows[static_cast<std::size_t>(y - right_y)];
        for (const SilhouetteRun& a : left_runs) {
            for (const SilhouetteRun& b : right_runs) {
                if (std::max(left_x + a.first, right_x + b.first) <=
                    std::min(left_x + a.last, right_x + b.last)) {
                    return true;
                }
            }
        }
    }
    return false;
}

int proxy_horizontal_compaction(const SilhouetteVariant& left,
                                const SilhouetteVariant& right) {
    const int limit = std::min(left.width, right.width);
    int compacting_distance = 0;
    for (int distance = 1; distance <= limit; ++distance) {
        if (silhouettes_overlap(left, 0, 0, right,
                                left.width - distance, 0)) {
            break;
        }
        compacting_distance = distance;
    }
    return compacting_distance;
}

std::vector<int> silhouette_top_edge(const SilhouetteVariant& proxy) {
    std::vector<int> top(static_cast<std::size_t>(proxy.width), proxy.height);
    for (int y = 0; y < proxy.height; ++y) {
        for (const SilhouetteRun& run :
             proxy.rows[static_cast<std::size_t>(y)]) {
            for (int x = run.first; x <= run.last; ++x) {
                top[static_cast<std::size_t>(x)] =
                    std::min(top[static_cast<std::size_t>(x)], y);
            }
        }
    }
    return top;
}

std::vector<int> silhouette_bottom_edge(const SilhouetteVariant& proxy) {
    std::vector<int> bottom(static_cast<std::size_t>(proxy.width), -1);
    for (int y = 0; y < proxy.height; ++y) {
        for (const SilhouetteRun& run :
             proxy.rows[static_cast<std::size_t>(y)]) {
            for (int x = run.first; x <= run.last; ++x) {
                bottom[static_cast<std::size_t>(x)] =
                    std::max(bottom[static_cast<std::size_t>(x)], y);
            }
        }
    }
    return bottom;
}

struct TabiCpuChart {
    int chart = -1;
    SilhouetteVariant exact;
    SilhouetteVariant local_aabb;
    SilhouetteVariant obb;
    std::vector<int> top;
    std::vector<int> bottom;
};

TabiCpuChart build_tabi_cpu_chart(
    const PackingInput& input, int chart,
    const std::vector<std::size_t>& faces, const PackOptions& options) {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kHalfPi = 0.5 * kPi;
    std::vector<double> angles{0.0};
    if (options.allow_free_rotation) {
        angles.clear();
        // TABI samples eight OBB orientations in [0, 7*pi/16].
        for (int sample = 0; sample < 8; ++sample) {
            angles.push_back(static_cast<double>(sample) * kPi / 16.0);
        }
    } else if (options.allow_quarter_turn_rotation) {
        angles.push_back(kHalfPi);
    }

    SilhouetteVariant selected;
    bool found = false;
    std::tuple<std::uint64_t, int, int> best_score;
    double selected_angle = 0.0;
    for (const double angle : angles) {
        Eigen::Matrix2d rotation;
        rotation << std::cos(angle), -std::sin(angle), std::sin(angle),
            std::cos(angle);
        try {
            SilhouetteVariant candidate = build_silhouette_variant_for_transform(
                input, faces, options, rotation, angle);
            const auto score = std::make_tuple(
                static_cast<std::uint64_t>(candidate.width) * candidate.height,
                candidate.width, candidate.height);
            if (!found || score < best_score) {
                selected = std::move(candidate);
                selected_angle = angle;
                best_score = score;
                found = true;
            }
        } catch (const std::runtime_error&) {
            // Other OBB samples may still fit.
        }
    }
    if (!found) {
        throw std::runtime_error("Every TABI OBB sample exceeds the atlas");
    }

    // The paper begins with portrait AABBs.  A quarter turn after the OBB
    // choice preserves that OBB's area while enforcing the same ordering.
    if (selected.width > selected.height &&
        options.allow_quarter_turn_rotation) {
        selected_angle += kHalfPi;
        Eigen::Matrix2d rotation;
        rotation << std::cos(selected_angle), -std::sin(selected_angle),
            std::sin(selected_angle), std::cos(selected_angle);
        selected = build_silhouette_variant_for_transform(
            input, faces, options, rotation, selected_angle);
    }

    const auto empty_area = [](const SilhouetteVariant& variant, int x0,
                               int x1, int y0, int y1) {
        std::uint64_t occupied = 0;
        for (int y = y0; y < y1; ++y) {
            for (const SilhouetteRun& run :
                 variant.rows[static_cast<std::size_t>(y)]) {
                const int first = std::max(x0, run.first);
                const int last = std::min(x1 - 1, run.last);
                if (first <= last) {
                    occupied += static_cast<std::uint64_t>(last - first + 1);
                }
            }
        }
        return static_cast<std::uint64_t>(std::max(0, x1 - x0)) *
                   std::max(0, y1 - y0) -
               occupied;
    };
    const int mid_x = selected.width / 2;
    const int mid_y = selected.height / 2;
    const std::uint64_t top_empty =
        empty_area(selected, 0, selected.width, 0, mid_y);
    const std::uint64_t bottom_empty =
        empty_area(selected, 0, selected.width, mid_y, selected.height);
    const std::uint64_t left_empty =
        empty_area(selected, 0, mid_x, 0, selected.height);
    const std::uint64_t right_empty =
        empty_area(selected, mid_x, selected.width, 0, selected.height);
    const std::uint64_t bottom_left_empty =
        empty_area(selected, 0, mid_x, mid_y, selected.height);
    const std::uint64_t bottom_right_empty =
        empty_area(selected, mid_x, selected.width, mid_y, selected.height);
    const double area = static_cast<double>(selected.width) * selected.height;
    const bool reflect_y = top_empty > bottom_empty;
    const bool reflect_x =
        static_cast<double>(left_empty) >
            static_cast<double>(right_empty) + 0.1 * area ||
        (std::abs(static_cast<double>(left_empty) - right_empty) <=
             0.1 * area &&
         bottom_left_empty > bottom_right_empty);
    if (reflect_x || reflect_y) {
        Eigen::Matrix2d rotation;
        rotation << std::cos(selected_angle), -std::sin(selected_angle),
            std::sin(selected_angle), std::cos(selected_angle);
        Eigen::Matrix2d reflection = Eigen::Matrix2d::Identity();
        reflection(0, 0) = reflect_x ? -1.0 : 1.0;
        reflection(1, 1) = reflect_y ? -1.0 : 1.0;
        selected = build_silhouette_variant_for_transform(
            input, faces, options, reflection * rotation, selected_angle);
    }

    TabiCpuChart result;
    result.chart = chart;
    result.exact = std::move(selected);
    const SilhouetteVariant padded =
        dilate_silhouette(result.exact, options.gutter_px);
    // Ten intervals per axis are the full-quality TABI proxy setting.
    result.local_aabb = make_local_aabb_proxy(padded, 10);
    // The selected eight-sample OBB is axis-aligned in this chart frame.
    result.obb = make_full_aabb_proxy(padded);
    // Local AABB edges are tighter than the aligned OBB edges; use them for
    // vertical pushing, while both proxies participate in horizontal tests.
    result.top = silhouette_top_edge(result.local_aabb);
    result.bottom = silhouette_bottom_edge(result.local_aabb);
    return result;
}

int tabi_compacting_distance(const TabiCpuChart& left,
                             const TabiCpuChart& right) {
    return std::max(
        proxy_horizontal_compaction(left.local_aabb, right.local_aabb),
        proxy_horizontal_compaction(left.obb, right.obb));
}

bool tabi_cannot_move_above(const TabiCpuChart& moving,
                            const TabiCpuChart& fixed, int moving_x,
                            int fixed_x) {
    const int limit = std::max(moving.exact.height, fixed.exact.height);
    for (int delta = 1; delta < limit; ++delta) {
        if (silhouettes_overlap(moving.local_aabb, moving_x, -delta,
                                fixed.local_aabb, fixed_x, 0)) {
            return true;
        }
    }
    return false;
}

struct TabiKnee {
    bool valid = false;
    int left = 0;
    int right = 0;
};

struct TabiRowCandidate {
    bool valid = false;
    bool uses_knee = false;
    bool right_to_left = false;
    bool horizontal_compaction = false;
    int end = -1;
    int region_left = 0;
    int region_right = 0;
    std::vector<int> charts;
    std::vector<int> x;
    std::vector<int> y;
    std::vector<int> frontline;
};

TabiRowCandidate evaluate_tabi_row(
    const std::vector<TabiCpuChart>& charts, const std::vector<int>& order,
    int start, int region_left, int region_right, bool right_to_left,
    bool horizontal_compaction, bool uses_knee,
    const std::vector<int>& input_frontline, int resolution) {
    TabiRowCandidate candidate;
    candidate.uses_knee = uses_knee;
    candidate.right_to_left = right_to_left;
    candidate.horizontal_compaction = horizontal_compaction;
    candidate.region_left = region_left;
    candidate.region_right = region_right;
    int cursor = right_to_left ? region_right : region_left;
    int previous = -1;
    for (int order_index = start;
         order_index < static_cast<int>(order.size()); ++order_index) {
        const int chart_index = order[static_cast<std::size_t>(order_index)];
        const TabiCpuChart& chart =
            charts[static_cast<std::size_t>(chart_index)];
        int x = 0;
        if (!right_to_left) {
            x = cursor;
            if (previous >= 0 && horizontal_compaction) {
                x -= tabi_compacting_distance(
                    charts[static_cast<std::size_t>(previous)], chart);
            }
            if (x + chart.exact.width > region_right) {
                break;
            }
            cursor = x + chart.exact.width;
        } else {
            x = cursor - chart.exact.width;
            if (previous >= 0 && horizontal_compaction) {
                x += tabi_compacting_distance(
                    chart, charts[static_cast<std::size_t>(previous)]);
            }
            if (x < region_left) {
                break;
            }
            cursor = x;
        }
        candidate.charts.push_back(chart_index);
        candidate.x.push_back(x);
        candidate.y.push_back(0);
        candidate.end = order_index;
        previous = chart_index;
    }
    if (candidate.charts.empty()) {
        return candidate;
    }

    for (std::size_t index = 0; index < candidate.charts.size(); ++index) {
        const TabiCpuChart& chart = charts[static_cast<std::size_t>(
            candidate.charts[index])];
        int y = 0;
        for (int column = 0; column < chart.exact.width; ++column) {
            const int top = chart.top[static_cast<std::size_t>(column)];
            if (top >= chart.exact.height) {
                continue;
            }
            y = std::max(y,
                         input_frontline[static_cast<std::size_t>(
                             candidate.x[index] + column)] -
                             top);
        }
        candidate.y[index] = y;
    }

    // Algorithm 1: correct interlocking neighbors whose independent vertical
    // pushes would cross.  The final overlap check also protects against the
    // finite proxy discretization used by this sequential port.
    bool changed = true;
    for (int iteration = 0;
         changed && iteration < static_cast<int>(candidate.charts.size()) + 2;
         ++iteration) {
        changed = false;
        std::vector<std::size_t> physical(candidate.charts.size());
        std::iota(physical.begin(), physical.end(), std::size_t{0});
        std::sort(physical.begin(), physical.end(), [&](std::size_t a,
                                                        std::size_t b) {
            return candidate.x[a] < candidate.x[b];
        });
        for (std::size_t pair = 1; pair < physical.size(); ++pair) {
            const std::size_t li = physical[pair - 1];
            const std::size_t ri = physical[pair];
            const TabiCpuChart& left = charts[static_cast<std::size_t>(
                candidate.charts[li])];
            const TabiCpuChart& right = charts[static_cast<std::size_t>(
                candidate.charts[ri])];
            const bool left_cannot = tabi_cannot_move_above(
                left, right, candidate.x[li], candidate.x[ri]);
            const bool right_cannot = tabi_cannot_move_above(
                right, left, candidate.x[ri], candidate.x[li]);
            if ((left_cannot && candidate.y[li] < candidate.y[ri]) ||
                (right_cannot && candidate.y[ri] < candidate.y[li]) ||
                silhouettes_overlap(left.local_aabb, candidate.x[li],
                                    candidate.y[li], right.local_aabb,
                                    candidate.x[ri], candidate.y[ri])) {
                const int corrected =
                    std::max(candidate.y[li], candidate.y[ri]);
                if (candidate.y[li] != corrected ||
                    candidate.y[ri] != corrected) {
                    candidate.y[li] = corrected;
                    candidate.y[ri] = corrected;
                    changed = true;
                }
            }
        }
    }

    candidate.frontline = input_frontline;
    for (std::size_t index = 0; index < candidate.charts.size(); ++index) {
        const TabiCpuChart& chart = charts[static_cast<std::size_t>(
            candidate.charts[index])];
        if (candidate.y[index] + chart.exact.height > resolution) {
            return candidate;
        }
        for (int column = 0; column < chart.exact.width; ++column) {
            const int bottom = chart.bottom[static_cast<std::size_t>(column)];
            if (bottom < 0) {
                continue;
            }
            const int atlas_x = candidate.x[index] + column;
            candidate.frontline[static_cast<std::size_t>(atlas_x)] = std::max(
                candidate.frontline[static_cast<std::size_t>(atlas_x)],
                candidate.y[index] + bottom + 1);
        }
    }
    if (*std::max_element(candidate.frontline.begin(),
                          candidate.frontline.end()) > resolution) {
        return candidate;
    }
    candidate.valid = true;
    return candidate;
}

TabiKnee detect_tabi_knee(const TabiRowCandidate& row,
                          const std::vector<TabiCpuChart>& charts,
                          int resolution) {
    TabiKnee knee;
    int best_difference = 0;
    for (std::size_t index = 1; index < row.charts.size(); ++index) {
        const TabiCpuChart& a = charts[static_cast<std::size_t>(
            row.charts[index - 1])];
        const TabiCpuChart& b =
            charts[static_cast<std::size_t>(row.charts[index])];
        const int difference = std::abs(a.exact.height - b.exact.height);
        const int taller = std::max(a.exact.height, b.exact.height);
        if (difference < static_cast<int>(std::ceil(0.10 * resolution)) ||
            difference < static_cast<int>(std::ceil(0.20 * taller)) ||
            difference <= best_difference) {
            continue;
        }
        const std::size_t taller_index =
            a.exact.height >= b.exact.height ? index - 1 : index;
        const int left = row.x[taller_index];
        const int right = left +
                          charts[static_cast<std::size_t>(
                              row.charts[taller_index])]
                              .exact.width;
        if (right < resolution && resolution - right >= 2) {
            knee = {true, right, resolution};
            best_difference = difference;
        } else if (left > 0) {
            knee = {true, 0, left};
            best_difference = difference;
        }
    }
    return knee;
}

PackResult pack_tabi_cpu_port(
    const PackingInput& input,
    const std::vector<std::vector<std::size_t>>& chart_faces,
    const PackOptions& options) {
    std::vector<TabiCpuChart> charts(static_cast<std::size_t>(input.chart_count));
    std::vector<std::vector<SilhouetteVariant>> output_variants(
        static_cast<std::size_t>(input.chart_count));
    for (int chart = 0; chart < input.chart_count; ++chart) {
        charts[static_cast<std::size_t>(chart)] = build_tabi_cpu_chart(
            input, chart, chart_faces[static_cast<std::size_t>(chart)], options);
        output_variants[static_cast<std::size_t>(chart)].push_back(
            charts[static_cast<std::size_t>(chart)].exact);
    }

    std::vector<int> order(static_cast<std::size_t>(input.chart_count));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        const SilhouetteVariant& a =
            charts[static_cast<std::size_t>(left)].exact;
        const SilhouetteVariant& b =
            charts[static_cast<std::size_t>(right)].exact;
        return std::tuple<int, int, int>(-a.height, -a.width, left) <
               std::tuple<int, int, int>(-b.height, -b.width, right);
    });

    std::vector<int> frontline(static_cast<std::size_t>(options.resolution), 0);
    std::vector<SilhouettePlacement> placements(
        static_cast<std::size_t>(input.chart_count));
    TabiKnee knee;
    int start = 0;
    int row_index = 0;
    int used_width = 0;
    int used_height = 0;
    bool hybrid_tail = false;
    while (start < static_cast<int>(order.size())) {
        std::vector<TabiRowCandidate> candidates;
        const int remaining = static_cast<int>(order.size()) - start;
        const int tallest_remaining =
            charts[static_cast<std::size_t>(order[static_cast<std::size_t>(start)])]
                .exact.height;
        if (!knee.valid && remaining >= 64 &&
            tallest_remaining <= std::max(1, options.resolution / 100)) {
            hybrid_tail = true;
        }

        if (hybrid_tail) {
            // The paper changes to a prefix-sum FastAtlas-style tail for large
            // micro-chart sets.  On CPU the same row assignment is evaluated
            // sequentially, with the published alternating direction and
            // horizontal offsets retained.
            const bool rtl = row_index % 2 == 1;
            candidates.push_back(evaluate_tabi_row(
                charts, order, start, 0, options.resolution, rtl, true, false,
                frontline, options.resolution));
        } else {
            const std::array<bool, 2> directions{false, true};
            const std::array<bool, 2> compactions{false, true};
            for (const bool rtl : directions) {
                for (const bool compact : compactions) {
                    candidates.push_back(evaluate_tabi_row(
                        charts, order, start, 0, options.resolution, rtl,
                        compact, false, frontline, options.resolution));
                    if (knee.valid) {
                        candidates.push_back(evaluate_tabi_row(
                            charts, order, start, knee.left, knee.right, rtl,
                            compact, true, frontline, options.resolution));
                    }
                }
            }
        }

        const TabiRowCandidate* selected = nullptr;
        auto score = [&](const TabiRowCandidate& candidate) {
            int relevant_height = 0;
            for (int x = candidate.region_left; x < candidate.region_right;
                 ++x) {
                relevant_height = std::max(
                    relevant_height,
                    candidate.frontline[static_cast<std::size_t>(x)]);
            }
            const int maximum_height = *std::max_element(
                candidate.frontline.begin(), candidate.frontline.end());
            // Paper hierarchy: fit count first (including HC), then direction
            // by frontline height, and only then accept a useful knee fold.
            return std::tuple<int, int, int, int, int>(
                -candidate.end, relevant_height, maximum_height,
                candidate.uses_knee ? 0 : 1,
                candidate.horizontal_compaction ? 0 : 1);
        };
        for (const TabiRowCandidate& candidate : candidates) {
            if (!candidate.valid) {
                continue;
            }
            if (selected == nullptr || score(candidate) < score(*selected)) {
                selected = &candidate;
            }
        }
        if (selected == nullptr) {
            PackResult failure;
            failure.texels_per_unit = options.texels_per_unit;
            failure.failure_reason =
                "TABI CPU row configurations could not place every chart";
            return failure;
        }

        for (std::size_t index = 0; index < selected->charts.size(); ++index) {
            const int chart = selected->charts[index];
            const SilhouetteVariant& variant =
                charts[static_cast<std::size_t>(chart)].exact;
            placements[static_cast<std::size_t>(chart)] = {
                true, selected->x[index], selected->y[index], variant.width,
                variant.height, 0};
            used_width = std::max(used_width,
                                  selected->x[index] + variant.width);
            used_height = std::max(used_height,
                                   selected->y[index] + variant.height);
        }
        frontline = selected->frontline;
        start = selected->end + 1;
        knee = selected->uses_knee
                   ? TabiKnee{}
                   : detect_tabi_knee(*selected, charts, options.resolution);
        ++row_index;
    }

    return make_reference_pack_result(
        input, chart_faces, output_variants, options, placements, used_width,
        used_height, "TABI independent CPU port");
}

PackResult pack_tabi_inspired_proxy_attempt(
    const PackingInput& input,
    const std::vector<std::vector<std::size_t>>& chart_faces,
    const std::vector<std::vector<SilhouetteVariant>>& variants,
    const std::vector<std::vector<SilhouetteVariant>>& proxies,
    const PackOptions& options, bool prefer_right) {
    std::vector<int> order(static_cast<std::size_t>(input.chart_count));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        const int left_variant =
            select_portrait_aabb_variant(proxies[static_cast<std::size_t>(left)]);
        const int right_variant = select_portrait_aabb_variant(
            proxies[static_cast<std::size_t>(right)]);
        const SilhouetteVariant& a =
            proxies[static_cast<std::size_t>(left)]
                   [static_cast<std::size_t>(left_variant)];
        const SilhouetteVariant& b =
            proxies[static_cast<std::size_t>(right)]
                   [static_cast<std::size_t>(right_variant)];
        return std::tuple<int, int, int>(-a.height, -a.width, left) <
               std::tuple<int, int, int>(-b.height, -b.width, right);
    });

    const int words = (options.resolution + 63) / 64;
    std::vector<std::vector<std::uint64_t>> blocked(
        static_cast<std::size_t>(options.resolution),
        std::vector<std::uint64_t>(static_cast<std::size_t>(words), 0));
    std::vector<int> frontline(static_cast<std::size_t>(options.resolution),
                               0);
    std::vector<SilhouettePlacement> placements(
        static_cast<std::size_t>(input.chart_count));
    int used_width = 0;
    int used_height = 0;

    for (const int chart : order) {
        bool found = false;
        SilhouettePlacement selected;
        std::tuple<int, std::uint64_t, int, int, int, int> selected_score;
        for (int variant_index = 0;
             variant_index < static_cast<int>(
                 proxies[static_cast<std::size_t>(chart)].size());
             ++variant_index) {
            const SilhouetteVariant& proxy =
                proxies[static_cast<std::size_t>(chart)]
                       [static_cast<std::size_t>(variant_index)];
            std::vector<int> bottom(static_cast<std::size_t>(proxy.width),
                                    proxy.height);
            std::vector<int> top(static_cast<std::size_t>(proxy.width), -1);
            for (int row = 0; row < proxy.height; ++row) {
                for (const SilhouetteRun& run :
                     proxy.rows[static_cast<std::size_t>(row)]) {
                    for (int column = run.first; column <= run.last; ++column) {
                        bottom[static_cast<std::size_t>(column)] = std::min(
                            bottom[static_cast<std::size_t>(column)], row);
                        top[static_cast<std::size_t>(column)] = std::max(
                            top[static_cast<std::size_t>(column)], row);
                    }
                }
            }
            for (int x = 0; x + proxy.width <= options.resolution; ++x) {
                int y = 0;
                for (int column = 0; column < proxy.width; ++column) {
                    if (top[static_cast<std::size_t>(column)] < 0) {
                        continue;
                    }
                    y = std::max(
                        y, frontline[static_cast<std::size_t>(x + column)] -
                               bottom[static_cast<std::size_t>(column)]);
                }
                while (y + proxy.height <= options.resolution &&
                       !silhouette_fits(proxy, x, y, blocked,
                                        options.resolution)) {
                    ++y;
                }
                if (y + proxy.height > options.resolution) {
                    continue;
                }
                const int new_width = std::max(used_width, x + proxy.width);
                const int new_height = std::max(used_height, y + proxy.height);
                const int direction_tie = prefer_right ? -x : x;
                const auto score = std::make_tuple(
                    std::max(new_width, new_height),
                    static_cast<std::uint64_t>(new_width) * new_height,
                    new_height, y, direction_tie, variant_index);
                if (!found || score < selected_score) {
                    found = true;
                    selected = {true, x, y, proxy.width, proxy.height,
                                variant_index};
                    selected_score = score;
                }
            }
        }
        if (!found) {
            PackResult failure;
            failure.texels_per_unit = options.texels_per_unit;
            failure.failure_reason =
                "TABI reference proxy/frontline could not place every chart";
            return failure;
        }
        placements[static_cast<std::size_t>(chart)] = selected;
        const SilhouetteVariant& proxy =
            proxies[static_cast<std::size_t>(chart)]
                   [static_cast<std::size_t>(selected.variant)];
        add_silhouette_to_blocked(proxy, selected.x, selected.y,
                                  options.gutter_px, blocked,
                                  options.resolution);
        std::vector<int> top(static_cast<std::size_t>(proxy.width), -1);
        for (int row = 0; row < proxy.height; ++row) {
            for (const SilhouetteRun& run :
                 proxy.rows[static_cast<std::size_t>(row)]) {
                for (int column = run.first; column <= run.last; ++column) {
                    top[static_cast<std::size_t>(column)] = std::max(
                        top[static_cast<std::size_t>(column)], row);
                }
            }
        }
        for (int column = 0; column < proxy.width; ++column) {
            if (top[static_cast<std::size_t>(column)] < 0) {
                continue;
            }
            for (int offset = -options.gutter_px;
                 offset <= options.gutter_px; ++offset) {
                const int target = selected.x + column + offset;
                if (target < 0 || target >= options.resolution) {
                    continue;
                }
                frontline[static_cast<std::size_t>(target)] = std::max(
                    frontline[static_cast<std::size_t>(target)],
                    selected.y + top[static_cast<std::size_t>(column)] +
                        options.gutter_px + 1);
            }
        }
        used_width = std::max(used_width, selected.x + selected.width);
        used_height = std::max(used_height, selected.y + selected.height);
    }
    return make_reference_pack_result(input, chart_faces, variants, options,
                                      placements, used_width, used_height,
                                      "TABI-inspired proxy");
}

PackResult pack_paper_reference(const PackingInput& input,
                                const PackOptions& options,
                                PaperReferenceKind kind) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::vector<std::size_t>> chart_faces(
        static_cast<std::size_t>(input.chart_count));
    for (std::size_t face = 0; face < input.face_chart_ids.size(); ++face) {
        const int chart = static_cast<int>(input.face_chart_ids[face]);
        chart_faces.at(static_cast<std::size_t>(chart)).push_back(face);
    }
    std::vector<std::vector<SilhouetteVariant>> variants(
        static_cast<std::size_t>(input.chart_count));
    PackResult result;
    try {
        for (int chart = 0; chart < input.chart_count; ++chart) {
            variants[static_cast<std::size_t>(chart)] =
                build_silhouette_variants(
                    input, chart,
                    chart_faces[static_cast<std::size_t>(chart)], options);
        }
        if (kind == PaperReferenceKind::Chameleon) {
            result = pack_fold_frontline_reference(
                input, chart_faces, variants, options, kind);
        } else if (kind == PaperReferenceKind::FastAtlas) {
            result = pack_fastatlas_official_shader_port(
                input, chart_faces, variants, options);
        } else if (kind == PaperReferenceKind::TabiCpu) {
            result = pack_tabi_cpu_port(input, chart_faces, options);
        } else {
            std::vector<std::vector<SilhouetteVariant>> proxies = variants;
            for (auto& chart_variants : proxies) {
                for (SilhouetteVariant& variant : chart_variants) {
                    // TABI's supplemental evaluation uses 10 local AABBs.
                    variant = make_local_aabb_proxy(variant, 10);
                }
            }
            PackResult left = pack_tabi_inspired_proxy_attempt(
                input, chart_faces, variants, proxies, options, false);
            PackResult right = pack_tabi_inspired_proxy_attempt(
                input, chart_faces, variants, proxies, options, true);
            const auto score = [](const PackResult& packed) {
                return std::tuple<int, std::uint64_t, int>(
                    std::max(packed.width, packed.height),
                    static_cast<std::uint64_t>(packed.width) * packed.height,
                    packed.width);
            };
            if (left.feasible && (!right.feasible || score(left) <= score(right))) {
                result = std::move(left);
            } else {
                result = std::move(right);
            }
        }
    } catch (const std::runtime_error& error) {
        result.texels_per_unit = options.texels_per_unit;
        result.failure_reason = error.what();
    }
    result.packer_time_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();
    return result;
}

}  // namespace

PackingInput make_packing_input(const Mesh& mesh, const ChartTopology& topology,
                                bool normalize_chart_areas) {
    if (topology.triangle_chart_ids.size() != mesh.triangles.size()) {
        throw std::invalid_argument("Chart topology does not match mesh triangle count");
    }

    std::vector<double> chart_world_area(static_cast<std::size_t>(topology.chart_count), 0.0);
    std::vector<double> chart_uv_area(static_cast<std::size_t>(topology.chart_count), 0.0);
    for (std::size_t face = 0; face < mesh.triangles.size(); ++face) {
        const int chart = topology.triangle_chart_ids[face];
        chart_world_area.at(static_cast<std::size_t>(chart)) += triangle_area_3d(mesh, face);
        chart_uv_area.at(static_cast<std::size_t>(chart)) +=
            std::abs(triangle_signed_area_uv(mesh, face));
    }

    std::vector<double> scales(static_cast<std::size_t>(topology.chart_count), 0.0);
    for (int chart = 0; chart < topology.chart_count; ++chart) {
        const double world = chart_world_area[static_cast<std::size_t>(chart)];
        const double uv = chart_uv_area[static_cast<std::size_t>(chart)];
        if (!(world > 1e-14)) {
            throw std::runtime_error("Chart " + std::to_string(chart) +
                                     " has zero world-space area");
        }
        if (!(uv > 1e-14)) {
            throw std::runtime_error("Chart " + std::to_string(chart) +
                                     " has zero absolute UV area");
        }
        scales[static_cast<std::size_t>(chart)] =
            normalize_chart_areas ? std::sqrt(world / uv) : 1.0;
    }

    // AddUvMesh may weld vertices from distinct charts when their supplied UV
    // coordinates coincide. Translate charts into disjoint temporary regions;
    // packing and exact-scale restoration are translation invariant, while the
    // separation preserves the chart identity of every xref returned by xatlas.
    std::vector<Eigen::Vector2d> chart_min(
        static_cast<std::size_t>(topology.chart_count),
        Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity()));
    std::vector<Eigen::Vector2d> chart_max(
        static_cast<std::size_t>(topology.chart_count),
        Eigen::Vector2d::Constant(-std::numeric_limits<double>::infinity()));
    for (std::size_t face = 0; face < mesh.triangles.size(); ++face) {
        const int chart = topology.triangle_chart_ids[face];
        const Triangle& triangle = mesh.triangles[face];
        for (int corner = 0; corner < 3; ++corner) {
            const Eigen::Vector2d uv =
                mesh.texcoords.at(triangle.texcoord_indices[static_cast<std::size_t>(corner)]) *
                scales[static_cast<std::size_t>(chart)];
            chart_min[static_cast<std::size_t>(chart)] =
                chart_min[static_cast<std::size_t>(chart)].cwiseMin(uv);
            chart_max[static_cast<std::size_t>(chart)] =
                chart_max[static_cast<std::size_t>(chart)].cwiseMax(uv);
        }
    }
    std::vector<Eigen::Vector2d> chart_offsets(
        static_cast<std::size_t>(topology.chart_count), Eigen::Vector2d::Zero());
    double chart_cursor = 0.0;
    for (int chart = 0; chart < topology.chart_count; ++chart) {
        const std::size_t index = static_cast<std::size_t>(chart);
        chart_offsets[index] =
            Eigen::Vector2d(chart_cursor - chart_min[index].x(), -chart_min[index].y());
        chart_cursor += chart_max[index].x() - chart_min[index].x() + 1.0;
    }

    PackingInput result;
    result.chart_count = topology.chart_count;
    result.total_world_area =
        normalize_chart_areas
            ? total_surface_area(mesh)
            : std::accumulate(chart_uv_area.begin(), chart_uv_area.end(), 0.0);
    result.cap_texel_scale_to_resolution = !normalize_chart_areas;
    result.discrete_scale_steps = normalize_chart_areas ? 0 : 64;
    result.indices.reserve(mesh.triangles.size() * 3);
    result.face_chart_ids.reserve(mesh.triangles.size());
    result.face_source_ids.reserve(mesh.triangles.size());
    std::unordered_map<VertexKey, std::uint32_t, VertexKeyHash> vertex_map;
    vertex_map.reserve(mesh.triangles.size() * 3);

    for (std::size_t face = 0; face < mesh.triangles.size(); ++face) {
        const int chart = topology.triangle_chart_ids[face];
        result.face_chart_ids.push_back(static_cast<std::uint32_t>(chart));
        result.face_source_ids.push_back(static_cast<int>(face));
        const Triangle& triangle = mesh.triangles[face];
        for (int corner = 0; corner < 3; ++corner) {
            const VertexKey key{chart,
                                triangle.position_indices[static_cast<std::size_t>(corner)],
                                triangle.texcoord_indices[static_cast<std::size_t>(corner)]};
            auto iterator = vertex_map.find(key);
            if (iterator == vertex_map.end()) {
                const std::uint32_t index = static_cast<std::uint32_t>(result.vertices.size());
                const Eigen::Vector2d uv =
                    mesh.texcoords.at(key.texcoord) * scales[static_cast<std::size_t>(chart)] +
                    chart_offsets[static_cast<std::size_t>(chart)];
                result.vertices.push_back(PackingVertex{uv});
                result.vertex_chart_ids.push_back(chart);
                iterator = vertex_map.emplace(key, index).first;
            }
            result.indices.push_back(iterator->second);
        }
    }
    return result;
}

static PackResult pack_with_xatlas_unchecked(const PackingInput& input,
                                              const PackOptions& options) {
    if (input.vertices.empty() || input.indices.empty() || input.indices.size() % 3 != 0) {
        throw std::invalid_argument("Packing input must contain indexed triangles");
    }
    if (input.vertex_chart_ids.size() != input.vertices.size() ||
        input.face_chart_ids.size() * 3 != input.indices.size() ||
        input.face_source_ids.size() != input.face_chart_ids.size()) {
        throw std::invalid_argument("Packing input arrays have inconsistent lengths");
    }
    if (options.resolution <= 0 || options.gutter_px < 0 ||
        (!options.estimate_texels_per_unit &&
         (!(options.texels_per_unit > 0.0) ||
          !std::isfinite(options.texels_per_unit)))) {
        throw std::invalid_argument("Invalid xatlas packing options");
    }

    const auto start = std::chrono::steady_clock::now();
    std::unique_ptr<xatlas::Atlas, AtlasDeleter> atlas(xatlas::Create());
    if (!atlas) {
        throw std::runtime_error("xatlas::Create failed");
    }
    // xatlas' public UV input is float32.  Keep that conversion isolated at
    // the official-library boundary; our integer/silhouette packers retain the
    // double-precision source coordinates above.  Recenter each chart before
    // conversion because the synthetic inter-chart offsets are irrelevant to
    // packing and otherwise consume most of float32's mantissa.
    std::vector<Eigen::Vector2d> xatlas_chart_origins(
        static_cast<std::size_t>(input.chart_count), Eigen::Vector2d::Zero());
    std::vector<bool> xatlas_chart_origin_set(
        static_cast<std::size_t>(input.chart_count), false);
    for (std::size_t vertex_index = 0; vertex_index < input.vertices.size();
         ++vertex_index) {
        const int chart = input.vertex_chart_ids.at(vertex_index);
        if (!xatlas_chart_origin_set.at(static_cast<std::size_t>(chart))) {
            xatlas_chart_origins.at(static_cast<std::size_t>(chart)) =
                input.vertices[vertex_index].uv;
            xatlas_chart_origin_set.at(static_cast<std::size_t>(chart)) = true;
        }
    }
    std::vector<std::array<float, 2>> xatlas_vertices;
    xatlas_vertices.reserve(input.vertices.size());
    for (std::size_t vertex_index = 0; vertex_index < input.vertices.size();
         ++vertex_index) {
        const PackingVertex& vertex = input.vertices[vertex_index];
        const int chart = input.vertex_chart_ids.at(vertex_index);
        const Eigen::Vector2d local =
            vertex.uv -
            xatlas_chart_origins.at(static_cast<std::size_t>(chart));
        xatlas_vertices.push_back(
            {static_cast<float>(local.x()), static_cast<float>(local.y())});
    }
    xatlas::UvMeshDecl declaration;
    declaration.vertexUvData = xatlas_vertices.data();
    declaration.vertexCount = static_cast<std::uint32_t>(input.vertices.size());
    declaration.vertexStride = sizeof(std::array<float, 2>);
    declaration.indexData = input.indices.data();
    declaration.indexCount = static_cast<std::uint32_t>(input.indices.size());
    declaration.indexFormat = xatlas::IndexFormat::UInt32;
    declaration.faceMaterialData = input.face_chart_ids.data();
    const xatlas::AddMeshError add_error = xatlas::AddUvMesh(atlas.get(), declaration);
    if (add_error != xatlas::AddMeshError::Success) {
        throw std::runtime_error(std::string("xatlas AddUvMesh failed: ") +
                                 xatlas::StringForEnum(add_error));
    }
    // In this pinned xatlas revision ComputeCharts also finalizes charts added
    // through AddUvMesh; it does not reparameterize their supplied UVs.
    xatlas::ComputeCharts(atlas.get());

    xatlas::PackOptions pack_options;
    pack_options.resolution = options.pack_unbounded_single_atlas
                                  ? 0U
                                  : static_cast<std::uint32_t>(options.resolution);
    pack_options.padding = static_cast<std::uint32_t>(options.gutter_px);
    pack_options.texelsPerUnit = options.estimate_texels_per_unit
                                     ? 0.0f
                                     : static_cast<float>(options.texels_per_unit);
    pack_options.bilinear = false;
    pack_options.blockAlign = false;
    pack_options.bruteForce = options.brute_force;
    pack_options.createImage = false;
    pack_options.rotateChartsToAxis = options.allow_free_rotation;
    pack_options.rotateCharts = options.allow_quarter_turn_rotation;
    xatlas::PackCharts(atlas.get(), pack_options);

    PackResult result;
    double effective_scale = options.estimate_texels_per_unit
                                 ? 0.0
                                 : options.texels_per_unit;
    result.texels_per_unit = effective_scale;
    result.atlas_count = static_cast<int>(atlas->atlasCount);
    result.width = static_cast<int>(atlas->width);
    result.height = static_cast<int>(atlas->height);
    result.scale_preserved = true;

    if (atlas->meshCount != 1) {
        result.failure_reason = "xatlas returned an unexpected mesh count";
        result.scale_preserved = false;
    } else {
        const xatlas::Mesh& output = atlas->meshes[0];
        if (output.indexCount != input.indices.size()) {
            throw std::runtime_error("xatlas changed the UV mesh face count");
        }
        if (options.estimate_texels_per_unit &&
            !options.keep_native_chart_scales) {
            effective_scale = maximum_uniform_scale_for_xatlas_layout(
                input, output, options.allow_quarter_turn_rotation,
                options.allow_free_rotation);
            result.texels_per_unit = effective_scale;
        }
        std::unordered_map<FaceKey, std::size_t, FaceKeyHash> input_face_lookup;
        input_face_lookup.reserve(input.face_chart_ids.size());
        for (std::size_t face = 0; face < input.face_chart_ids.size(); ++face) {
            const FaceKey key = make_face_key(
                {input.indices[face * 3], input.indices[face * 3 + 1],
                 input.indices[face * 3 + 2]});
            if (!input_face_lookup.emplace(key, face).second) {
                throw std::runtime_error(
                    "Packing input contains duplicate indexed UV triangles");
            }
        }
        std::vector<Eigen::Vector2d> restored_uv(output.vertexCount);
        if (options.keep_native_chart_scales ||
            options.accept_pixel_rounded_chart_scales) {
            if (options.keep_native_chart_scales) {
                result.scale_preserved = false;
                result.texels_per_unit = 0.0;
            }
            for (std::uint32_t vertex = 0; vertex < output.vertexCount;
                 ++vertex) {
                restored_uv[vertex] =
                    Eigen::Vector2d(output.vertexArray[vertex].uv[0],
                                    output.vertexArray[vertex].uv[1]);
            }
        } else {
            restored_uv = restore_exact_chart_scales(
                input, output, effective_scale,
                options.allow_quarter_turn_rotation,
                options.allow_free_rotation, result.scale_preserved);
        }
        result.triangles.reserve(output.indexCount / 3);
        for (std::uint32_t offset = 0; offset < output.indexCount; offset += 3) {
            PackedTriangle triangle;
            triangle.triangle_id = static_cast<int>(offset / 3);
            double packed_twice_area = 0.0;
            double input_twice_area = 0.0;
            std::array<std::uint32_t, 3> source_vertex_indices{};
            std::array<Eigen::Vector2d, 3> output_uv{};
            std::array<int, 3> output_atlas_indices{};
            int atlas_index = -2;
            for (int corner = 0; corner < 3; ++corner) {
                const std::uint32_t output_vertex_index =
                    output.indexArray[offset + static_cast<std::uint32_t>(corner)];
                if (output_vertex_index >= output.vertexCount) {
                    throw std::runtime_error("xatlas returned an out-of-range vertex index");
                }
                const xatlas::Vertex& vertex = output.vertexArray[output_vertex_index];
                if (vertex.xref >= input.vertices.size()) {
                    throw std::runtime_error("xatlas returned an out-of-range source reference");
                }
                source_vertex_indices[static_cast<std::size_t>(corner)] = vertex.xref;
                output_uv[static_cast<std::size_t>(corner)] =
                    restored_uv[output_vertex_index];
                output_atlas_indices[static_cast<std::size_t>(corner)] = vertex.atlasIndex;
            }
            const auto face_iterator =
                input_face_lookup.find(make_face_key(source_vertex_indices));
            if (face_iterator == input_face_lookup.end()) {
                throw std::runtime_error("xatlas returned a triangle absent from the UV input");
            }
            const std::size_t input_face = face_iterator->second;
            triangle.source_face_id = input.face_source_ids[input_face];
            triangle.chart_id =
                input.vertex_chart_ids[input.indices[input_face * 3]];
            std::array<Eigen::Vector2d, 3> source_uv{};
            for (int output_corner = 0; output_corner < 3; ++output_corner) {
                const std::uint32_t source_vertex =
                    source_vertex_indices[static_cast<std::size_t>(output_corner)];
                int source_corner = -1;
                for (int corner = 0; corner < 3; ++corner) {
                    if (input.indices[input_face * 3 + static_cast<std::size_t>(corner)] ==
                        source_vertex) {
                        source_corner = corner;
                        break;
                    }
                }
                if (source_corner < 0) {
                    throw std::runtime_error("Unable to recover xatlas face-corner mapping");
                }
                triangle.vertices[static_cast<std::size_t>(source_corner)] =
                    output_uv[static_cast<std::size_t>(output_corner)];
                const int corner_atlas =
                    output_atlas_indices[static_cast<std::size_t>(output_corner)];
                if (atlas_index < 0 && corner_atlas >= 0) {
                    atlas_index = corner_atlas;
                }
                if (corner_atlas >= 0 && atlas_index >= 0 && corner_atlas != atlas_index) {
                    throw std::runtime_error(
                        "xatlas split a triangle across atlases (" +
                        std::to_string(atlas_index) + " vs " +
                        std::to_string(corner_atlas) +
                        ")");
                }
                if (input.vertex_chart_ids[source_vertex] != triangle.chart_id) {
                    throw std::runtime_error(
                        "xatlas substituted a vertex from chart " +
                        std::to_string(input.vertex_chart_ids[source_vertex]) +
                        " into chart " + std::to_string(triangle.chart_id));
                }
            }
            for (int corner = 0; corner < 3; ++corner) {
                source_uv[static_cast<std::size_t>(corner)] =
                    input.vertices[input.indices[input_face * 3 +
                                                 static_cast<std::size_t>(corner)]]
                        .uv.cast<double>();
            }
            input_twice_area =
                std::abs(signed_twice_area(source_uv[0], source_uv[1], source_uv[2]));
            packed_twice_area = std::abs(signed_twice_area(
                triangle.vertices[0], triangle.vertices[1], triangle.vertices[2]));
            if (!options.keep_native_chart_scales &&
                !options.accept_pixel_rounded_chart_scales &&
                input_twice_area > 1e-12) {
                const double actual_scale = std::sqrt(packed_twice_area / input_twice_area);
                const double relative_error =
                    std::abs(actual_scale - effective_scale) /
                    effective_scale;
                // Float roundoff is far below 0.001% at the practical scales
                // used here. A looser threshold can accidentally certify the
                // small downscale xatlas applies to an overlarge chart.
                if (relative_error > 1e-5) {
                    result.scale_preserved = false;
                }
            }
            result.triangles.push_back(triangle);
        }
    }

    compact_to_padded_rectangle(result, options.gutter_px);
    if (options.keep_native_chart_scales) {
        fit_native_layout_to_resolution(result, options.resolution,
                                        options.gutter_px);
        if (!result.feasible && result.failure_reason.empty()) {
            result.failure_reason =
                "Unable to fit xatlas native layout into one certified atlas";
        }
    } else if (result.atlas_count != 1) {
        result.failure_reason = "Packing requires " + std::to_string(result.atlas_count) +
                                " atlases instead of exactly one (xatlas charts=" +
                                std::to_string(atlas->chartCount) + ")";
    } else if (!result.scale_preserved &&
               !options.keep_native_chart_scales) {
        result.failure_reason =
            "xatlas resized at least one chart, violating the requested common scale";
    } else if (result.width > options.resolution || result.height > options.resolution) {
        result.failure_reason = "xatlas output exceeds the fixed resolution";
    } else {
        result.validation = validate_raster(result.triangles, result.width,
                                            result.height, options.gutter_px);
        if (!result.validation.valid) {
            result.failure_reason = "Independent raster validation failed";
        } else {
            result.feasible = true;
        }
    }
    result.packer_time_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();
    return result;
}

PackResult pack_with_xatlas(const PackingInput& input, const PackOptions& options) {
    const auto start = std::chrono::steady_clock::now();
    try {
        return pack_with_xatlas_unchecked(input, options);
    } catch (const std::runtime_error& error) {
        // xatlas is one heuristic packing oracle, not the validity authority.
        // Some valid fixed-chart inputs make it return malformed multi-atlas
        // bookkeeping (for example, different atlas indices on one triangle).
        // Record that attempt as infeasible so the deterministic integer
        // rectangle oracle can still compete and certify a result.
        PackResult failure;
        failure.texels_per_unit = options.texels_per_unit;
        failure.failure_reason =
            std::string("xatlas packing attempt failed: ") + error.what();
        failure.packer_time_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - start)
                                     .count();
        return failure;
    }
}

PackResult pack_with_xatlas_multistart(const PackingInput& input,
                                       const PackOptions& options,
                                       int max_starts) {
    if (max_starts <= 0) {
        throw std::invalid_argument("Packing multi-start count must be positive");
    }
    const int chart_count = input.chart_count;
    std::vector<Eigen::Vector2d> minimum(
        static_cast<std::size_t>(chart_count),
        Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity()));
    std::vector<Eigen::Vector2d> maximum(
        static_cast<std::size_t>(chart_count),
        Eigen::Vector2d::Constant(-std::numeric_limits<double>::infinity()));
    for (std::size_t vertex = 0; vertex < input.vertices.size(); ++vertex) {
        const int chart = input.vertex_chart_ids.at(vertex);
        const Eigen::Vector2d uv = input.vertices[vertex].uv.cast<double>();
        minimum[static_cast<std::size_t>(chart)] =
            minimum[static_cast<std::size_t>(chart)].cwiseMin(uv);
        maximum[static_cast<std::size_t>(chart)] =
            maximum[static_cast<std::size_t>(chart)].cwiseMax(uv);
    }

    std::vector<int> identity(static_cast<std::size_t>(chart_count));
    std::iota(identity.begin(), identity.end(), 0);
    std::vector<std::vector<int>> orders{identity};
    const auto add_order = [&](const auto& less) {
        std::vector<int> order = identity;
        std::stable_sort(order.begin(), order.end(), less);
        if (std::find(orders.begin(), orders.end(), order) == orders.end()) {
            orders.push_back(std::move(order));
        }
    };
    const auto extent = [&](int chart) {
        return maximum[static_cast<std::size_t>(chart)] -
               minimum[static_cast<std::size_t>(chart)];
    };
    add_order([&](int left, int right) {
        const double left_area = extent(left).prod();
        const double right_area = extent(right).prod();
        return std::tie(right_area, left) < std::tie(left_area, right);
    });
    add_order([&](int left, int right) {
        const double left_extent = extent(left).maxCoeff();
        const double right_extent = extent(right).maxCoeff();
        return std::tie(right_extent, left) < std::tie(left_extent, right);
    });
    add_order([&](int left, int right) {
        const double left_area = extent(left).prod();
        const double right_area = extent(right).prod();
        return std::tie(left_area, left) < std::tie(right_area, right);
    });

    PackResult best;
    PackResult first_failure;
    double accumulated_time_ms = 0.0;
    bool have_failure = false;
    struct Strategy {
        std::size_t order = 0;
        bool brute_force = true;
    };
    std::vector<Strategy> strategies;
    for (std::size_t order = 0; order < orders.size(); ++order) {
        strategies.push_back({order, options.brute_force});
        strategies.push_back({order, !options.brute_force});
    }
    const int start_count =
        std::min(max_starts, static_cast<int>(strategies.size()));
    for (int start = 0; start < start_count; ++start) {
        const Strategy strategy = strategies[static_cast<std::size_t>(start)];
        const std::vector<int>& order = orders[strategy.order];
        std::vector<int> remap(static_cast<std::size_t>(chart_count));
        for (int rank = 0; rank < chart_count; ++rank) {
            remap[static_cast<std::size_t>(order[static_cast<std::size_t>(rank)])] = rank;
        }
        PackingInput variant = input;
        for (int& chart : variant.vertex_chart_ids) {
            chart = remap.at(static_cast<std::size_t>(chart));
        }
        for (std::uint32_t& chart : variant.face_chart_ids) {
            chart = static_cast<std::uint32_t>(
                remap.at(static_cast<std::size_t>(chart)));
        }
        std::vector<std::size_t> face_order(variant.face_chart_ids.size());
        std::iota(face_order.begin(), face_order.end(), 0);
        std::stable_sort(face_order.begin(), face_order.end(), [&](std::size_t left,
                                                                  std::size_t right) {
            return std::tie(variant.face_chart_ids[left], variant.face_source_ids[left]) <
                   std::tie(variant.face_chart_ids[right], variant.face_source_ids[right]);
        });
        std::vector<std::uint32_t> reordered_indices;
        std::vector<std::uint32_t> reordered_charts;
        std::vector<int> reordered_sources;
        reordered_indices.reserve(variant.indices.size());
        for (const std::size_t face : face_order) {
            reordered_charts.push_back(variant.face_chart_ids[face]);
            reordered_sources.push_back(variant.face_source_ids[face]);
            reordered_indices.insert(reordered_indices.end(),
                                     variant.indices.begin() + static_cast<std::ptrdiff_t>(face * 3),
                                     variant.indices.begin() + static_cast<std::ptrdiff_t>(face * 3 + 3));
        }
        variant.indices = std::move(reordered_indices);
        variant.face_chart_ids = std::move(reordered_charts);
        variant.face_source_ids = std::move(reordered_sources);

        PackOptions candidate_options = options;
        candidate_options.brute_force = strategy.brute_force;
        PackResult candidate = pack_with_xatlas(variant, candidate_options);
        accumulated_time_ms += candidate.packer_time_ms;
        for (PackedTriangle& triangle : candidate.triangles) {
            if (triangle.chart_id >= 0 && triangle.chart_id < chart_count) {
                triangle.chart_id = order[static_cast<std::size_t>(triangle.chart_id)];
            }
        }
        if (!candidate.feasible) {
            if (!have_failure) {
                first_failure = candidate;
                have_failure = true;
            }
            continue;
        }
        const auto score = [&](const PackResult& packed) {
            const std::uint64_t covered_priority =
                options.keep_native_chart_scales
                    ? std::numeric_limits<std::uint64_t>::max() -
                          packed.validation.unique_covered_pixels
                    : 0;
            return std::tuple<std::uint64_t, std::uint64_t, int, int, int, int>(
                covered_priority,
                static_cast<std::uint64_t>(packed.width) * packed.height,
                std::max(packed.width, packed.height),
                packed.width + packed.height, packed.width, packed.height);
        };
        if (!best.feasible || score(candidate) < score(best)) {
            best = std::move(candidate);
        }
    }
    if (!best.feasible) {
        best = std::move(first_failure);
    }
    best.packer_time_ms = accumulated_time_ms;
    return best;
}

ScalarSearchResult maximize_monotonic_feasible(
    const std::function<bool(double)>& feasible, double feasible_lower,
    double infeasible_upper, double relative_tolerance, int max_iterations) {
    if (!(feasible_lower >= 0.0) || !(infeasible_upper > feasible_lower) ||
        !(relative_tolerance > 0.0) || max_iterations <= 0) {
        throw std::invalid_argument("Invalid monotonic search interval or tolerance");
    }
    if (!feasible(feasible_lower)) {
        return {};
    }
    if (feasible(infeasible_upper)) {
        throw std::invalid_argument("Upper scale-search bound must be infeasible");
    }

    ScalarSearchResult result;
    result.found_feasible = true;
    double lower = feasible_lower;
    double upper = infeasible_upper;
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        if ((upper - lower) <= relative_tolerance * std::max(1.0, lower)) {
            break;
        }
        const double midpoint = 0.5 * (lower + upper);
        if (feasible(midpoint)) {
            lower = midpoint;
        } else {
            upper = midpoint;
        }
        ++result.iterations;
    }
    result.value = lower;
    return result;
}

MaxScaleResult pack_fixed_common_texel_scale(
    const PackingInput& input, int resolution, int gutter_px,
    double common_texel_scale, bool allow_quarter_turn_rotation,
    int multi_start_count, bool allow_free_rotation,
    PackingOracle packing_oracle, bool run_unbounded_xatlas,
    bool run_silhouette_compaction) {
    if (!(input.total_world_area > 0.0) || resolution <= 0 || gutter_px < 0 ||
        !(common_texel_scale > 0.0) || multi_start_count <= 0) {
        throw std::invalid_argument("Invalid fixed-scale packing request");
    }

    MaxScaleResult result;
    PackResult best;
    PackResult first_failure;
    bool have_failure = false;
    const auto score = [](const PackResult& candidate) {
        return std::tuple<std::uint64_t, int, int, int, double>(
            static_cast<std::uint64_t>(candidate.width) * candidate.height,
            std::max(candidate.width, candidate.height),
            candidate.width + candidate.height, candidate.width,
            -candidate.validation.occupancy);
    };
    const auto submit = [&](PackResult packed) {
        result.accumulated_packer_time_ms += packed.packer_time_ms;
        ++result.iterations;
        // FastAtlas's reference fold may lower texels_per_unit to correct an
        // overfilled row. That is a valid result when FastAtlas itself is the
        // requested method. Inside the SharedAtlas fixed-density ensemble it
        // must not beat a scale-preserving constituent merely because the
        // corrected rectangle is smaller.
        const double scale_tolerance =
            1e-9 * std::max(1.0, std::abs(common_texel_scale));
        if (packing_oracle == PackingOracle::QualityEnsemble &&
            packed.feasible &&
            packed.texels_per_unit + scale_tolerance < common_texel_scale) {
            packed.feasible = false;
            packed.validation.valid = false;
            packed.failure_reason =
                "Packing oracle reduced the prescribed common texel scale";
        }
        if (!packed.feasible) {
            if (!have_failure) {
                first_failure = packed;
                have_failure = true;
            }
            return;
        }
        if (!best.feasible || score(packed) < score(best)) {
            best = std::move(packed);
        }
    };
    const auto options = [&](bool unbounded = false) {
        PackOptions value;
        value.resolution = resolution;
        value.gutter_px = gutter_px;
        value.texels_per_unit = common_texel_scale;
        value.allow_quarter_turn_rotation = allow_quarter_turn_rotation;
        value.allow_free_rotation = allow_free_rotation;
        value.pack_unbounded_single_atlas = unbounded;
        return value;
    };

    if (packing_oracle == PackingOracle::ChameleonLockedRepack ||
        packing_oracle == PackingOracle::FastAtlasLockedRepack) {
        const PaperReferenceKind kind =
            packing_oracle == PackingOracle::ChameleonLockedRepack
                ? PaperReferenceKind::Chameleon
                : PaperReferenceKind::FastAtlas;
        const PackingOracle reference_oracle =
            kind == PaperReferenceKind::Chameleon
                ? PackingOracle::ChameleonReference
                : PackingOracle::FastAtlasOfficialShaderPort;
        // A prescribed locked-repack scale can intentionally exceed the
        // reference packer's own maximum. Derive chart orientations from the
        // reference's certified maximum layout, then repack those oriented
        // charts at the requested scale. Asking the reference packer to fit at
        // the larger target first would reject exactly the frontier states
        // this oracle is meant to explore.
        MaxScaleResult reference_search = find_max_common_texel_scale(
            input, resolution, gutter_px, 1e-3, 32,
            allow_quarter_turn_rotation, 1, allow_free_rotation,
            reference_oracle, run_unbounded_xatlas, false);
        result.accumulated_packer_time_ms +=
            reference_search.accumulated_packer_time_ms;
        result.iterations += reference_search.iterations;
        if (!reference_search.found_feasible) {
            if (!reference_search.packing.failure_reason.empty()) {
                first_failure = std::move(reference_search.packing);
                have_failure = true;
            }
        } else {
            const PackResult& reference = reference_search.packing;
            const PackingInput oriented =
                lock_chart_orientations(input, reference);
            PackOptions repack_options = options();
            repack_options.allow_quarter_turn_rotation = false;
            repack_options.allow_free_rotation = false;
            submit(pack_with_integer_rectangles_multistart(
                oriented, repack_options, multi_start_count));
            if (run_silhouette_compaction &&
                oriented.chart_count <= kMaximumSilhouetteChartCount) {
                try {
                    submit(pack_with_raster_silhouettes_multistart(
                        oriented, repack_options, multi_start_count));
                } catch (const std::runtime_error& error) {
                    PackResult failure;
                    failure.texels_per_unit = repack_options.texels_per_unit;
                    failure.failure_reason = error.what();
                    submit(std::move(failure));
                }
            }
        }
        if (best.feasible) {
            result.found_feasible = true;
            result.max_common_texel_scale = best.texels_per_unit;
            result.packing = std::move(best);
        } else if (have_failure) {
            result.packing = std::move(first_failure);
        }
        return result;
    }

    if (packing_oracle == PackingOracle::XatlasOnly ||
        packing_oracle == PackingOracle::XatlasCommonScale ||
        packing_oracle == PackingOracle::QualityEnsemble ||
        packing_oracle == PackingOracle::Hybrid) {
        PackOptions xatlas_options = options();
        xatlas_options.accept_pixel_rounded_chart_scales =
            packing_oracle != PackingOracle::XatlasOnly;
        const int xatlas_start_count =
            packing_oracle == PackingOracle::QualityEnsemble
                ? 1
                : multi_start_count;
        submit(pack_with_xatlas_multistart(input, xatlas_options,
                                           xatlas_start_count));
        if (run_unbounded_xatlas) {
            xatlas_options.pack_unbounded_single_atlas = true;
            submit(pack_with_xatlas_multistart(input, xatlas_options,
                                               xatlas_start_count));
        }
    }
    if (packing_oracle == PackingOracle::IntegerOnly ||
        packing_oracle == PackingOracle::QualityEnsemble ||
        packing_oracle == PackingOracle::Hybrid) {
        const PackOptions integer_options = options();
        submit(pack_with_integer_rectangles_multistart(
            input, integer_options, multi_start_count));
        if (run_silhouette_compaction &&
            input.chart_count <= kMaximumSilhouetteChartCount) {
            try {
                submit(pack_with_raster_silhouettes_multistart(
                    input, integer_options, multi_start_count));
            } catch (const std::runtime_error& error) {
                PackResult failure;
                failure.texels_per_unit = common_texel_scale;
                failure.failure_reason = error.what();
                submit(std::move(failure));
            }
        }
    }
    if (packing_oracle == PackingOracle::QualityEnsemble) {
        submit(pack_paper_reference(input, options(),
                                    PaperReferenceKind::Chameleon));
        submit(pack_paper_reference(input, options(),
                                    PaperReferenceKind::FastAtlas));
    }
    if (packing_oracle == PackingOracle::ChameleonReference) {
        submit(pack_paper_reference(input, options(),
                                    PaperReferenceKind::Chameleon));
    } else if (packing_oracle ==
               PackingOracle::FastAtlasOfficialShaderPort) {
        submit(pack_paper_reference(input, options(),
                                    PaperReferenceKind::FastAtlas));
    } else if (packing_oracle == PackingOracle::TabiInspiredProxy) {
        submit(pack_paper_reference(input, options(),
                                    PaperReferenceKind::TabiProxy));
    } else if (packing_oracle == PackingOracle::TabiCpuPort) {
        submit(pack_paper_reference(input, options(),
                                    PaperReferenceKind::TabiCpu));
    }

    if (best.feasible) {
        result.found_feasible = true;
        result.max_common_texel_scale = best.texels_per_unit;
        result.packing = std::move(best);
    } else if (have_failure) {
        result.packing = std::move(first_failure);
    } else {
        result.packing.texels_per_unit = common_texel_scale;
        result.packing.failure_reason = "No fixed-scale packing oracle ran";
    }
    return result;
}

MaxScaleResult find_max_common_texel_scale(const PackingInput& input,
                                           int resolution, int gutter_px,
                                           double relative_tolerance,
                                           int max_iterations,
                                           bool allow_quarter_turn_rotation,
                                           int multi_start_count,
                                           bool allow_free_rotation,
                                           PackingOracle packing_oracle,
                                           bool run_unbounded_xatlas,
                                           bool run_silhouette_compaction) {
    if (!(input.total_world_area > 0.0)) {
        throw std::invalid_argument("Packing input has zero total world-space area");
    }
    const double area_bound =
        std::sqrt(static_cast<double>(resolution) * resolution / input.total_world_area);
    const double scale_cap = input.cap_texel_scale_to_resolution
                                 ? static_cast<double>(resolution)
                                 : std::numeric_limits<double>::infinity();
    const bool has_scale_cap = std::isfinite(scale_cap);
    double upper = std::min(std::max(area_bound * 2.0, 1e-3), scale_cap);

    MaxScaleResult result;
    PackResult best;
    constexpr int kMaximumBracketSteps = 60;
    const auto consider_packing = [&](PackResult packed,
                                      bool inflate_layout = true) {
        if (!packed.feasible) {
            return;
        }
        if (inflate_layout && !has_scale_cap) {
            inflate_certified_layout(packed, resolution, gutter_px);
        }
        const auto score = [&](const PackResult& candidate) {
            const std::uint64_t allocated =
                static_cast<std::uint64_t>(candidate.width) * candidate.height;
            // With a fixed input-size canvas, allocated dimensions are not an
            // objective: every method receives the same budget.  Among
            // equal-scale certified layouts retain the phase/placement with
            // the most covered samples.  In ordinary scalable packing, keep
            // the minimum cropped rectangle objective.
            const std::uint64_t coverage_penalty =
                has_scale_cap
                    ? std::numeric_limits<std::uint64_t>::max() -
                          candidate.validation.unique_covered_pixels
                    : 0;
            return std::tuple<double, std::uint64_t, std::uint64_t, int, int>(
                -candidate.texels_per_unit,
                coverage_penalty,
                allocated,
                candidate.width,
                candidate.height);
        };
        if (!best.feasible || score(packed) < score(best)) {
            best = std::move(packed);
        }
    };
    auto oracle = [&](double scale) {
        PackOptions options;
        options.resolution = resolution;
        options.gutter_px = gutter_px;
        options.texels_per_unit = scale;
        options.allow_quarter_turn_rotation = allow_quarter_turn_rotation;
        options.allow_free_rotation = allow_free_rotation;
        options.accept_pixel_rounded_chart_scales =
            packing_oracle == PackingOracle::XatlasCommonScale;
        PackResult packed = pack_with_xatlas(input, options);
        result.accumulated_packer_time_ms += packed.packer_time_ms;
        if (packed.feasible) {
            consider_packing(std::move(packed));
            return true;
        }
        if (result.packing.failure_reason.empty()) {
            result.packing = std::move(packed);
        }
        return false;
    };
    const auto run_rectangle_search = [&]() {
        // This discrete oracle is deliberately independent of xatlas.  Keep
        // it runnable even when xatlas cannot establish a feasible bracket or
        // every multi-start attempt returns malformed output.
        auto rectangle_oracle = [&](double scale) {
            PackOptions options;
            options.resolution = resolution;
            options.gutter_px = gutter_px;
            options.texels_per_unit = scale;
            options.allow_quarter_turn_rotation =
                allow_quarter_turn_rotation;
            options.allow_free_rotation = allow_free_rotation;
            PackResult packed = pack_with_integer_rectangles_multistart(
                input, options, multi_start_count);
                result.accumulated_packer_time_ms += packed.packer_time_ms;
                ++result.iterations;
                if (!packed.feasible) {
                    if (result.packing.failure_reason.empty()) {
                        result.packing = std::move(packed);
                    }
                    return false;
                }
            consider_packing(std::move(packed));
            return true;
        };
        double rectangle_upper =
            std::min(std::max(2.0 * area_bound, 1e-3), scale_cap);
        if (has_scale_cap && rectangle_oracle(rectangle_upper)) {
            return;
        }
        while (!has_scale_cap && rectangle_oracle(rectangle_upper)) {
            rectangle_upper *= 2.0;
            if (!std::isfinite(rectangle_upper) || rectangle_upper > 1e15) {
                break;
            }
        }
        double rectangle_lower = rectangle_upper * 0.5;
        int rectangle_bracket_steps = 0;
        while (rectangle_bracket_steps < kMaximumBracketSteps &&
               !rectangle_oracle(rectangle_lower)) {
            rectangle_lower *= 0.5;
            ++rectangle_bracket_steps;
        }
        if (rectangle_bracket_steps < kMaximumBracketSteps) {
            constexpr int kRectangleRefinementIterations = 18;
            for (int iteration = 0;
                 iteration < kRectangleRefinementIterations; ++iteration) {
                if ((rectangle_upper - rectangle_lower) <=
                    relative_tolerance *
                        std::max(1.0, rectangle_lower)) {
                    break;
                }
                const double midpoint =
                    0.5 * (rectangle_lower + rectangle_upper);
                if (rectangle_oracle(midpoint)) {
                    rectangle_lower = midpoint;
                } else {
                    rectangle_upper = midpoint;
                }
            }
        }
    };
    const auto run_unbounded_xatlas_search = [&]() {
        auto unbounded_oracle = [&](double scale) {
            PackOptions options;
            options.resolution = resolution;
            options.gutter_px = gutter_px;
            options.texels_per_unit = scale;
            options.allow_quarter_turn_rotation =
                allow_quarter_turn_rotation;
            options.allow_free_rotation = allow_free_rotation;
            options.pack_unbounded_single_atlas = true;
            PackResult packed = pack_with_xatlas_multistart(
                input, options, multi_start_count);
            result.accumulated_packer_time_ms += packed.packer_time_ms;
            ++result.iterations;
            if (!packed.feasible) {
                return false;
            }
            consider_packing(std::move(packed));
            return true;
        };
        double unbounded_upper =
            std::min(std::max(2.0 * area_bound, 1e-3), scale_cap);
        if (has_scale_cap && unbounded_oracle(unbounded_upper)) {
            return;
        }
        while (!has_scale_cap && unbounded_oracle(unbounded_upper)) {
            unbounded_upper *= 2.0;
            if (!std::isfinite(unbounded_upper) || unbounded_upper > 1e15) {
                break;
            }
        }
        double unbounded_lower = unbounded_upper * 0.5;
        int bracket_steps = 0;
        while (bracket_steps < kMaximumBracketSteps &&
               !unbounded_oracle(unbounded_lower)) {
            unbounded_lower *= 0.5;
            ++bracket_steps;
        }
        if (bracket_steps < kMaximumBracketSteps) {
            constexpr int kUnboundedRefinementIterations = 14;
            for (int iteration = 0;
                 iteration < kUnboundedRefinementIterations; ++iteration) {
                if ((unbounded_upper - unbounded_lower) <=
                    relative_tolerance *
                        std::max(1.0, unbounded_lower)) {
                    break;
                }
                const double midpoint =
                    0.5 * (unbounded_lower + unbounded_upper);
                if (unbounded_oracle(midpoint)) {
                    unbounded_lower = midpoint;
                } else {
                    unbounded_upper = midpoint;
                }
            }
        }
    };
    const auto run_silhouette_search = [&]() {
        if (!best.feasible) {
            return;
        }
        // Contact-candidate silhouette placement is quadratic in chart count.
        // On heavily fragmented production meshes, thousands of micro-charts
        // make repeated scale probes disproportionately expensive while the
        // rectangle search above is already certified and usually dominates
        // the layout. Preserve silhouette nesting for the regime where it is
        // useful, and keep a bounded coarse-to-fine path for extreme inputs.
        if (input.chart_count > kMaximumSilhouetteChartCount) {
            return;
        }
        const double seed_scale = best.texels_per_unit;
        auto silhouette_oracle = [&](double scale, int& packed_width,
                                     int& packed_height) {
            PackOptions options;
            options.resolution = resolution;
            options.gutter_px = gutter_px;
            options.texels_per_unit = scale;
            options.allow_quarter_turn_rotation =
                allow_quarter_turn_rotation;
            options.allow_free_rotation = allow_free_rotation;
            PackResult packed;
            try {
                packed = pack_with_raster_silhouettes_multistart(
                    input, options, multi_start_count);
            } catch (const std::runtime_error&) {
                ++result.iterations;
                return false;
            }
            result.accumulated_packer_time_ms += packed.packer_time_ms;
            ++result.iterations;
            if (!packed.feasible) {
                return false;
            }
            packed_width = packed.width;
            packed_height = packed.height;
            consider_packing(std::move(packed));
            return true;
        };

        double lower = seed_scale;
        int lower_width = 0;
        int lower_height = 0;
        if (!silhouette_oracle(lower, lower_width, lower_height)) {
            constexpr std::array<double, 3> kFallbackFractions{0.98, 0.95,
                                                                0.90};
            bool recovered = false;
            for (const double fraction : kFallbackFractions) {
                lower = seed_scale * fraction;
                if (silhouette_oracle(lower, lower_width, lower_height)) {
                    recovered = true;
                    break;
                }
            }
            if (!recovered) {
                return;
            }
        }

        const double compact_factor = std::min(
            static_cast<double>(resolution) /
                static_cast<double>(std::max(1, lower_width)),
            static_cast<double>(resolution) /
                static_cast<double>(std::max(1, lower_height)));
        double upper = std::min(
            lower * std::max(1.02, 1.02 * compact_factor), scale_cap);
        if (upper <= lower * (1.0 + relative_tolerance)) {
            return;
        }
        int ignored_width = 0;
        int ignored_height = 0;
        constexpr int kExpansionSteps = 4;
        int expansion = 0;
        while (expansion < kExpansionSteps &&
               silhouette_oracle(upper, ignored_width, ignored_height)) {
            lower = upper;
            lower_width = ignored_width;
            lower_height = ignored_height;
            const double expanded = std::min(upper * 1.05, scale_cap);
            if (expanded <= upper * (1.0 + relative_tolerance)) {
                break;
            }
            upper = expanded;
            ++expansion;
        }
        constexpr int kRefinementSteps = 8;
        for (int iteration = 0; iteration < kRefinementSteps; ++iteration) {
            if ((upper - lower) <=
                relative_tolerance * std::max(1.0, lower)) {
                break;
            }
            const double midpoint = 0.5 * (lower + upper);
            if (silhouette_oracle(midpoint, ignored_width,
                                  ignored_height)) {
                lower = midpoint;
            } else {
                upper = midpoint;
            }
        }
    };

    const auto run_paper_reference_search = [&](PaperReferenceKind kind) {
        auto reference_oracle = [&](double scale) {
            PackOptions options;
            options.resolution = resolution;
            options.gutter_px = gutter_px;
            options.texels_per_unit = scale;
            options.allow_quarter_turn_rotation =
                allow_quarter_turn_rotation;
            options.allow_free_rotation = allow_free_rotation;
            PackResult packed = pack_paper_reference(input, options, kind);
            result.accumulated_packer_time_ms += packed.packer_time_ms;
            ++result.iterations;
            if (!packed.feasible) {
                return false;
            }
            // In the uncapped fixed-budget protocol, apply the same uniform
            // fill-to-canvas normalization used by every other method. This
            // preserves the reference method's chart shapes, rotations, and
            // relative scales; only the common sampling scale changes. With
            // the texture-size cap present, consider_packing never inflates.
            consider_packing(std::move(packed));
            return true;
        };
        double reference_upper =
            std::min(std::max(2.0 * area_bound, 1e-3), scale_cap);
        if (has_scale_cap && reference_oracle(reference_upper)) {
            return;
        }
        while (!has_scale_cap && reference_oracle(reference_upper)) {
            reference_upper *= 2.0;
            if (!std::isfinite(reference_upper) || reference_upper > 1e15) {
                break;
            }
        }
        double reference_lower = reference_upper * 0.5;
        int bracket_steps = 0;
        while (bracket_steps < kMaximumBracketSteps &&
               !reference_oracle(reference_lower)) {
            reference_lower *= 0.5;
            ++bracket_steps;
        }
        if (bracket_steps == kMaximumBracketSteps) {
            return;
        }
        for (int iteration = 0; iteration < max_iterations; ++iteration) {
            if ((reference_upper - reference_lower) <=
                relative_tolerance * std::max(1.0, reference_lower)) {
                break;
            }
            const double midpoint =
                0.5 * (reference_lower + reference_upper);
            if (reference_oracle(midpoint)) {
                reference_lower = midpoint;
            } else {
                reference_upper = midpoint;
            }
        }
    };

    if (input.discrete_scale_steps > 0) {
        if (!has_scale_cap) {
            throw std::invalid_argument(
                "A discrete paper scale grid requires an input-size scale cap");
        }
        if (packing_oracle == PackingOracle::XatlasOnly) {
            throw std::invalid_argument(
                "The paper L2 protocol requires xatlas-common; native xatlas "
                "does not expose the requested common scale grid");
        }
        if (run_unbounded_xatlas) {
            throw std::invalid_argument(
                "Unbounded xatlas packing is incompatible with the fixed-atlas "
                "paper L2 protocol");
        }

        // No layout can exceed the continuous area bound, irrespective of the
        // packing heuristic. Start the paper grid at that certified upper step
        // instead of evaluating provably impossible full-scale candidates.
        // QualityEnsemble contains xatlas' pixel-rounded common-scale path.
        // Its certified effective chart scale can exceed the continuous
        // source-area proxy, so that proxy is not a sound upper bound for the
        // union oracle.  Search the complete no-upscaling grid; 64 steps is
        // bounded and guarantees the ensemble cannot miss a constituent's
        // certified scale.
        const double discrete_upper =
            packing_oracle == PackingOracle::QualityEnsemble
                ? scale_cap
                : std::min(area_bound, scale_cap);
        const int first_discrete_step = std::clamp(
            static_cast<int>(std::floor(
                input.discrete_scale_steps * discrete_upper / scale_cap +
                1e-12)),
            1, input.discrete_scale_steps);
        const bool adaptive_integer_starts =
            (packing_oracle == PackingOracle::IntegerOnly ||
             packing_oracle == PackingOracle::QualityEnsemble) &&
            multi_start_count > 4;
        const int integer_probe_starts =
            adaptive_integer_starts ? 4 : multi_start_count;
        for (int step = first_discrete_step; step >= 1; --step) {
            const double scale =
                scale_cap * static_cast<double>(step) /
                static_cast<double>(input.discrete_scale_steps);
            PackOptions options;
            options.resolution = resolution;
            options.gutter_px = gutter_px;
            options.texels_per_unit = scale;
            options.allow_quarter_turn_rotation =
                allow_quarter_turn_rotation;
            options.allow_free_rotation = allow_free_rotation;
            bool feasible_at_step = false;
            const auto submit = [&](PackResult packed,
                                    bool exact_reference = false) {
                result.accumulated_packer_time_ms += packed.packer_time_ms;
                ++result.iterations;
                if (packed.feasible) {
                    // Paper-reference packers may internally shrink a
                    // requested scale to fit.  Such a layout is useful as a
                    // candidate, but it does not prove this grid step
                    // feasible and must not stop the descending search before
                    // another constituent reaches a higher preserved scale.
                    feasible_at_step =
                        feasible_at_step ||
                        packed.texels_per_unit +
                                1e-9 * std::max(1.0, scale) >=
                            scale;
                    consider_packing(std::move(packed), !exact_reference);
                } else if (result.packing.failure_reason.empty()) {
                    result.packing = std::move(packed);
                }
            };

            if (packing_oracle == PackingOracle::XatlasCommonScale ||
                packing_oracle == PackingOracle::QualityEnsemble ||
                packing_oracle == PackingOracle::Hybrid) {
                options.accept_pixel_rounded_chart_scales = true;
                const int xatlas_start_count =
                    packing_oracle == PackingOracle::QualityEnsemble
                        ? 1
                        : multi_start_count;
                submit(pack_with_xatlas_multistart(
                    input, options, xatlas_start_count));
                options.accept_pixel_rounded_chart_scales = false;
            }
            if (packing_oracle == PackingOracle::IntegerOnly ||
                packing_oracle == PackingOracle::QualityEnsemble ||
                packing_oracle == PackingOracle::Hybrid) {
                submit(pack_with_integer_rectangles_multistart(
                    input, options, integer_probe_starts));
                if (run_silhouette_compaction &&
                    input.chart_count <= kMaximumSilhouetteChartCount) {
                    try {
                        submit(pack_with_raster_silhouettes_multistart(
                            input, options, integer_probe_starts));
                    } catch (const std::runtime_error&) {
                        ++result.iterations;
                    }
                }
            }
            if (packing_oracle == PackingOracle::QualityEnsemble) {
                submit(pack_paper_reference(
                           input, options, PaperReferenceKind::Chameleon),
                       true);
                submit(pack_paper_reference(
                           input, options, PaperReferenceKind::FastAtlas),
                       true);
            }
            if (packing_oracle == PackingOracle::ChameleonReference) {
                submit(pack_paper_reference(
                           input, options, PaperReferenceKind::Chameleon),
                       true);
            } else if (packing_oracle ==
                       PackingOracle::FastAtlasOfficialShaderPort) {
                submit(pack_paper_reference(
                           input, options, PaperReferenceKind::FastAtlas),
                       true);
            } else if (packing_oracle ==
                       PackingOracle::TabiInspiredProxy) {
                submit(pack_paper_reference(
                           input, options, PaperReferenceKind::TabiProxy),
                       true);
            } else if (packing_oracle == PackingOracle::TabiCpuPort) {
                submit(pack_paper_reference(
                           input, options, PaperReferenceKind::TabiCpu),
                       true);
            }

            // Four starts cheaply locate the first feasible paper-grid step.
            // If the caller permits more starts, spend them only at that step
            // and a small recovery window immediately above it. This preserves
            // the observed expanded-order quality gains without paying for all
            // eight orders at every provably or heuristically failed scale.
            if (feasible_at_step && adaptive_integer_starts) {
                constexpr int kAdaptiveRecoverySteps = 4;
                const int recovery_first = std::min(
                    first_discrete_step, step + kAdaptiveRecoverySteps);
                for (int recovery_step = recovery_first;
                     recovery_step >= step; --recovery_step) {
                    PackOptions recovery_options = options;
                    recovery_options.texels_per_unit =
                        scale_cap * static_cast<double>(recovery_step) /
                        static_cast<double>(input.discrete_scale_steps);
                    submit(pack_with_integer_rectangles_multistart(
                        input, recovery_options, multi_start_count));
                    if (run_silhouette_compaction &&
                        input.chart_count <= kMaximumSilhouetteChartCount) {
                        try {
                            submit(pack_with_raster_silhouettes_multistart(
                                input, recovery_options, multi_start_count));
                        } catch (const std::runtime_error&) {
                            ++result.iterations;
                        }
                    }
                }
            }

            if (feasible_at_step &&
                packing_oracle !=
                    PackingOracle::FastAtlasOfficialShaderPort) {
                break;
            }
        }
        if (best.feasible) {
            result.found_feasible = true;
            result.max_common_texel_scale = best.texels_per_unit;
            result.packing = std::move(best);
        }
        return result;
    }

    if (packing_oracle == PackingOracle::XatlasOnly) {
        if (has_scale_cap) {
            throw std::invalid_argument(
                "The paper L2 protocol requires xatlas-common; native xatlas "
                "estimates per-chart scales independently");
        }
        PackOptions options;
        options.resolution = resolution;
        options.gutter_px = gutter_px;
        options.allow_quarter_turn_rotation = allow_quarter_turn_rotation;
        options.allow_free_rotation = allow_free_rotation;
        options.estimate_texels_per_unit = true;
        options.keep_native_chart_scales = true;
        PackResult packed = pack_with_xatlas_multistart(
            input, options, multi_start_count);
        result.accumulated_packer_time_ms += packed.packer_time_ms;
        ++result.iterations;
        if (!packed.feasible) {
            result.packing = packed;
        }
        consider_packing(std::move(packed));
        if (best.feasible) {
            result.found_feasible = true;
            result.max_common_texel_scale = best.texels_per_unit;
            result.packing = std::move(best);
        }
        return result;
    }
    if (packing_oracle == PackingOracle::QualityEnsemble) {
        // Fixed-budget mode removes the source-density cap and therefore uses
        // continuous scale searches.  Evaluate the same certified constituent
        // packers as the discrete texture-size ensemble, then retain the
        // greatest feasible common scale (with the usual coverage/layout tie
        // breaks).  Recursive calls use concrete oracles, so this cannot
        // recurse back into QualityEnsemble.
        constexpr std::array<PackingOracle, 6> kConstituents{
            PackingOracle::XatlasCommonScale,
            PackingOracle::IntegerOnly,
            PackingOracle::ChameleonReference,
            PackingOracle::FastAtlasOfficialShaderPort,
            PackingOracle::ChameleonLockedRepack,
            PackingOracle::FastAtlasLockedRepack};
        for (const PackingOracle constituent : kConstituents) {
            MaxScaleResult candidate = find_max_common_texel_scale(
                input, resolution, gutter_px, relative_tolerance,
                max_iterations, allow_quarter_turn_rotation,
                multi_start_count, allow_free_rotation, constituent,
                run_unbounded_xatlas, run_silhouette_compaction);
            result.accumulated_packer_time_ms +=
                candidate.accumulated_packer_time_ms;
            result.iterations += candidate.iterations;
            if (candidate.found_feasible) {
                // Each constituent already completed its own continuous
                // fill-to-budget search. Keep that certified output exactly.
                consider_packing(std::move(candidate.packing), false);
            }
        }
        if (best.feasible) {
            result.found_feasible = true;
            result.max_common_texel_scale = best.texels_per_unit;
            result.packing = std::move(best);
        }
        return result;
    }
    if (packing_oracle == PackingOracle::ChameleonLockedRepack ||
        packing_oracle == PackingOracle::FastAtlasLockedRepack) {
        const PackingOracle reference_oracle =
            packing_oracle == PackingOracle::ChameleonLockedRepack
                ? PackingOracle::ChameleonReference
                : PackingOracle::FastAtlasOfficialShaderPort;
        MaxScaleResult reference = find_max_common_texel_scale(
            input, resolution, gutter_px, relative_tolerance, max_iterations,
            allow_quarter_turn_rotation, 1, allow_free_rotation,
            reference_oracle, run_unbounded_xatlas, false);
        result.accumulated_packer_time_ms +=
            reference.accumulated_packer_time_ms;
        result.iterations += reference.iterations;
        if (reference.found_feasible) {
            const PackingInput oriented =
                lock_chart_orientations(input, reference.packing);
            consider_packing(reference.packing, false);
            MaxScaleResult repacked = find_max_common_texel_scale(
                oriented, resolution, gutter_px, relative_tolerance,
                max_iterations, false, multi_start_count, false,
                PackingOracle::IntegerOnly, false,
                run_silhouette_compaction);
            result.accumulated_packer_time_ms +=
                repacked.accumulated_packer_time_ms;
            result.iterations += repacked.iterations;
            if (repacked.found_feasible) {
                consider_packing(std::move(repacked.packing), false);
            }
        }
        if (best.feasible) {
            result.found_feasible = true;
            result.max_common_texel_scale = best.texels_per_unit;
            result.packing = std::move(best);
        } else if (!reference.packing.failure_reason.empty()) {
            result.packing = std::move(reference.packing);
        }
        return result;
    }
    if (packing_oracle == PackingOracle::IntegerOnly) {
        run_rectangle_search();
        if (run_silhouette_compaction) {
            run_silhouette_search();
        }
        if (best.feasible) {
            result.found_feasible = true;
            result.max_common_texel_scale = best.texels_per_unit;
            result.packing = std::move(best);
        }
        return result;
    }
    if (packing_oracle == PackingOracle::ChameleonReference ||
        packing_oracle == PackingOracle::FastAtlasOfficialShaderPort ||
        packing_oracle == PackingOracle::TabiCpuPort ||
        packing_oracle == PackingOracle::TabiInspiredProxy) {
        const PaperReferenceKind kind =
            packing_oracle == PackingOracle::ChameleonReference
                ? PaperReferenceKind::Chameleon
                : (packing_oracle ==
                           PackingOracle::FastAtlasOfficialShaderPort
                       ? PaperReferenceKind::FastAtlas
                       : (packing_oracle == PackingOracle::TabiCpuPort
                              ? PaperReferenceKind::TabiCpu
                              : PaperReferenceKind::TabiProxy));
        run_paper_reference_search(kind);
        if (best.feasible) {
            result.found_feasible = true;
            result.max_common_texel_scale = best.texels_per_unit;
            result.packing = std::move(best);
        }
        return result;
    }

    // Establish a numerically useful bracket by descending from an area-based
    // upper bound. Starting near zero is unreliable because xatlas stores UVs
    // as floats and sub-pixel triangles lose relative scale precision.
    if (has_scale_cap && oracle(upper)) {
        result.found_feasible = true;
        result.max_common_texel_scale = best.texels_per_unit;
        result.packing = std::move(best);
        return result;
    }
    while (!has_scale_cap && oracle(upper)) {
        upper *= 2.0;
        if (!std::isfinite(upper) || upper > 1e15) {
            throw std::runtime_error("Unable to establish an infeasible scale bound");
        }
    }
    double lower = upper * 0.5;
    int bracket_step = 0;
    while (bracket_step < kMaximumBracketSteps && !oracle(lower)) {
        lower *= 0.5;
        ++bracket_step;
    }
    if (bracket_step == kMaximumBracketSteps) {
        if (packing_oracle == PackingOracle::Hybrid) {
            run_rectangle_search();
        }
        if (run_unbounded_xatlas) {
            run_unbounded_xatlas_search();
        }
        if (run_silhouette_compaction) {
            run_silhouette_search();
        }
        if (best.feasible) {
            result.found_feasible = true;
            result.max_common_texel_scale = best.texels_per_unit;
            result.packing = std::move(best);
        }
        return result;
    }

    const ScalarSearchResult search = maximize_monotonic_feasible(
        oracle, lower, upper, relative_tolerance, max_iterations);
    result.found_feasible = search.found_feasible;
    result.max_common_texel_scale = search.value;
    result.iterations += search.iterations;
    if (search.found_feasible) {
        auto multistart_oracle = [&](double scale) {
            PackOptions options;
            options.resolution = resolution;
            options.gutter_px = gutter_px;
            options.texels_per_unit = scale;
            options.allow_quarter_turn_rotation =
                allow_quarter_turn_rotation;
            options.allow_free_rotation = allow_free_rotation;
            options.accept_pixel_rounded_chart_scales =
                packing_oracle == PackingOracle::XatlasCommonScale;
            PackResult packed = pack_with_xatlas_multistart(
                input, options, multi_start_count);
            result.accumulated_packer_time_ms += packed.packer_time_ms;
            ++result.iterations;
            if (!packed.feasible) {
                return false;
            }
            consider_packing(std::move(packed));
            return true;
        };

        // The fixed xatlas heuristic is not actually monotone: a chart order
        // can fail at one scale and succeed at a larger one.  The fast search
        // above still supplies a certified lower bound.  When that bound is
        // suspiciously far below the continuous area limit, sweep downward
        // from that limit with deterministic multi-start packing, then refine
        // the recovered interval.  Every accepted result remains independently
        // raster-certified; this only avoids treating one heuristic failure as
        // a mathematical upper bound.
        const bool multistart_seed_feasible = multistart_oracle(search.value);
        const double recovery_limit = std::min(area_bound, scale_cap);
        if (multistart_seed_feasible && search.value < 0.9 * recovery_limit) {
            constexpr std::array<double, 8> kAreaFractions{
                0.98, 0.90, 0.82, 0.74, 0.66, 0.58, 0.50, 0.42};
            double recovered_lower = search.value;
            double recovered_upper = recovery_limit;
            bool recovered = false;
            if (has_scale_cap &&
                recovery_limit > search.value * (1.0 + relative_tolerance) &&
                multistart_oracle(recovery_limit)) {
                recovered_lower = recovery_limit;
                recovered = true;
            }
            for (const double fraction : kAreaFractions) {
                if (recovered_lower >= recovery_limit) {
                    break;
                }
                const double candidate = fraction * recovery_limit;
                if (candidate <= search.value * (1.0 + relative_tolerance)) {
                    break;
                }
                if (multistart_oracle(candidate)) {
                    recovered_lower = candidate;
                    recovered = true;
                    break;
                }
                recovered_upper = candidate;
            }
            if (recovered) {
                constexpr int kRecoveryRefinementIterations = 8;
                for (int iteration = 0;
                     iteration < kRecoveryRefinementIterations; ++iteration) {
                    if ((recovered_upper - recovered_lower) <=
                        relative_tolerance * std::max(1.0, recovered_lower)) {
                        break;
                    }
                    const double midpoint =
                        0.5 * (recovered_lower + recovered_upper);
                    if (multistart_oracle(midpoint)) {
                        recovered_lower = midpoint;
                    } else {
                        recovered_upper = midpoint;
                    }
                }
            }
        }

    }
    // A discrete MaxRects-style fallback treats every chart footprint as an
    // integer padded rectangle. It is conservative compared with polygon
    // nesting, but remains available regardless of the xatlas outcome.
    if (run_unbounded_xatlas) {
        run_unbounded_xatlas_search();
    }
    if (packing_oracle == PackingOracle::Hybrid) {
        run_rectangle_search();
    }
    if (run_silhouette_compaction) {
        run_silhouette_search();
    }
    if (best.feasible) {
        result.found_feasible = true;
        result.max_common_texel_scale = best.texels_per_unit;
        result.packing = std::move(best);
    }
    return result;
}

}  // namespace sharedatlas
