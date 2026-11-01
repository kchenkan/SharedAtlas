#include "sharedatlas/reuse.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#include <nlohmann/json.hpp>

namespace sharedatlas {
namespace {

std::unordered_map<int, int> global_to_local(const MeshComponent& component) {
    std::unordered_map<int, int> result;
    result.reserve(component.vertices.size());
    for (std::size_t local = 0; local < component.vertices.size(); ++local) {
        result.emplace(component.vertices[local], static_cast<int>(local));
    }
    return result;
}

int corresponding_canonical_corner(const Mesh& mesh,
                                   const MeshComponent& canonical,
                                   const MeshComponent& member_component,
                                   const RepeatMember& member,
                                   std::size_t member_face_local,
                                   int member_corner) {
    const auto member_local = global_to_local(member_component);
    const int member_face_global = member_component.faces.at(member_face_local);
    const int canonical_face_local = member.face_to_canonical.at(member_face_local);
    const int canonical_face_global =
        canonical.faces.at(static_cast<std::size_t>(canonical_face_local));
    const Triangle& physical_face =
        mesh.triangles.at(static_cast<std::size_t>(member_face_global));
    const Triangle& canonical_face =
        mesh.triangles.at(static_cast<std::size_t>(canonical_face_global));
    const int member_vertex_global =
        physical_face.position_indices.at(static_cast<std::size_t>(member_corner));
    const int member_vertex_local = member_local.at(member_vertex_global);
    const int canonical_vertex_local =
        member.vertex_to_canonical.at(static_cast<std::size_t>(member_vertex_local));
    const int canonical_vertex_global =
        canonical.vertices.at(static_cast<std::size_t>(canonical_vertex_local));
    for (int corner = 0; corner < 3; ++corner) {
        if (canonical_face.position_indices[static_cast<std::size_t>(corner)] ==
            canonical_vertex_global) {
            return corner;
        }
    }
    throw std::logic_error("Validated repeat map has no canonical face corner");
}

bool finite_face(const FinalUvFace& face) {
    for (const Eigen::Vector2d& uv : face.pixel_uv) {
        if (!uv.allFinite()) {
            return false;
        }
    }
    return true;
}

const char* reuse_permission_name(ReusePermission permission) {
    switch (permission) {
        case ReusePermission::MustShare:
            return "must_share";
        case ReusePermission::MayShare:
            return "may_share";
        case ReusePermission::MustBeUnique:
            return "must_be_unique";
    }
    return "unknown";
}

}  // namespace

std::vector<bool> default_share_decisions(const RepeatModel& repeats) {
    std::vector<bool> decisions;
    decisions.reserve(repeats.groups.size());
    for (const RepeatGroup& group : repeats.groups) {
        decisions.push_back(group.permission != ReusePermission::MustBeUnique);
    }
    return decisions;
}

ReusePackingContext prepare_reuse_packing(const Mesh& mesh,
                                          const RepeatModel& repeats,
                                          const std::vector<bool>& share_decisions,
                                          bool normalize_chart_areas) {
    ReusePackingContext context;
    context.shared_repeat_groups =
        share_decisions.empty() ? default_share_decisions(repeats) : share_decisions;
    if (context.shared_repeat_groups.size() != repeats.groups.size()) {
        throw std::invalid_argument("Share-decision count does not match repeat groups");
    }
    for (std::size_t group_index = 0; group_index < repeats.groups.size();
         ++group_index) {
        const ReusePermission permission = repeats.groups[group_index].permission;
        if (permission == ReusePermission::MustShare &&
            !context.shared_repeat_groups[group_index]) {
            throw std::invalid_argument("A must_share repeat group cannot be unshared");
        }
        if (permission == ReusePermission::MustBeUnique &&
            context.shared_repeat_groups[group_index]) {
            throw std::invalid_argument(
                "A must_be_unique repeat group cannot be shared");
        }
    }
    // Canonical UV inheritance is part of the share decision. An unshared
    // may-share group must keep its own input UVs; otherwise the optimizer
    // cannot compare sharing against the original artist parameterization.
    context.physical_mesh = transfer_canonical_uvs(
        mesh, repeats, context.shared_repeat_groups);
    context.physical_topology = extract_uv_charts(context.physical_mesh);
    context.physical_chart_count = context.physical_topology.chart_count;
    context.representative_face_for_physical_face.resize(mesh.triangles.size());
    context.representative_corner_for_physical_corner.resize(mesh.triangles.size());
    std::vector<bool> include_face(mesh.triangles.size(), true);
    for (std::size_t face = 0; face < mesh.triangles.size(); ++face) {
        context.representative_face_for_physical_face[face] = static_cast<int>(face);
        context.representative_corner_for_physical_corner[face] = {0, 1, 2};
    }

    for (std::size_t group_index = 0; group_index < repeats.groups.size();
         ++group_index) {
        const RepeatGroup& group = repeats.groups[group_index];
        if (!context.shared_repeat_groups[group_index]) {
            continue;
        }
        const MeshComponent& canonical = repeats.components.at(
            static_cast<std::size_t>(group.canonical_component_id));
        for (const RepeatMember& member : group.members) {
            const MeshComponent& physical =
                repeats.components.at(static_cast<std::size_t>(member.component_id));
            for (std::size_t local_face = 0; local_face < physical.faces.size();
                 ++local_face) {
                const int physical_face = physical.faces[local_face];
                const int canonical_face = canonical.faces.at(
                    static_cast<std::size_t>(member.face_to_canonical[local_face]));
                include_face.at(static_cast<std::size_t>(physical_face)) = false;
                context.representative_face_for_physical_face.at(
                    static_cast<std::size_t>(physical_face)) = canonical_face;
                for (int corner = 0; corner < 3; ++corner) {
                    context.representative_corner_for_physical_corner.at(
                        static_cast<std::size_t>(physical_face))
                        [static_cast<std::size_t>(corner)] =
                        corresponding_canonical_corner(
                            context.physical_mesh, canonical, physical, member,
                            local_face, corner);
                }
            }
        }
    }

    Mesh canonical_mesh;
    canonical_mesh.positions = context.physical_mesh.positions;
    canonical_mesh.texcoords = context.physical_mesh.texcoords;
    canonical_mesh.source_name = context.physical_mesh.source_name;
    std::vector<int> canonical_face_to_physical;
    for (std::size_t face = 0; face < include_face.size(); ++face) {
        if (include_face[face]) {
            canonical_mesh.triangles.push_back(context.physical_mesh.triangles[face]);
            canonical_face_to_physical.push_back(static_cast<int>(face));
        }
    }
    if (canonical_mesh.triangles.empty()) {
        throw std::runtime_error("Canonical reuse selection contains no faces");
    }
    const ChartTopology canonical_topology = extract_uv_charts(canonical_mesh);
    context.canonical_packing_input =
        make_packing_input(canonical_mesh, canonical_topology,
                           normalize_chart_areas);
    for (std::size_t face = 0;
         face < context.canonical_packing_input.face_source_ids.size(); ++face) {
        context.canonical_packing_input.face_source_ids[face] =
            canonical_face_to_physical.at(face);
    }
    context.canonical_chart_count = canonical_topology.chart_count;
    context.reuse_factor = total_surface_area(context.physical_mesh) /
                           total_surface_area(canonical_mesh);
    return context;
}

FinalUvLayout transfer_packed_uvs(const ReusePackingContext& context,
                                  const PackResult& packing,
                                  int resolution) {
    if (!packing.feasible || resolution <= 0) {
        throw std::invalid_argument(
            "Packed UV transfer requires a feasible packing and positive resolution");
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    FinalUvLayout layout;
    layout.resolution = resolution;
    layout.atlas_width = packing.width > 0 ? packing.width : resolution;
    layout.atlas_height = packing.height > 0 ? packing.height : resolution;
    layout.faces.resize(context.physical_mesh.triangles.size());
    for (FinalUvFace& face : layout.faces) {
        for (Eigen::Vector2d& uv : face.pixel_uv) {
            uv = Eigen::Vector2d(nan, nan);
        }
    }

    for (const PackedTriangle& packed : packing.triangles) {
        if (packed.source_face_id < 0 ||
            packed.source_face_id >= static_cast<int>(layout.faces.size())) {
            throw std::runtime_error("Packed triangle has an invalid physical source face");
        }
        FinalUvFace& face =
            layout.faces.at(static_cast<std::size_t>(packed.source_face_id));
        if (finite_face(face)) {
            throw std::runtime_error("Packing produced a duplicate source face");
        }
        face.pixel_uv = packed.vertices;
        face.canonical_face_id = packed.source_face_id;
        face.canonical_chart_id = packed.chart_id;
    }

    for (std::size_t physical_face = 0; physical_face < layout.faces.size();
         ++physical_face) {
        FinalUvFace& physical_uv = layout.faces[physical_face];
        if (finite_face(physical_uv)) {
            continue;
        }
        const int representative_face =
            context.representative_face_for_physical_face.at(physical_face);
        const FinalUvFace& representative_uv =
            layout.faces.at(static_cast<std::size_t>(representative_face));
        if (!finite_face(representative_uv)) {
            throw std::runtime_error(
                "Canonical face was not present in the packed representatives");
        }
        physical_uv.canonical_face_id = representative_uv.canonical_face_id;
        physical_uv.canonical_chart_id = representative_uv.canonical_chart_id;
        for (int corner = 0; corner < 3; ++corner) {
            const int representative_corner =
                context.representative_corner_for_physical_corner.at(physical_face)
                    [static_cast<std::size_t>(corner)];
            physical_uv.pixel_uv[static_cast<std::size_t>(corner)] =
                representative_uv.pixel_uv[static_cast<std::size_t>(
                    representative_corner)];
        }
    }

    for (std::size_t face_index = 0; face_index < layout.faces.size(); ++face_index) {
        FinalUvFace& face = layout.faces[face_index];
        if (!finite_face(face)) {
            throw std::runtime_error("Physical face " + std::to_string(face_index) +
                                     " did not receive packed UV coordinates");
        }
        if (face.canonical_face_id < 0 || face.canonical_chart_id < 0) {
            throw std::runtime_error(
                "Physical face did not receive canonical UV provenance");
        }
        for (int corner = 0; corner < 3; ++corner) {
            const Eigen::Vector2d& pixel =
                face.pixel_uv[static_cast<std::size_t>(corner)];
            face.normalized_uv[static_cast<std::size_t>(corner)] =
                Eigen::Vector2d(pixel.x() / static_cast<double>(layout.atlas_width),
                                pixel.y() / static_cast<double>(layout.atlas_height));
        }
    }
    if (!validate_reuse_uv_consistency(layout, context)) {
        throw std::runtime_error("Transferred UVs violate exact reuse correspondence");
    }
    return layout;
}

bool validate_reuse_uv_consistency(const FinalUvLayout& layout,
                                   const ReusePackingContext& context,
                                   double tolerance) {
    if (layout.faces.size() !=
            context.representative_face_for_physical_face.size() ||
        layout.faces.size() !=
            context.representative_corner_for_physical_corner.size()) {
        return false;
    }
    for (std::size_t face = 0; face < layout.faces.size(); ++face) {
        const int representative_face =
            context.representative_face_for_physical_face[face];
        if (representative_face < 0 ||
            representative_face >= static_cast<int>(layout.faces.size())) {
            return false;
        }
        for (int corner = 0; corner < 3; ++corner) {
            const int representative_corner =
                context.representative_corner_for_physical_corner[face]
                    [static_cast<std::size_t>(corner)];
            if (representative_corner < 0 || representative_corner >= 3) {
                return false;
            }
            const Eigen::Vector2d difference =
                layout.faces[face].pixel_uv[static_cast<std::size_t>(corner)] -
                layout.faces[static_cast<std::size_t>(representative_face)]
                    .pixel_uv[static_cast<std::size_t>(representative_corner)];
            if (!difference.allFinite() || difference.norm() > tolerance) {
                return false;
            }
        }
    }
    return true;
}

namespace {

struct ChartQualityProfile {
    std::vector<double> weighted_l2_squared;
    std::vector<double> linf;
    std::vector<Eigen::Vector2d> minimum;
    std::vector<Eigen::Vector2d> maximum;
    double total_input_area = 0.0;
};

ChartQualityProfile build_chart_quality_profile(
    const Mesh& input_mesh, const ReusePackingContext& context,
    int input_resolution) {
    const PackingInput& input = context.canonical_packing_input;
    ChartQualityProfile profile;
    const std::size_t chart_count =
        static_cast<std::size_t>(input.chart_count);
    profile.weighted_l2_squared.assign(chart_count, 0.0);
    profile.linf.assign(chart_count, 0.0);
    profile.minimum.assign(
        chart_count,
        Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity()));
    profile.maximum.assign(
        chart_count,
        Eigen::Vector2d::Constant(-std::numeric_limits<double>::infinity()));

    for (std::size_t vertex = 0; vertex < input.vertices.size(); ++vertex) {
        const int chart = input.vertex_chart_ids.at(vertex);
        const Eigen::Vector2d uv = input.vertices[vertex].uv.cast<double>();
        profile.minimum.at(static_cast<std::size_t>(chart)) =
            profile.minimum.at(static_cast<std::size_t>(chart)).cwiseMin(uv);
        profile.maximum.at(static_cast<std::size_t>(chart)) =
            profile.maximum.at(static_cast<std::size_t>(chart)).cwiseMax(uv);
    }

    PackResult unit_packing;
    unit_packing.feasible = true;
    unit_packing.atlas_count = 1;
    unit_packing.width = input_resolution;
    unit_packing.height = input_resolution;
    unit_packing.triangles.reserve(input.face_chart_ids.size());
    std::unordered_map<int, int> representative_chart;
    representative_chart.reserve(input.face_chart_ids.size());
    for (std::size_t face = 0; face < input.face_chart_ids.size(); ++face) {
        PackedTriangle triangle;
        triangle.triangle_id = static_cast<int>(face);
        triangle.source_face_id = input.face_source_ids.at(face);
        triangle.chart_id = static_cast<int>(input.face_chart_ids.at(face));
        representative_chart.emplace(triangle.source_face_id,
                                     triangle.chart_id);
        for (int corner = 0; corner < 3; ++corner) {
            const std::uint32_t vertex =
                input.indices.at(face * 3 + static_cast<std::size_t>(corner));
            triangle.vertices[static_cast<std::size_t>(corner)] =
                static_cast<double>(input_resolution) *
                input.vertices.at(vertex).uv.cast<double>();
        }
        unit_packing.triangles.push_back(triangle);
    }
    const FinalUvLayout unit_layout =
        transfer_packed_uvs(context, unit_packing, input_resolution);
    const auto determinant = [](const Eigen::Vector2d& a,
                                const Eigen::Vector2d& b) {
        return a.x() * b.y() - a.y() * b.x();
    };
    for (std::size_t face = 0; face < input_mesh.triangles.size(); ++face) {
        const int representative =
            context.representative_face_for_physical_face.at(face);
        const auto chart_iterator = representative_chart.find(representative);
        if (chart_iterator == representative_chart.end()) {
            throw std::logic_error(
                "A physical face has no representative canonical chart");
        }
        const int chart = chart_iterator->second;
        const Triangle& triangle = input_mesh.triangles.at(face);
        std::array<Eigen::Vector2d, 3> source;
        for (int corner = 0; corner < 3; ++corner) {
            source[static_cast<std::size_t>(corner)] =
                static_cast<double>(input_resolution) *
                input_mesh.texcoords.at(
                    triangle.texcoord_indices[static_cast<std::size_t>(corner)]);
        }
        const auto& packed = unit_layout.faces.at(face).pixel_uv;
        const Eigen::Vector2d u1 = source[1] - source[0];
        const Eigen::Vector2d u2 = source[2] - source[0];
        const Eigen::Vector2d p1 = packed[1] - packed[0];
        const Eigen::Vector2d p2 = packed[2] - packed[0];
        const double input_det = determinant(u1, u2);
        const double packed_det = determinant(p1, p2);
        const double input_area = 0.5 * std::abs(input_det);
        if (input_area <= 1e-14 || std::abs(packed_det) <= 1e-14) {
            continue;
        }
        const double inverse_p00 = p2.y() / packed_det;
        const double inverse_p01 = -p2.x() / packed_det;
        const double inverse_p10 = -p1.y() / packed_det;
        const double inverse_p11 = p1.x() / packed_det;
        const double j00 = u1.x() * inverse_p00 + u2.x() * inverse_p10;
        const double j01 = u1.x() * inverse_p01 + u2.x() * inverse_p11;
        const double j10 = u1.y() * inverse_p00 + u2.y() * inverse_p10;
        const double j11 = u1.y() * inverse_p01 + u2.y() * inverse_p11;
        const double triangle_l2_squared =
            0.5 * (j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11);
        const double frobenius_squared = 2.0 * triangle_l2_squared;
        const double jacobian_det = j00 * j11 - j01 * j10;
        const double discriminant = std::max(
            0.0, frobenius_squared * frobenius_squared -
                     4.0 * jacobian_det * jacobian_det);
        const double sigma_max = std::sqrt(std::max(
            0.0, 0.5 * (frobenius_squared + std::sqrt(discriminant))));
        profile.weighted_l2_squared.at(static_cast<std::size_t>(chart)) +=
            triangle_l2_squared * input_area;
        profile.linf.at(static_cast<std::size_t>(chart)) = std::max(
            profile.linf.at(static_cast<std::size_t>(chart)), sigma_max);
        profile.total_input_area += input_area;
    }
    if (!(profile.total_input_area > 0.0)) {
        throw std::runtime_error(
            "Adaptive chart allocation found no non-degenerate triangles");
    }
    return profile;
}

std::uint64_t estimated_padded_chart_area(
    const ChartQualityProfile& profile, int chart, double relative_scale,
    int input_resolution, int gutter_px) {
    const Eigen::Vector2d extent =
        profile.maximum.at(static_cast<std::size_t>(chart)) -
        profile.minimum.at(static_cast<std::size_t>(chart));
    const int width = static_cast<int>(std::ceil(
                          extent.x() * input_resolution * relative_scale)) +
                      2 * gutter_px;
    const int height = static_cast<int>(std::ceil(
                           extent.y() * input_resolution * relative_scale)) +
                       2 * gutter_px;
    return static_cast<std::uint64_t>(std::max(1, width)) *
           static_cast<std::uint64_t>(std::max(1, height));
}

struct ScaleIncrement {
    double benefit_per_texel = 0.0;
    double benefit = 0.0;
    int chart = -1;
    int next_step = 0;
};

struct BetterScaleIncrement {
    bool operator()(const ScaleIncrement& left,
                    const ScaleIncrement& right) const {
        if (left.benefit_per_texel != right.benefit_per_texel) {
            return left.benefit_per_texel < right.benefit_per_texel;
        }
        if (left.benefit != right.benefit) {
            return left.benefit < right.benefit;
        }
        return left.chart > right.chart;
    }
};

struct AdaptiveScaleAssignment {
    std::vector<int> scale_steps;
    std::vector<double> chart_scales;
};

std::optional<AdaptiveScaleAssignment> build_adaptive_scale_assignment(
    const ChartQualityProfile& profile, int chart_count,
    const TextureQualityPackingOptions& options, int floor_step) {
    AdaptiveScaleAssignment assignment;
    assignment.scale_steps.assign(static_cast<std::size_t>(chart_count), 0);
    assignment.chart_scales.assign(static_cast<std::size_t>(chart_count), 0.0);
    double weighted_l2_squared = 0.0;
    for (int chart = 0; chart < chart_count; ++chart) {
        const double linf_required =
            profile.linf.at(static_cast<std::size_t>(chart)) /
            options.max_linf_stretch;
        const int linf_step = std::max(
            1, static_cast<int>(std::ceil(
                   linf_required * options.scale_steps - 1e-12)));
        const int step = std::max(floor_step, linf_step);
        if (step > options.scale_steps) {
            return std::nullopt;
        }
        assignment.scale_steps[static_cast<std::size_t>(chart)] = step;
        const double scale = static_cast<double>(step) / options.scale_steps;
        assignment.chart_scales[static_cast<std::size_t>(chart)] = scale;
        weighted_l2_squared +=
            profile.weighted_l2_squared.at(static_cast<std::size_t>(chart)) /
            (scale * scale);
    }

    std::priority_queue<ScaleIncrement, std::vector<ScaleIncrement>,
                        BetterScaleIncrement>
        increments;
    const auto add_increment = [&](int chart) {
        const int current =
            assignment.scale_steps.at(static_cast<std::size_t>(chart));
        if (current >= options.scale_steps) {
            return;
        }
        const double from = static_cast<double>(current) / options.scale_steps;
        const double to =
            static_cast<double>(current + 1) / options.scale_steps;
        const double weight =
            profile.weighted_l2_squared.at(static_cast<std::size_t>(chart));
        const double benefit =
            weight * (1.0 / (from * from) - 1.0 / (to * to));
        const std::uint64_t before = estimated_padded_chart_area(
            profile, chart, from, options.input_texture_resolution,
            options.gutter_px);
        const std::uint64_t after = estimated_padded_chart_area(
            profile, chart, to, options.input_texture_resolution,
            options.gutter_px);
        const double cost = static_cast<double>(
            std::max<std::uint64_t>(1, after - before));
        increments.push({benefit / cost, benefit, chart, current + 1});
    };
    for (int chart = 0; chart < chart_count; ++chart) {
        add_increment(chart);
    }
    const double maximum_weighted_l2 =
        options.max_l2_stretch * options.max_l2_stretch *
        profile.total_input_area;
    while (weighted_l2_squared > maximum_weighted_l2 + 1e-10 &&
           !increments.empty()) {
        const ScaleIncrement increment = increments.top();
        increments.pop();
        if (increment.next_step !=
            assignment.scale_steps.at(
                static_cast<std::size_t>(increment.chart)) +
                1) {
            continue;
        }
        assignment.scale_steps[static_cast<std::size_t>(increment.chart)] =
            increment.next_step;
        assignment.chart_scales[static_cast<std::size_t>(increment.chart)] =
            static_cast<double>(increment.next_step) / options.scale_steps;
        weighted_l2_squared -= increment.benefit;
        add_increment(increment.chart);
    }
    if (weighted_l2_squared > maximum_weighted_l2 + 1e-10) {
        return std::nullopt;
    }
    return assignment;
}

std::vector<int> adaptive_floor_steps(
    const TextureQualityPackingOptions& options) {
    const int minimum_step = std::max(
        1, static_cast<int>(std::ceil(
               options.minimum_input_texel_scale * options.scale_steps -
               1e-12)));
    // Once every chart is above the uniform L2 requirement, larger floors can
    // only add texels.  A four-step margin captures quantization and gutter
    // effects while avoiding obviously dominated seeds.
    const int quality_step = static_cast<int>(std::ceil(
        static_cast<double>(options.scale_steps) / options.max_l2_stretch));
    const int maximum_step = std::min(
        options.scale_steps,
        std::max(minimum_step, quality_step + std::min(4, options.scale_steps)));
    const int requested = std::max(1, options.adaptive_density_candidate_count);
    const int available = maximum_step - minimum_step + 1;
    const int count = std::min(requested, available);
    std::vector<int> result;
    result.reserve(static_cast<std::size_t>(count));
    if (count == 1) {
        result.push_back(minimum_step);
        return result;
    }
    for (int candidate = 0; candidate < count; ++candidate) {
        const double position =
            static_cast<double>(candidate) * (available - 1) / (count - 1);
        const int step = minimum_step + static_cast<int>(std::lround(position));
        if (result.empty() || result.back() != step) {
            result.push_back(step);
        }
    }
    return result;
}

}  // namespace

PaperStretchMetrics compute_paper_stretch(const Mesh& input_mesh,
                                          const FinalUvLayout& packed_layout,
                                          int input_resolution) {
    if (input_resolution <= 0 ||
        packed_layout.faces.size() != input_mesh.triangles.size()) {
        throw std::invalid_argument(
            "Paper stretch requires a positive input resolution and one packed "
            "triangle per input triangle");
    }
    double weighted_squared_stretch = 0.0;
    double total_input_area = 0.0;
    PaperStretchMetrics result;
    const auto determinant = [](const Eigen::Vector2d& a,
                                const Eigen::Vector2d& b) {
        return a.x() * b.y() - a.y() * b.x();
    };
    for (std::size_t face = 0; face < input_mesh.triangles.size(); ++face) {
        const Triangle& triangle = input_mesh.triangles[face];
        std::array<Eigen::Vector2d, 3> input_texels;
        for (int corner = 0; corner < 3; ++corner) {
            input_texels[static_cast<std::size_t>(corner)] =
                input_resolution *
                input_mesh.texcoords.at(
                    triangle.texcoord_indices[static_cast<std::size_t>(corner)]);
        }
        const auto& packed_texels = packed_layout.faces[face].pixel_uv;
        const Eigen::Vector2d u1 = input_texels[1] - input_texels[0];
        const Eigen::Vector2d u2 = input_texels[2] - input_texels[0];
        const Eigen::Vector2d p1 = packed_texels[1] - packed_texels[0];
        const Eigen::Vector2d p2 = packed_texels[2] - packed_texels[0];
        const double input_det = determinant(u1, u2);
        const double packed_det = determinant(p1, p2);
        const double input_area = 0.5 * std::abs(input_det);
        if (input_area <= 1e-14 || std::abs(packed_det) <= 1e-14) {
            ++result.degenerate_triangle_count;
            continue;
        }
        const double inverse_p00 = p2.y() / packed_det;
        const double inverse_p01 = -p2.x() / packed_det;
        const double inverse_p10 = -p1.y() / packed_det;
        const double inverse_p11 = p1.x() / packed_det;
        const double j00 = u1.x() * inverse_p00 + u2.x() * inverse_p10;
        const double j01 = u1.x() * inverse_p01 + u2.x() * inverse_p11;
        const double j10 = u1.y() * inverse_p00 + u2.y() * inverse_p10;
        const double j11 = u1.y() * inverse_p01 + u2.y() * inverse_p11;
        const double triangle_l2_squared =
            0.5 * (j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11);
        const double frobenius_squared = 2.0 * triangle_l2_squared;
        const double jacobian_det = j00 * j11 - j01 * j10;
        const double discriminant = std::max(
            0.0, frobenius_squared * frobenius_squared -
                     4.0 * jacobian_det * jacobian_det);
        const double sigma_max = std::sqrt(std::max(
            0.0, 0.5 * (frobenius_squared + std::sqrt(discriminant))));
        weighted_squared_stretch += triangle_l2_squared * input_area;
        total_input_area += input_area;
        result.linf = std::max(result.linf, sigma_max);
        ++result.evaluated_triangle_count;
    }
    if (!(total_input_area > 0.0)) {
        throw std::runtime_error(
            "Paper stretch could not evaluate any non-degenerate input triangle");
    }
    result.l2 = std::sqrt(weighted_squared_stretch / total_input_area);
    return result;
}

double compute_paper_l2_stretch(const Mesh& input_mesh,
                                const FinalUvLayout& packed_layout,
                                int input_resolution) {
    return compute_paper_stretch(input_mesh, packed_layout, input_resolution).l2;
}

TextureQualityPackingResult minimize_texture_area_with_quality(
    const Mesh& input_mesh, const ReusePackingContext& context,
    const TextureQualityPackingOptions& options) {
    if (options.atlas_resolution <= 0 ||
        options.input_texture_resolution <= 0 || options.gutter_px < 0 ||
        !(options.minimum_input_texel_scale > 0.0) ||
        (options.minimum_input_texel_scale > 1.0 &&
         !options.evaluate_minimum_scale_only) ||
        options.scale_steps <= 0 ||
        options.adaptive_density_candidate_count <= 0 ||
        (options.evaluate_adaptive_only && !options.adaptive_chart_scales) ||
        (options.evaluate_adaptive_only && options.evaluate_minimum_scale_only) ||
        !(options.max_l2_stretch >= 1.0) ||
        !(options.max_linf_stretch >= 1.0) ||
        !std::isfinite(options.max_l2_stretch) ||
        !std::isfinite(options.max_linf_stretch)) {
        throw std::invalid_argument(
            "Invalid fixed-quality texture packing options");
    }

    std::vector<double> relative_scales{options.minimum_input_texel_scale};
    if (!options.evaluate_minimum_scale_only) {
        const int first_step = std::max(
            1, static_cast<int>(std::ceil(
                   options.minimum_input_texel_scale * options.scale_steps -
                   1e-12)));
        for (int step = first_step; step <= options.scale_steps; ++step) {
            const double scale =
                static_cast<double>(step) / options.scale_steps;
            if (scale > relative_scales.back() + 1e-12) {
                relative_scales.push_back(scale);
            }
        }
    }

    TextureQualityPackingResult result;
    double accumulated_time_ms = 0.0;
    const auto score = [](const MaxScaleResult& scale,
                          const PaperStretchMetrics& stretch) {
        return std::tuple<std::uint64_t, double, double, double, int, int,
                          int>(
            static_cast<std::uint64_t>(scale.packing.width) *
                scale.packing.height,
            stretch.linf, stretch.l2, -scale.packing.validation.occupancy,
            std::max(scale.packing.width, scale.packing.height),
            scale.packing.width, scale.packing.height);
    };

    if (options.adaptive_chart_scales &&
        !options.evaluate_minimum_scale_only) {
        const ChartQualityProfile profile = build_chart_quality_profile(
            input_mesh, context, options.input_texture_resolution);
        std::vector<std::vector<int>> evaluated_assignments;
        for (const int floor_step : adaptive_floor_steps(options)) {
            const std::optional<AdaptiveScaleAssignment> assignment =
                build_adaptive_scale_assignment(
                    profile, context.canonical_chart_count, options,
                    floor_step);
            if (!assignment.has_value() ||
                std::find(evaluated_assignments.begin(),
                          evaluated_assignments.end(),
                          assignment->scale_steps) !=
                    evaluated_assignments.end()) {
                continue;
            }
            evaluated_assignments.push_back(assignment->scale_steps);
            const std::vector<double>& chart_scales =
                assignment->chart_scales;
            PackingInput adaptive_input = context.canonical_packing_input;
            for (std::size_t vertex = 0;
                 vertex < adaptive_input.vertices.size(); ++vertex) {
                const int chart = adaptive_input.vertex_chart_ids.at(vertex);
                adaptive_input.vertices[vertex].uv *=
                    chart_scales.at(static_cast<std::size_t>(chart));
            }
            MaxScaleResult attempt = pack_fixed_common_texel_scale(
                adaptive_input, options.atlas_resolution, options.gutter_px,
                static_cast<double>(options.input_texture_resolution),
                options.allow_quarter_turn_rotation,
                options.multi_start_count, options.allow_free_rotation,
                options.packing_oracle, options.run_unbounded_xatlas,
                options.run_silhouette_compaction);
            accumulated_time_ms += attempt.accumulated_packer_time_ms;
            ++result.evaluated_scale_count;
            if (attempt.found_feasible && attempt.packing.feasible &&
                attempt.packing.validation.valid) {
                const FinalUvLayout layout = transfer_packed_uvs(
                    context, attempt.packing, options.atlas_resolution);
                const PaperStretchMetrics stretch = compute_paper_stretch(
                    input_mesh, layout, options.input_texture_resolution);
                if (stretch.l2 <= options.max_l2_stretch + 1e-12 &&
                    stretch.linf <= options.max_linf_stretch + 1e-12) {
                    const auto [minimum_scale, maximum_scale] =
                        std::minmax_element(chart_scales.begin(),
                                            chart_scales.end());
                    attempt.max_common_texel_scale =
                        *minimum_scale * options.input_texture_resolution;
                    attempt.minimum_chart_texel_scale =
                        *minimum_scale * options.input_texture_resolution;
                    attempt.maximum_chart_texel_scale =
                        *maximum_scale * options.input_texture_resolution;
                    attempt.adaptive_chart_scales =
                        *minimum_scale + 1e-12 < *maximum_scale;
                    if (!result.found_feasible ||
                        score(attempt, stretch) <
                            score(result.scale, result.stretch)) {
                        result.found_feasible = true;
                        result.scale = std::move(attempt);
                        result.stretch = stretch;
                        result.canonical_chart_relative_scales = chart_scales;
                        result.adaptive_scaled_chart_count =
                            static_cast<int>(std::count_if(
                                chart_scales.begin(), chart_scales.end(),
                                [&](double scale) {
                                    return scale >
                                           options.minimum_input_texel_scale +
                                               1e-12;
                                }));
                        result.failure_reason.clear();
                    }
                }
            }
        }
    }

    if (!options.evaluate_adaptive_only) {
        for (const double relative_scale : relative_scales) {
            MaxScaleResult attempt = pack_fixed_common_texel_scale(
                context.canonical_packing_input, options.atlas_resolution,
                options.gutter_px,
                relative_scale * options.input_texture_resolution,
                options.allow_quarter_turn_rotation, options.multi_start_count,
                options.allow_free_rotation, options.packing_oracle,
                options.run_unbounded_xatlas,
                options.run_silhouette_compaction);
            accumulated_time_ms += attempt.accumulated_packer_time_ms;
            ++result.evaluated_scale_count;
            if (!attempt.found_feasible || !attempt.packing.feasible ||
                !attempt.packing.validation.valid) {
                if (!attempt.packing.failure_reason.empty()) {
                    result.failure_reason = attempt.packing.failure_reason;
                }
                continue;
            }
            const FinalUvLayout layout = transfer_packed_uvs(
                context, attempt.packing, options.atlas_resolution);
            const PaperStretchMetrics stretch = compute_paper_stretch(
                input_mesh, layout, options.input_texture_resolution);
            if (stretch.l2 > options.max_l2_stretch + 1e-12 ||
                stretch.linf > options.max_linf_stretch + 1e-12) {
                result.failure_reason =
                    "Packing exceeds the fixed paper L2/Linf quality limits";
                continue;
            }
            if (!result.found_feasible ||
                score(attempt, stretch) < score(result.scale, result.stretch)) {
                attempt.minimum_chart_texel_scale =
                    attempt.max_common_texel_scale;
                attempt.maximum_chart_texel_scale =
                    attempt.max_common_texel_scale;
                attempt.adaptive_chart_scales = false;
                result.found_feasible = true;
                result.scale = std::move(attempt);
                result.stretch = stretch;
                result.canonical_chart_relative_scales.clear();
                result.adaptive_scaled_chart_count = 0;
                result.failure_reason.clear();
            }
        }
    }
    if (result.found_feasible) {
        result.scale.accumulated_packer_time_ms = accumulated_time_ms;
    } else if (result.failure_reason.empty()) {
        result.failure_reason =
            "No input-relative scale up to one produced a quality-valid packing";
    }
    return result;
}

void write_final_uv_layout(const FinalUvLayout& layout,
                           const RepeatModel& repeats,
                           const std::string& mesh_id,
                           const std::filesystem::path& path,
                           const std::vector<bool>& share_decisions,
                           const std::vector<int>& merged_boundary_orbits,
                           const std::vector<int>& canonical_component_ids) {
    const std::vector<bool> selected =
        share_decisions.empty() ? default_share_decisions(repeats)
                                : share_decisions;
    if (selected.size() != repeats.groups.size()) {
        throw std::invalid_argument(
            "Share-decision count does not match final UV repeat groups");
    }
    const std::vector<int> canonical_components =
        canonical_component_ids.empty()
            ? default_repeat_canonical_components(repeats)
            : canonical_component_ids;
    if (canonical_components.size() != repeats.groups.size()) {
        throw std::invalid_argument(
            "Canonical-choice count does not match final UV repeat groups");
    }
    nlohmann::ordered_json json;
    json["mesh_id"] = mesh_id;
    json["resolution"] = layout.resolution;
    json["atlas_width"] = layout.atlas_width;
    json["atlas_height"] = layout.atlas_height;
    json["coordinate_space"] = "normalized_atlas_uv";
    json["merged_boundary_orbits"] = merged_boundary_orbits;
    json["faces"] = nlohmann::ordered_json::array();
    for (std::size_t face_index = 0; face_index < layout.faces.size(); ++face_index) {
        nlohmann::ordered_json uv = nlohmann::ordered_json::array();
        for (const Eigen::Vector2d& corner : layout.faces[face_index].normalized_uv) {
            uv.push_back({corner.x(), corner.y()});
        }
        json["faces"].push_back(
            {{"face", face_index},
             {"chart", layout.faces[face_index].canonical_chart_id},
             {"canonical_face",
              layout.faces[face_index].canonical_face_id},
             {"uv", std::move(uv)}});
    }
    json["repeat_groups"] = nlohmann::ordered_json::array();
    for (std::size_t group_index = 0; group_index < repeats.groups.size();
         ++group_index) {
        const RepeatGroup& group = repeats.groups[group_index];
        nlohmann::ordered_json members = nlohmann::ordered_json::array();
        std::vector<int> components{group.canonical_component_id};
        for (const RepeatMember& member : group.members) {
            components.push_back(member.component_id);
        }
        std::sort(components.begin(), components.end());
        for (const int component : components) {
            if (component != canonical_components[group_index]) {
                members.push_back(component);
            }
        }
        json["repeat_groups"].push_back(
            {{"id", group.id},
             {"canonical_component", canonical_components[group_index]},
             {"member_components", std::move(members)},
             {"permission", reuse_permission_name(group.permission)},
             {"shared", selected[group_index]}});
    }
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Unable to open final UV output: " + path.string());
    }
    output << json.dump(2) << '\n';
    if (!output) {
        throw std::runtime_error("Failed while writing final UV output: " +
                                 path.string());
    }
}

}  // namespace sharedatlas
