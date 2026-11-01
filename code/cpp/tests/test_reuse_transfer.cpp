#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <filesystem>

#include "sharedatlas/metrics.hpp"
#include "sharedatlas/reuse.hpp"

namespace {

std::filesystem::path fixture(const char* name) {
    return std::filesystem::path(SHAREDATLAS_SOURCE_DIR) / "data" / "synthetic" /
           name;
}

struct ReuseFixture {
    sharedatlas::Mesh mesh = sharedatlas::load_obj(fixture("four_squares.obj"));
    sharedatlas::RepeatModel repeats = sharedatlas::load_repeat_manifest(
        fixture("four_squares_repeats.json"), mesh);
    sharedatlas::ReusePackingContext context =
        sharedatlas::prepare_reuse_packing(mesh, repeats);
};

}  // namespace

TEST_CASE("Four exact copies produce one canonical packed chart") {
    const ReuseFixture data;
    REQUIRE(data.context.physical_chart_count == 4);
    REQUIRE(data.context.canonical_chart_count == 1);
    REQUIRE(data.context.canonical_packing_input.face_source_ids.size() == 2);
    REQUIRE(data.context.reuse_factor == Catch::Approx(4.0).margin(1e-12));
}

TEST_CASE("A may-share group can be packed as unique physical instances") {
    const ReuseFixture data;
    const auto unique = sharedatlas::prepare_reuse_packing(
        data.mesh, data.repeats, std::vector<bool>{false});
    REQUIRE(unique.shared_repeat_groups == std::vector<bool>{false});
    REQUIRE(unique.physical_chart_count == 4);
    REQUIRE(unique.canonical_chart_count == 4);
    REQUIRE(unique.reuse_factor == Catch::Approx(1.0).margin(1e-12));
    for (std::size_t face = 0;
         face < unique.representative_face_for_physical_face.size(); ++face) {
        REQUIRE(unique.representative_face_for_physical_face[face] ==
                static_cast<int>(face));
        REQUIRE(unique.physical_mesh.triangles[face].texcoord_indices ==
                data.mesh.triangles[face].texcoord_indices);
    }
}

TEST_CASE("Only shared repeat groups inherit canonical UVs") {
    const ReuseFixture data;
    const auto shared = sharedatlas::prepare_reuse_packing(
        data.mesh, data.repeats, std::vector<bool>{true});
    const auto unique = sharedatlas::prepare_reuse_packing(
        data.mesh, data.repeats, std::vector<bool>{false});

    REQUIRE(shared.physical_mesh.triangles[2].texcoord_indices ==
            data.mesh.triangles[0].texcoord_indices);
    REQUIRE(unique.physical_mesh.triangles[2].texcoord_indices ==
            data.mesh.triangles[2].texcoord_indices);
    REQUIRE(shared.physical_mesh.triangles[2].texcoord_indices !=
            unique.physical_mesh.triangles[2].texcoord_indices);
}

TEST_CASE("Independent repeated charts use proper rotations without reflection") {
    const auto mesh =
        sharedatlas::load_obj(fixture("four_split_rectangles.obj"));
    const auto repeats = sharedatlas::load_repeat_manifest(
        fixture("four_split_rectangles_repeats.json"), mesh);
    const auto unique = sharedatlas::prepare_reuse_packing(
        mesh, repeats, std::vector<bool>{false});
    const auto scale = sharedatlas::find_max_common_texel_scale(
        unique.canonical_packing_input, 128, 4);
    INFO(scale.packing.failure_reason);
    REQUIRE(scale.found_feasible);
    REQUIRE(scale.packing.validation.valid);
    for (const sharedatlas::PackedTriangle& triangle : scale.packing.triangles) {
        const Eigen::Vector2d first = triangle.vertices[1] - triangle.vertices[0];
        const Eigen::Vector2d second = triangle.vertices[2] - triangle.vertices[0];
        REQUIRE(first.x() * second.y() - first.y() * second.x() > 0.0);
    }
}

TEST_CASE("Packed canonical UVs are inherited by every corresponding member") {
    const ReuseFixture data;
    sharedatlas::PackOptions options;
    options.resolution = 128;
    options.gutter_px = 4;
    options.texels_per_unit = 32.0;
    const auto packing =
        sharedatlas::pack_with_xatlas(data.context.canonical_packing_input, options);
    REQUIRE(packing.feasible);

    const auto layout =
        sharedatlas::transfer_packed_uvs(data.context, packing, options.resolution);
    REQUIRE(layout.atlas_width == packing.width);
    REQUIRE(layout.atlas_height == packing.height);
    REQUIRE(layout.faces[0].normalized_uv[0].x() == Catch::Approx(
                layout.faces[0].pixel_uv[0].x() / layout.atlas_width));
    REQUIRE(layout.faces[0].normalized_uv[0].y() == Catch::Approx(
                layout.faces[0].pixel_uv[0].y() / layout.atlas_height));
    REQUIRE(layout.faces.size() == 8);
    REQUIRE(sharedatlas::validate_reuse_uv_consistency(layout, data.context));
    REQUIRE(layout.faces[0].canonical_face_id !=
            layout.faces[1].canonical_face_id);
    REQUIRE(layout.faces[0].canonical_chart_id ==
            layout.faces[1].canonical_chart_id);
    for (int member = 1; member < 4; ++member) {
        for (int local_face = 0; local_face < 2; ++local_face) {
            REQUIRE(layout.faces[static_cast<std::size_t>(member * 2 + local_face)]
                        .canonical_face_id ==
                    layout.faces[static_cast<std::size_t>(local_face)]
                        .canonical_face_id);
            REQUIRE(layout.faces[static_cast<std::size_t>(member * 2 + local_face)]
                        .canonical_chart_id ==
                    layout.faces[static_cast<std::size_t>(local_face)]
                        .canonical_chart_id);
            for (int corner = 0; corner < 3; ++corner) {
                REQUIRE(layout.faces[static_cast<std::size_t>(member * 2 + local_face)]
                            .pixel_uv[static_cast<std::size_t>(corner)] ==
                        layout.faces[static_cast<std::size_t>(local_face)]
                            .pixel_uv[static_cast<std::size_t>(corner)]);
            }
        }
    }
}

TEST_CASE("A synthetic quarter-turn packing transform propagates identically") {
    const ReuseFixture data;
    sharedatlas::PackResult packing;
    packing.feasible = true;
    sharedatlas::PackedTriangle first;
    first.source_face_id = 0;
    first.chart_id = 0;
    first.triangle_id = 0;
    first.vertices = {Eigen::Vector2d(20.0, 10.0),
                      Eigen::Vector2d(20.0, 11.0),
                      Eigen::Vector2d(19.0, 11.0)};
    sharedatlas::PackedTriangle second;
    second.source_face_id = 1;
    second.chart_id = 0;
    second.triangle_id = 1;
    second.vertices = {Eigen::Vector2d(20.0, 10.0),
                       Eigen::Vector2d(19.0, 11.0),
                       Eigen::Vector2d(19.0, 10.0)};
    packing.triangles = {first, second};

    const auto layout = sharedatlas::transfer_packed_uvs(data.context, packing, 64);
    REQUIRE(sharedatlas::validate_reuse_uv_consistency(layout, data.context));
    REQUIRE(layout.faces[6].pixel_uv[1] == layout.faces[0].pixel_uv[1]);
    REQUIRE(layout.faces[7].pixel_uv[2] == layout.faces[1].pixel_uv[2]);
}

TEST_CASE("Reuse-aware end-to-end metrics report physical and canonical counts") {
    sharedatlas::EvaluationOptions options;
    options.resolution = 128;
    options.gutter_px = 4;
    options.repeat_manifest = fixture("four_squares_repeats.json");
    const auto result = sharedatlas::evaluate_mesh_with_artifacts(
        fixture("four_squares.obj"), options);

    REQUIRE(result.metrics.valid);
    REQUIRE(result.metrics.method == "ExactShare + Pack");
    REQUIRE(result.metrics.physical_chart_count == 4);
    REQUIRE(result.metrics.canonical_chart_count == 1);
    REQUIRE(result.metrics.reuse_factor == Catch::Approx(4.0).margin(1e-12));
    REQUIRE(result.final_uv_layout.has_value());
}

TEST_CASE("Paper L2 implementation reports ideal and half-scale mappings") {
    const sharedatlas::Mesh mesh =
        sharedatlas::load_obj(fixture("four_squares.obj"));
    sharedatlas::FinalUvLayout layout;
    layout.resolution = 64;
    layout.atlas_width = 64;
    layout.atlas_height = 64;
    layout.faces.resize(mesh.triangles.size());
    for (std::size_t face = 0; face < mesh.triangles.size(); ++face) {
        const sharedatlas::Triangle& triangle = mesh.triangles[face];
        for (int corner = 0; corner < 3; ++corner) {
            layout.faces[face].pixel_uv[static_cast<std::size_t>(corner)] =
                64.0 * mesh.texcoords.at(
                           triangle.texcoord_indices[
                               static_cast<std::size_t>(corner)]);
        }
    }
    REQUIRE(sharedatlas::compute_paper_l2_stretch(mesh, layout, 64) ==
            Catch::Approx(1.0).margin(1e-12));
    REQUIRE(sharedatlas::compute_paper_stretch(mesh, layout, 64).linf ==
            Catch::Approx(1.0).margin(1e-12));
    for (sharedatlas::FinalUvFace& face : layout.faces) {
        for (Eigen::Vector2d& uv : face.pixel_uv) {
            uv *= 0.5;
        }
    }
    REQUIRE(sharedatlas::compute_paper_l2_stretch(mesh, layout, 64) ==
            Catch::Approx(2.0).margin(1e-12));
    const auto half_scale = sharedatlas::compute_paper_stretch(mesh, layout, 64);
    REQUIRE(half_scale.l2 == Catch::Approx(2.0).margin(1e-12));
    REQUIRE(half_scale.linf == Catch::Approx(2.0).margin(1e-12));
}

TEST_CASE("Texture-size protocol reports compression under hard L2 and Linf bounds") {
    sharedatlas::EvaluationOptions options;
    options.resolution = 128;
    options.input_texture_resolution = 128;
    options.gutter_px = 4;
    options.texture_size_protocol = true;
    options.fixed_input_texel_scale = 0.5;
    options.max_paper_l2_stretch = 2.1;
    options.max_paper_linf_stretch = 2.1;
    options.packing_oracle = sharedatlas::PackingOracle::IntegerOnly;
    const auto result = sharedatlas::evaluate_mesh_with_artifacts(
        fixture("identity_square.obj"), options);

    INFO(result.validity_diagnostics.packer_failure_reason);
    REQUIRE(result.metrics.valid);
    REQUIRE(result.metrics.paper_l2_stretch <= 2.1);
    REQUIRE(result.metrics.paper_linf_stretch <= 2.1);
    REQUIRE(result.metrics.output_to_input_texel_ratio < 1.0);
    REQUIRE(result.metrics.texture_compression_ratio > 0.0);
    REQUIRE(result.metrics.canonical_chart_count == 1);
}

TEST_CASE("Texture-size protocol permits an explicit fixed density increase") {
    sharedatlas::EvaluationOptions options;
    options.resolution = 256;
    options.input_texture_resolution = 128;
    options.gutter_px = 4;
    options.texture_size_protocol = true;
    options.fixed_input_texel_scale = 1.125;
    options.single_texture_scale = true;
    options.allow_density_increase = true;
    options.max_paper_l2_stretch = 1.55;
    options.max_paper_linf_stretch = 3.0;
    options.packing_oracle = sharedatlas::PackingOracle::IntegerOnly;
    const auto result = sharedatlas::evaluate_mesh_with_artifacts(
        fixture("identity_square.obj"), options);

    INFO(result.validity_diagnostics.packer_failure_reason);
    REQUIRE(result.metrics.valid);
    REQUIRE(result.metrics.max_common_texel_scale ==
            Catch::Approx(144.0).margin(1e-9));
    REQUIRE(result.metrics.paper_l2_stretch < 1.0);
    REQUIRE(result.metrics.paper_linf_stretch < 1.0);
}

TEST_CASE("Fixed-budget paper protocol accepts the complete quality ensemble") {
    sharedatlas::EvaluationOptions options;
    options.resolution = 128;
    options.input_texture_resolution = 128;
    options.gutter_px = 4;
    options.paper_l2_protocol = true;
    options.packing_oracle = sharedatlas::PackingOracle::QualityEnsemble;
    options.packing_multi_start_count = 8;
    options.run_silhouette_compaction = true;
    const auto result = sharedatlas::evaluate_mesh_with_artifacts(
        fixture("identity_square.obj"), options);

    INFO(result.validity_diagnostics.packer_failure_reason);
    REQUIRE(result.metrics.valid);
    REQUIRE(result.metrics.paper_l2_stretch > 0.0);
    REQUIRE(result.metrics.paper_linf_stretch > 0.0);
    REQUIRE(result.metrics.max_common_texel_scale > 0.0);
}

TEST_CASE("Fixed-budget paper protocol fills sparse source UVs") {
    sharedatlas::EvaluationOptions options;
    options.resolution = 128;
    options.input_texture_resolution = 128;
    options.gutter_px = 4;
    options.paper_l2_protocol = true;
    options.packing_oracle = sharedatlas::PackingOracle::QualityEnsemble;
    options.packing_multi_start_count = 8;
    options.run_silhouette_compaction = true;

    const auto result = sharedatlas::evaluate_mesh_with_artifacts(
        fixture("identity_square_half_uv.obj"), options);

    INFO(result.validity_diagnostics.packer_failure_reason);
    REQUIRE(result.metrics.valid);
    REQUIRE(result.metrics.max_common_texel_scale > 128.0);
    REQUIRE(result.metrics.paper_l2_stretch < 1.0);
    REQUIRE(result.metrics.paper_linf_stretch < 1.0);
    REQUIRE(result.metrics.atlas_width == 128);
    REQUIRE(result.metrics.atlas_height == 128);
    REQUIRE(result.metrics.allocated_atlas_pixels == 128 * 128);
    REQUIRE(result.metrics.output_to_input_texel_ratio ==
            Catch::Approx(1.0));
    REQUIRE(result.metrics.gutter_aware_occupancy == Catch::Approx(
                static_cast<double>(result.metrics.unique_stored_pixels) /
                (128.0 * 128.0)));
    REQUIRE(result.final_uv_layout.has_value());
    REQUIRE(result.final_uv_layout->atlas_width == 128);
    REQUIRE(result.final_uv_layout->atlas_height == 128);
}

TEST_CASE("Texture-size protocol raises scale only enough to satisfy quality") {
    sharedatlas::EvaluationOptions options;
    options.resolution = 256;
    options.input_texture_resolution = 128;
    options.gutter_px = 4;
    options.texture_size_protocol = true;
    options.fixed_input_texel_scale = 0.5;
    options.texture_scale_steps = 64;
    options.max_paper_l2_stretch = 1.55;
    options.max_paper_linf_stretch = 1.55;
    options.packing_oracle = sharedatlas::PackingOracle::IntegerOnly;
    const auto result = sharedatlas::evaluate_mesh_with_artifacts(
        fixture("identity_square.obj"), options);

    REQUIRE(result.metrics.valid);
    REQUIRE(result.metrics.paper_l2_stretch <= 1.55);
    REQUIRE(result.metrics.paper_linf_stretch <= 1.55);
    REQUIRE(result.metrics.max_common_texel_scale > 0.5 * 128.0);
    REQUIRE(result.metrics.max_common_texel_scale <= 128.0);
    REQUIRE(result.metrics.output_to_input_texel_ratio < 1.0);
}

TEST_CASE("Single texture scale evaluates only the declared frontier point") {
    const sharedatlas::Mesh mesh =
        sharedatlas::load_obj(fixture("identity_square.obj"));
    sharedatlas::RepeatModel repeats;
    repeats.components = sharedatlas::extract_mesh_components(mesh);
    const auto context = sharedatlas::prepare_reuse_packing(
        mesh, repeats, std::vector<bool>{}, false);

    sharedatlas::TextureQualityPackingOptions options;
    options.atlas_resolution = 256;
    options.input_texture_resolution = 128;
    options.gutter_px = 4;
    options.minimum_input_texel_scale = 0.69140625;
    options.evaluate_minimum_scale_only = true;
    options.max_l2_stretch = 1.5;
    options.max_linf_stretch = 1.5;
    options.packing_oracle = sharedatlas::PackingOracle::IntegerOnly;
    const auto result = sharedatlas::minimize_texture_area_with_quality(
        mesh, context, options);

    REQUIRE(result.found_feasible);
    REQUIRE(result.evaluated_scale_count == 1);
    REQUIRE(result.scale.max_common_texel_scale ==
            Catch::Approx(88.5).margin(1e-9));
}

TEST_CASE("Adaptive canonical chart scales do not regress uniform texture area") {
    const sharedatlas::Mesh mesh =
        sharedatlas::load_obj(fixture("four_squares.obj"));
    sharedatlas::RepeatModel repeats = sharedatlas::load_repeat_manifest(
        fixture("four_squares_repeats.json"), mesh);
    // Keep the first three differently scaled source-UV instances in the
    // shared group and leave the fourth as an independent chart.  The shared
    // canonical needs more samples to satisfy Linf; the independent chart
    // should not be forced to inherit that scale.
    repeats.groups[0].members.pop_back();
    const auto context = sharedatlas::prepare_reuse_packing(
        mesh, repeats, std::vector<bool>{true}, false);

    sharedatlas::TextureQualityPackingOptions uniform;
    uniform.atlas_resolution = 512;
    uniform.input_texture_resolution = 128;
    uniform.gutter_px = 4;
    uniform.minimum_input_texel_scale = 0.5;
    uniform.scale_steps = 64;
    uniform.max_l2_stretch = 1.6;
    uniform.max_linf_stretch = 2.1;
    uniform.packing_oracle = sharedatlas::PackingOracle::IntegerOnly;
    const auto uniform_result =
        sharedatlas::minimize_texture_area_with_quality(mesh, context, uniform);

    sharedatlas::TextureQualityPackingOptions adaptive = uniform;
    adaptive.adaptive_chart_scales = true;
    sharedatlas::TextureQualityPackingOptions single_seed = adaptive;
    single_seed.adaptive_density_candidate_count = 1;
    const auto single_seed_result =
        sharedatlas::minimize_texture_area_with_quality(
            mesh, context, single_seed);
    const auto adaptive_result =
        sharedatlas::minimize_texture_area_with_quality(mesh, context, adaptive);
    sharedatlas::TextureQualityPackingOptions adaptive_only = adaptive;
    adaptive_only.evaluate_adaptive_only = true;
    const auto adaptive_only_result =
        sharedatlas::minimize_texture_area_with_quality(
            mesh, context, adaptive_only);

    INFO(uniform_result.failure_reason);
    INFO(single_seed_result.failure_reason);
    INFO(adaptive_result.failure_reason);
    INFO(adaptive_only_result.failure_reason);
    REQUIRE(uniform_result.found_feasible);
    REQUIRE(single_seed_result.found_feasible);
    REQUIRE(adaptive_result.found_feasible);
    REQUIRE(adaptive_only_result.found_feasible);
    REQUIRE(adaptive_result.stretch.l2 <= adaptive.max_l2_stretch);
    REQUIRE(adaptive_result.stretch.linf <= adaptive.max_linf_stretch);
    const auto area = [](const sharedatlas::TextureQualityPackingResult& result) {
        return static_cast<std::uint64_t>(result.scale.packing.width) *
               result.scale.packing.height;
    };
    REQUIRE(area(adaptive_result) <= area(uniform_result));
    REQUIRE(area(adaptive_result) <= area(single_seed_result));
    REQUIRE(adaptive_result.evaluated_scale_count >=
            single_seed_result.evaluated_scale_count);
    REQUIRE(adaptive_only_result.evaluated_scale_count <
            adaptive_result.evaluated_scale_count);
}

TEST_CASE("End-to-end local search reports and retains its certified state") {
    sharedatlas::EvaluationOptions options;
    options.resolution = 128;
    options.gutter_px = 4;
    options.repeat_manifest = fixture("four_split_rectangles_repeats.json");
    options.run_local_search = true;
    options.local_search_max_iterations = 4;
    const auto result = sharedatlas::evaluate_mesh_with_artifacts(
        fixture("four_split_rectangles.obj"), options);

    REQUIRE(result.metrics.valid);
    REQUIRE(result.metrics.method == "SharedAtlas LocalSearch");
    REQUIRE(result.local_search.has_value());
    REQUIRE(result.local_search->best_state.merged_boundary_orbits ==
            std::vector<int>{0});
    REQUIRE(result.metrics.max_common_texel_scale == Catch::Approx(
                result.local_search->best_state.max_common_texel_scale));
    REQUIRE(result.metrics.physical_chart_count == 4);
    REQUIRE(result.metrics.canonical_chart_count == 1);
    REQUIRE(result.final_uv_layout.has_value());
}

TEST_CASE("End-to-end Pareto beam exports its certified winner") {
    sharedatlas::EvaluationOptions options;
    options.resolution = 128;
    options.gutter_px = 4;
    options.repeat_manifest = fixture("four_split_rectangles_repeats.json");
    options.run_pareto_beam = true;
    options.beam_width = 4;
    options.beam_oracle_interval = 1;
    options.beam_final_local_iterations = 2;
    const auto result = sharedatlas::evaluate_mesh_with_artifacts(
        fixture("four_split_rectangles.obj"), options);

    REQUIRE(result.metrics.valid);
    REQUIRE(result.metrics.method == "SharedAtlas ParetoBeam");
    REQUIRE(result.pareto_beam.has_value());
    REQUIRE(result.pareto_beam->best_state.merged_boundary_orbits ==
            std::vector<int>{0});
    REQUIRE(result.metrics.max_common_texel_scale == Catch::Approx(
                result.pareto_beam->best_state.max_common_texel_scale));
    REQUIRE(result.metrics.physical_chart_count == 4);
    REQUIRE(result.metrics.canonical_chart_count == 1);
    REQUIRE(result.final_uv_layout.has_value());
}

TEST_CASE("Paper protocol topology search preserves the fixed input scale grid") {
    sharedatlas::EvaluationOptions fixed;
    fixed.resolution = 128;
    fixed.gutter_px = 4;
    fixed.repeat_manifest = fixture("four_squares_repeats.json");
    fixed.paper_l2_protocol = true;
    fixed.packing_oracle = sharedatlas::PackingOracle::IntegerOnly;
    fixed.run_silhouette_compaction = true;
    const auto baseline = sharedatlas::evaluate_mesh_with_artifacts(
        fixture("four_squares.obj"), fixed);

    sharedatlas::EvaluationOptions searched = fixed;
    searched.run_local_search = true;
    searched.local_search_max_iterations = 0;
    const auto result = sharedatlas::evaluate_mesh_with_artifacts(
        fixture("four_squares.obj"), searched);

    REQUIRE(baseline.metrics.valid);
    REQUIRE(result.metrics.valid);
    REQUIRE(result.local_search.has_value());
    REQUIRE(result.metrics.max_common_texel_scale == Catch::Approx(
                baseline.metrics.max_common_texel_scale));
    REQUIRE(result.metrics.gutter_aware_occupancy == Catch::Approx(
                baseline.metrics.gutter_aware_occupancy));
    REQUIRE(result.local_search->best_context.canonical_packing_input
                .discrete_scale_steps == 64);
    REQUIRE(result.local_search->best_context.canonical_packing_input
                .cap_texel_scale_to_resolution);
    REQUIRE(result.local_search->best_state.paper_l2_stretch > 0.0);
    REQUIRE(sharedatlas::compute_paper_l2_stretch(
                sharedatlas::load_obj(fixture("four_squares.obj")),
                *result.final_uv_layout, 128) ==
            Catch::Approx(result.local_search->best_state.paper_l2_stretch)
                .margin(1e-10));
}

TEST_CASE("Fixed-budget single-scale refinement can exceed source density") {
    sharedatlas::EvaluationOptions options;
    options.resolution = 128;
    options.gutter_px = 4;
    options.paper_l2_protocol = true;
    options.single_texture_scale = true;
    options.input_texture_resolution = 128;
    options.fixed_input_texel_scale = 1.25;
    options.packing_oracle = sharedatlas::PackingOracle::IntegerOnly;
    options.run_silhouette_compaction = true;

    const auto result = sharedatlas::evaluate_mesh_with_artifacts(
        fixture("identity_square_half_uv.obj"), options);

    REQUIRE(result.metrics.valid);
    REQUIRE(result.metrics.max_common_texel_scale == Catch::Approx(160.0));
    REQUIRE(result.metrics.resolution == 128);
    REQUIRE(result.metrics.atlas_width == 128);
    REQUIRE(result.metrics.atlas_height == 128);
    REQUIRE(result.metrics.output_to_input_texel_ratio ==
            Catch::Approx(1.0));
    REQUIRE(result.final_uv_layout.has_value());
}
