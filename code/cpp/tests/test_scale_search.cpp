#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <string>

#include "sharedatlas/packer.hpp"
#include "sharedatlas/fastatlas_shader_port.hpp"
#include "sharedatlas/fastatlas_shader_provenance.hpp"
#include "sharedatlas/topology.hpp"

namespace {

sharedatlas::Mesh identity_square() {
    sharedatlas::Mesh mesh;
    mesh.positions = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                      {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}};
    mesh.texcoords = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
    mesh.triangles = {{{0, 1, 2}, {0, 1, 2}}, {{0, 2, 3}, {0, 2, 3}}};
    return mesh;
}

sharedatlas::Mesh diagonally_oriented_square() {
    sharedatlas::Mesh mesh = identity_square();
    constexpr double kAngle = 0.52359877559829887308;
    const Eigen::Matrix2d rotation =
        (Eigen::Matrix2d() << std::cos(kAngle), -std::sin(kAngle),
         std::sin(kAngle), std::cos(kAngle))
            .finished();
    const Eigen::Vector2d center(0.5, 0.5);
    for (Eigen::Vector2d& uv : mesh.texcoords) {
        uv = rotation * (uv - center) + center;
    }
    return mesh;
}

sharedatlas::PackingInput c_shape_with_nested_rectangle() {
    sharedatlas::PackingInput input;
    int source_face = 0;
    const auto add_rectangle = [&](int chart, double x0, double y0,
                                   double x1, double y1) {
        const std::uint32_t base =
            static_cast<std::uint32_t>(input.vertices.size());
        input.vertices.push_back({Eigen::Vector2d(x0, y0)});
        input.vertices.push_back({Eigen::Vector2d(x1, y0)});
        input.vertices.push_back({Eigen::Vector2d(x1, y1)});
        input.vertices.push_back({Eigen::Vector2d(x0, y1)});
        input.vertex_chart_ids.insert(input.vertex_chart_ids.end(), 4, chart);
        input.indices.insert(input.indices.end(),
                             {base, base + 1, base + 2,
                              base, base + 2, base + 3});
        input.face_chart_ids.push_back(static_cast<std::uint32_t>(chart));
        input.face_chart_ids.push_back(static_cast<std::uint32_t>(chart));
        input.face_source_ids.push_back(source_face++);
        input.face_source_ids.push_back(source_face++);
    };
    add_rectangle(0, 0.0, 0.0, 4.0, 10.0);
    add_rectangle(0, 4.0, 7.0, 10.0, 10.0);
    add_rectangle(0, 4.0, 0.0, 10.0, 3.0);
    add_rectangle(1, 0.0, 0.0, 5.0, 3.0);
    input.total_world_area = 91.0;
    input.chart_count = 2;
    return input;
}

sharedatlas::PackingInput fragmented_micro_chart_input(int chart_count) {
    sharedatlas::PackingInput input;
    for (int chart = 0; chart < chart_count; ++chart) {
        const std::uint32_t base =
            static_cast<std::uint32_t>(input.vertices.size());
        input.vertices.push_back({Eigen::Vector2d(0.0, 0.0)});
        input.vertices.push_back({Eigen::Vector2d(1.0, 0.0)});
        input.vertices.push_back({Eigen::Vector2d(0.0, 1.0)});
        input.vertex_chart_ids.insert(input.vertex_chart_ids.end(), 3, chart);
        input.indices.insert(input.indices.end(), {base, base + 1, base + 2});
        input.face_chart_ids.push_back(static_cast<std::uint32_t>(chart));
        input.face_source_ids.push_back(chart);
    }
    input.total_world_area = 0.5 * chart_count;
    input.chart_count = chart_count;
    return input;
}

}  // namespace

TEST_CASE("Monotonic maximum-scale search is deterministic") {
    const auto oracle = [](double scale) { return scale <= 7.25; };
    const auto first =
        sharedatlas::maximize_monotonic_feasible(oracle, 0.0, 10.0, 1e-8, 64);
    const auto second =
        sharedatlas::maximize_monotonic_feasible(oracle, 0.0, 10.0, 1e-8, 64);

    REQUIRE(first.found_feasible);
    REQUIRE(first.value == Catch::Approx(7.25).margin(1e-7));
    REQUIRE(second.value == first.value);
    REQUIRE(second.iterations == first.iterations);
}

TEST_CASE("xatlas packing is accepted only with an independent certificate") {
    const sharedatlas::Mesh mesh = identity_square();
    const auto topology = sharedatlas::extract_uv_charts(mesh);
    const auto input = sharedatlas::make_packing_input(mesh, topology);
    sharedatlas::PackOptions options;
    options.resolution = 64;
    options.gutter_px = 2;
    options.texels_per_unit = 16.0;
    const auto packed = sharedatlas::pack_with_xatlas(input, options);

    REQUIRE(packed.atlas_count == 1);
    REQUIRE(packed.scale_preserved);
    REQUIRE(packed.validation.valid);
    REQUIRE(packed.feasible);
    REQUIRE(packed.width <= 21);
    REQUIRE(packed.height <= 21);
    double min_x = std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    for (const auto& triangle : packed.triangles) {
        for (const auto& vertex : triangle.vertices) {
            min_x = std::min(min_x, vertex.x());
            min_y = std::min(min_y, vertex.y());
            max_x = std::max(max_x, vertex.x());
            max_y = std::max(max_y, vertex.y());
            REQUIRE(vertex.x() >= 2.0);
            REQUIRE(vertex.y() >= 2.0);
            REQUIRE(vertex.x() <= static_cast<double>(packed.width) - 2.0);
            REQUIRE(vertex.y() <= static_cast<double>(packed.height) - 2.0);
        }
    }
    REQUIRE(min_x == Catch::Approx(packed.width - max_x).margin(1e-9));
    REQUIRE(min_y == Catch::Approx(packed.height - max_y).margin(1e-9));
}

TEST_CASE("An xatlas chart resize is rejected as common-scale infeasibility") {
    const sharedatlas::Mesh mesh = identity_square();
    const auto topology = sharedatlas::extract_uv_charts(mesh);
    const auto input = sharedatlas::make_packing_input(mesh, topology);
    sharedatlas::PackOptions options;
    options.resolution = 64;
    options.gutter_px = 2;
    options.texels_per_unit = 1000.0;
    const auto packed = sharedatlas::pack_with_xatlas(input, options);

    REQUIRE_FALSE(packed.feasible);
    REQUIRE_FALSE(packed.scale_preserved);
    REQUIRE(packed.failure_reason.find("resized") != std::string::npos);
}

TEST_CASE("Deterministic multi-start packing never enlarges the selected rectangle") {
    const auto path = std::filesystem::path(SHAREDATLAS_SOURCE_DIR) / "data" /
                      "synthetic" / "four_split_rectangles.obj";
    const auto mesh = sharedatlas::load_obj(path);
    const auto topology = sharedatlas::extract_uv_charts(mesh);
    const auto input = sharedatlas::make_packing_input(mesh, topology);
    sharedatlas::PackOptions options;
    options.resolution = 256;
    options.gutter_px = 4;
    options.texels_per_unit = 20.0;

    const auto single = sharedatlas::pack_with_xatlas(input, options);
    const auto first = sharedatlas::pack_with_xatlas_multistart(input, options, 4);
    const auto second = sharedatlas::pack_with_xatlas_multistart(input, options, 4);
    REQUIRE(single.feasible);
    REQUIRE(first.feasible);
    REQUIRE(second.feasible);
    REQUIRE(static_cast<std::uint64_t>(first.width) * first.height <=
            static_cast<std::uint64_t>(single.width) * single.height);
    REQUIRE(first.width == second.width);
    REQUIRE(first.height == second.height);
    REQUIRE(first.triangles.size() == second.triangles.size());
    for (std::size_t face = 0; face < first.triangles.size(); ++face) {
        REQUIRE(first.triangles[face].source_face_id ==
                second.triangles[face].source_face_id);
        for (int corner = 0; corner < 3; ++corner) {
            REQUIRE(first.triangles[face].vertices[static_cast<std::size_t>(corner)] ==
                    second.triangles[face].vertices[static_cast<std::size_t>(corner)]);
        }
    }
}

TEST_CASE("Quality ensemble never regresses its certified constituent layouts") {
    const sharedatlas::PackingInput input = c_shape_with_nested_rectangle();
    const auto integer = sharedatlas::pack_fixed_common_texel_scale(
        input, 64, 1, 2.0, true, 4, false,
        sharedatlas::PackingOracle::IntegerOnly, false, true);
    const auto chameleon = sharedatlas::pack_fixed_common_texel_scale(
        input, 64, 1, 2.0, true, 1, false,
        sharedatlas::PackingOracle::ChameleonReference);
    const auto fastatlas = sharedatlas::pack_fixed_common_texel_scale(
        input, 64, 1, 2.0, true, 1, false,
        sharedatlas::PackingOracle::FastAtlasOfficialShaderPort);
    const auto xatlas = sharedatlas::pack_fixed_common_texel_scale(
        input, 64, 1, 2.0, true, 1, false,
        sharedatlas::PackingOracle::XatlasCommonScale);
    const auto ensemble = sharedatlas::pack_fixed_common_texel_scale(
        input, 64, 1, 2.0, true, 4, false,
        sharedatlas::PackingOracle::QualityEnsemble, false, true);
    const auto area = [](const sharedatlas::MaxScaleResult& result) {
        return static_cast<std::uint64_t>(result.packing.width) *
               result.packing.height;
    };

    REQUIRE(integer.found_feasible);
    REQUIRE(chameleon.found_feasible);
    REQUIRE(fastatlas.found_feasible);
    REQUIRE(xatlas.found_feasible);
    REQUIRE(ensemble.found_feasible);
    REQUIRE(ensemble.packing.validation.valid);
    REQUIRE(ensemble.packing.texels_per_unit + 1e-9 >= 2.0);
    REQUIRE(ensemble.max_common_texel_scale ==
            Catch::Approx(ensemble.packing.texels_per_unit).margin(1e-9));
    REQUIRE(area(ensemble) <= area(integer));
    REQUIRE(area(ensemble) <= area(chameleon));
    REQUIRE(area(ensemble) <= area(fastatlas));
    REQUIRE(area(ensemble) <= area(xatlas));
}

TEST_CASE("Fixed-budget quality ensemble reaches every constituent scale") {
    sharedatlas::PackingInput input = c_shape_with_nested_rectangle();
    input.cap_texel_scale_to_resolution = true;
    input.discrete_scale_steps = 64;
    const auto run = [&](sharedatlas::PackingOracle oracle, int starts,
                         bool silhouettes = false) {
        return sharedatlas::find_max_common_texel_scale(
            input, 64, 1, 1e-3, 32, true, starts, false, oracle, false,
            silhouettes);
    };
    const auto integer = run(sharedatlas::PackingOracle::IntegerOnly, 8, true);
    const auto chameleon =
        run(sharedatlas::PackingOracle::ChameleonReference, 1);
    const auto fastatlas =
        run(sharedatlas::PackingOracle::FastAtlasOfficialShaderPort, 1);
    const auto xatlas =
        run(sharedatlas::PackingOracle::XatlasCommonScale, 1);
    const auto ensemble =
        run(sharedatlas::PackingOracle::QualityEnsemble, 8, true);

    REQUIRE(ensemble.found_feasible);
    for (const auto* constituent :
         {&integer, &chameleon, &fastatlas, &xatlas}) {
        REQUIRE(constituent->found_feasible);
        REQUIRE(ensemble.max_common_texel_scale + 1e-9 >=
                constituent->max_common_texel_scale);
    }
}

TEST_CASE("Maximum-scale search inflates a certified layout to the atlas boundary") {
    const sharedatlas::Mesh mesh = identity_square();
    const auto topology = sharedatlas::extract_uv_charts(mesh);
    const auto input = sharedatlas::make_packing_input(mesh, topology);
    const auto result =
        sharedatlas::find_max_common_texel_scale(input, 64, 2, 1e-3, 32, true, 4);

    REQUIRE(result.found_feasible);
    REQUIRE(result.packing.feasible);
    REQUIRE(result.packing.validation.valid);
    REQUIRE(std::max(result.packing.width, result.packing.height) == 64);
    REQUIRE(result.max_common_texel_scale > 59.0);
    REQUIRE(result.packing.texels_per_unit ==
            Catch::Approx(result.max_common_texel_scale).margin(1e-9));
}

TEST_CASE("Free chart rotation improves an oblique footprint and remains certified") {
    const sharedatlas::Mesh mesh = diagonally_oriented_square();
    const auto topology = sharedatlas::extract_uv_charts(mesh);
    const auto input = sharedatlas::make_packing_input(mesh, topology);
    const auto restricted = sharedatlas::find_max_common_texel_scale(
        input, 64, 2, 1e-3, 32, true, 4, false);
    const auto free = sharedatlas::find_max_common_texel_scale(
        input, 64, 2, 1e-3, 32, true, 4, true);

    REQUIRE(restricted.found_feasible);
    REQUIRE(free.found_feasible);
    REQUIRE(free.packing.validation.valid);
    REQUIRE(free.max_common_texel_scale >
            1.2 * restricted.max_common_texel_scale);
}

TEST_CASE("Native xatlas layout is certified without claiming a common scale") {
    const sharedatlas::Mesh mesh = diagonally_oriented_square();
    const auto topology = sharedatlas::extract_uv_charts(mesh);
    const auto input = sharedatlas::make_packing_input(mesh, topology);
    const auto native = sharedatlas::find_max_common_texel_scale(
        input, 64, 2, 1e-3, 32, true, 4, true,
        sharedatlas::PackingOracle::XatlasOnly);

    REQUIRE(native.found_feasible);
    REQUIRE(native.packing.feasible);
    REQUIRE(native.packing.validation.valid);
    REQUIRE_FALSE(native.packing.scale_preserved);
    REQUIRE(native.max_common_texel_scale == 0.0);
    REQUIRE(std::max(native.packing.width, native.packing.height) == 64);
}

TEST_CASE("Silhouette compaction inserts a small chart into a concavity") {
    const sharedatlas::PackingInput input = c_shape_with_nested_rectangle();
    const auto rectangles = sharedatlas::find_max_common_texel_scale(
        input, 64, 1, 1e-3, 32, true, 4, false,
        sharedatlas::PackingOracle::IntegerOnly, false, false);
    const auto silhouettes = sharedatlas::find_max_common_texel_scale(
        input, 64, 1, 1e-3, 32, true, 4, false,
        sharedatlas::PackingOracle::IntegerOnly, false, true);

    REQUIRE(rectangles.found_feasible);
    REQUIRE(silhouettes.found_feasible);
    REQUIRE(silhouettes.packing.validation.valid);
    REQUIRE(silhouettes.packing.validation.minimum_gutter_px >= 1);
    REQUIRE(silhouettes.max_common_texel_scale >
            1.08 * rectangles.max_common_texel_scale);
}

TEST_CASE("Expanded silhouette starts never reduce certified common scale") {
    const sharedatlas::PackingInput input = c_shape_with_nested_rectangle();
    const auto four = sharedatlas::find_max_common_texel_scale(
        input, 64, 1, 2e-3, 20, true, 4, false,
        sharedatlas::PackingOracle::IntegerOnly, false, true);
    const auto eight = sharedatlas::find_max_common_texel_scale(
        input, 64, 1, 2e-3, 20, true, 8, false,
        sharedatlas::PackingOracle::IntegerOnly, false, true);
    REQUIRE(four.found_feasible);
    REQUIRE(eight.found_feasible);
    REQUIRE(eight.packing.validation.valid);
    REQUIRE(eight.max_common_texel_scale + 1e-9 >=
            four.max_common_texel_scale);
    if (std::abs(eight.max_common_texel_scale -
                 four.max_common_texel_scale) <= 1e-9) {
        const std::uint64_t four_area =
            static_cast<std::uint64_t>(four.packing.width) *
            four.packing.height;
        const std::uint64_t eight_area =
            static_cast<std::uint64_t>(eight.packing.width) *
            eight.packing.height;
        REQUIRE(eight_area <= four_area);
    }
}

TEST_CASE("Adaptive paper-grid starts retain expanded-search quality") {
    sharedatlas::PackingInput input = c_shape_with_nested_rectangle();
    input.cap_texel_scale_to_resolution = true;
    input.discrete_scale_steps = 64;
    const auto four = sharedatlas::find_max_common_texel_scale(
        input, 64, 1, 2e-3, 20, true, 4, false,
        sharedatlas::PackingOracle::IntegerOnly, false, true);
    const auto adaptive_eight = sharedatlas::find_max_common_texel_scale(
        input, 64, 1, 2e-3, 20, true, 8, false,
        sharedatlas::PackingOracle::IntegerOnly, false, true);

    REQUIRE(four.found_feasible);
    REQUIRE(adaptive_eight.found_feasible);
    REQUIRE(adaptive_eight.packing.validation.valid);
    REQUIRE(adaptive_eight.max_common_texel_scale + 1e-9 >=
            four.max_common_texel_scale);
    if (std::abs(adaptive_eight.max_common_texel_scale -
                 four.max_common_texel_scale) <= 1e-9) {
        REQUIRE(adaptive_eight.packing.validation.occupancy + 1e-12 >=
                four.packing.validation.occupancy);
    }
}

TEST_CASE("Thousands of micro charts use a certified hierarchical fallback") {
    const sharedatlas::PackingInput input = fragmented_micro_chart_input(1025);
    const auto result = sharedatlas::find_max_common_texel_scale(
        input, 512, 1, 2e-3, 20, true, 8, false,
        sharedatlas::PackingOracle::IntegerOnly, false, true);

    REQUIRE(result.found_feasible);
    REQUIRE(result.packing.feasible);
    REQUIRE(result.packing.validation.valid);
    REQUIRE(result.packing.triangles.size() == 1025);
    REQUIRE(result.packing.width <= 512);
    REQUIRE(result.packing.height <= 512);
}

TEST_CASE("Comparison packers produce certified common-scale layouts") {
    const sharedatlas::PackingInput input = c_shape_with_nested_rectangle();
    const std::array references{
        sharedatlas::PackingOracle::ChameleonReference,
        sharedatlas::PackingOracle::FastAtlasOfficialShaderPort,
        sharedatlas::PackingOracle::TabiCpuPort,
        sharedatlas::PackingOracle::TabiInspiredProxy};

    for (const sharedatlas::PackingOracle reference : references) {
        const auto first = sharedatlas::find_max_common_texel_scale(
            input, 64, 1, 2e-3, 20, true, 1, false, reference);
        const auto second = sharedatlas::find_max_common_texel_scale(
            input, 64, 1, 2e-3, 20, true, 1, false, reference);
        REQUIRE(first.found_feasible);
        REQUIRE(first.packing.feasible);
        REQUIRE(first.packing.validation.valid);
        REQUIRE(first.packing.validation.minimum_gutter_px >= 1);
        REQUIRE(first.max_common_texel_scale > 0.0);
        REQUIRE(first.max_common_texel_scale ==
                Catch::Approx(second.max_common_texel_scale).margin(1e-12));
        REQUIRE(first.packing.width == second.packing.width);
        REQUIRE(first.packing.height == second.packing.height);
    }
    REQUIRE(std::string(sharedatlas::packing_oracle_name(
                sharedatlas::PackingOracle::ChameleonReference)) ==
            "chameleon-reference");
    REQUIRE(std::string(sharedatlas::packing_oracle_name(
                sharedatlas::PackingOracle::FastAtlasOfficialShaderPort)) ==
            "fastatlas-official-shader");
    REQUIRE(std::string(sharedatlas::packing_oracle_name(
                sharedatlas::PackingOracle::ChameleonLockedRepack)) ==
            "chameleon-locked-repack");
    REQUIRE(std::string(sharedatlas::packing_oracle_name(
                sharedatlas::PackingOracle::FastAtlasLockedRepack)) ==
            "fastatlas-locked-repack");
    REQUIRE(std::string(sharedatlas::packing_oracle_name(
                sharedatlas::PackingOracle::TabiCpuPort)) ==
            "tabi-cpu-port");
    REQUIRE(std::string(sharedatlas::packing_oracle_name(
                sharedatlas::PackingOracle::TabiInspiredProxy)) ==
            "tabi-inspired-proxy");
}

TEST_CASE("TABI CPU port certifies its free-rotation OBB layout") {
    const sharedatlas::PackingInput input = c_shape_with_nested_rectangle();
    const auto result = sharedatlas::pack_fixed_common_texel_scale(
        input, 96, 2, 5.0, true, 1, true,
        sharedatlas::PackingOracle::TabiCpuPort);

    REQUIRE(result.found_feasible);
    REQUIRE(result.packing.feasible);
    REQUIRE(result.packing.validation.valid);
    REQUIRE(result.packing.validation.minimum_gutter_px >= 2);
    REQUIRE(result.packing.triangles.size() == input.face_chart_ids.size());
}

TEST_CASE("TABI CPU port certifies the large micro-chart hybrid tail") {
    const sharedatlas::PackingInput input = fragmented_micro_chart_input(257);
    const auto result = sharedatlas::pack_fixed_common_texel_scale(
        input, 512, 1, 0.1, true, 1, false,
        sharedatlas::PackingOracle::TabiCpuPort);

    REQUIRE(result.found_feasible);
    REQUIRE(result.packing.feasible);
    REQUIRE(result.packing.validation.valid);
    REQUIRE(result.packing.triangles.size() == 257);
}

TEST_CASE("Reference-locked repacks preserve validity and do not lose scale") {
    const sharedatlas::PackingInput input = c_shape_with_nested_rectangle();
    const auto run = [&](sharedatlas::PackingOracle oracle) {
        return sharedatlas::find_max_common_texel_scale(
            input, 64, 1, 2e-3, 20, true, 4, false, oracle, false, true);
    };
    const auto chameleon =
        run(sharedatlas::PackingOracle::ChameleonReference);
    const auto fastatlas =
        run(sharedatlas::PackingOracle::FastAtlasOfficialShaderPort);
    const auto chameleon_repack =
        run(sharedatlas::PackingOracle::ChameleonLockedRepack);
    const auto fastatlas_repack =
        run(sharedatlas::PackingOracle::FastAtlasLockedRepack);

    REQUIRE(chameleon_repack.found_feasible);
    REQUIRE(fastatlas_repack.found_feasible);
    REQUIRE(chameleon_repack.packing.validation.valid);
    REQUIRE(fastatlas_repack.packing.validation.valid);
    REQUIRE(chameleon_repack.max_common_texel_scale + 1e-9 >=
            chameleon.max_common_texel_scale);
    REQUIRE(fastatlas_repack.max_common_texel_scale + 1e-9 >=
            fastatlas.max_common_texel_scale);
}

TEST_CASE("Source-UV packing input carries the texture-size scale cap") {
    sharedatlas::Mesh mesh = identity_square();
    for (Eigen::Vector2d& uv : mesh.texcoords) {
        uv *= 0.5;
    }
    const auto topology = sharedatlas::extract_uv_charts(mesh);
    const auto normalized = sharedatlas::make_packing_input(mesh, topology);
    const auto paper_input =
        sharedatlas::make_packing_input(mesh, topology, false);

    REQUIRE_FALSE(normalized.cap_texel_scale_to_resolution);
    REQUIRE(paper_input.cap_texel_scale_to_resolution);
    REQUIRE(paper_input.discrete_scale_steps == 64);
    REQUIRE(paper_input.total_world_area == Catch::Approx(0.25));

    const auto result = sharedatlas::find_max_common_texel_scale(
        paper_input, 64, 2, 1e-4, 24, true, 1, false,
        sharedatlas::PackingOracle::ChameleonReference);
    REQUIRE(result.found_feasible);
    REQUIRE(result.packing.validation.valid);
    REQUIRE(result.max_common_texel_scale == Catch::Approx(64.0));
    REQUIRE(result.packing.texels_per_unit == Catch::Approx(64.0));
    const auto xatlas = sharedatlas::find_max_common_texel_scale(
        paper_input, 64, 2, 1e-4, 24, true, 1, false,
        sharedatlas::PackingOracle::XatlasCommonScale);
    REQUIRE(xatlas.found_feasible);
    REQUIRE(xatlas.packing.validation.valid);
    REQUIRE(xatlas.max_common_texel_scale == Catch::Approx(64.0));
    REQUIRE(std::string(sharedatlas::packing_oracle_name(
                sharedatlas::PackingOracle::XatlasCommonScale)) ==
            "xatlas-common");
}

TEST_CASE("Fixed-scale packing keeps quality scale and minimizes texture area") {
    const sharedatlas::Mesh mesh = identity_square();
    const auto topology = sharedatlas::extract_uv_charts(mesh);
    const auto input = sharedatlas::make_packing_input(mesh, topology, false);
    const auto full = sharedatlas::pack_fixed_common_texel_scale(
        input, 128, 2, 64.0, true, 4, false,
        sharedatlas::PackingOracle::IntegerOnly);
    const auto half = sharedatlas::pack_fixed_common_texel_scale(
        input, 128, 2, 32.0, true, 4, false,
        sharedatlas::PackingOracle::IntegerOnly);
    REQUIRE(full.found_feasible);
    REQUIRE(half.found_feasible);
    REQUIRE(full.max_common_texel_scale == Catch::Approx(64.0));
    REQUIRE(half.max_common_texel_scale == Catch::Approx(32.0));
    REQUIRE(static_cast<std::uint64_t>(half.packing.width) *
                half.packing.height <
            static_cast<std::uint64_t>(full.packing.width) *
                full.packing.height);
}

TEST_CASE("FastAtlas port matches official shader folding semantics") {
    REQUIRE_FALSE(sharedatlas::fastatlas_shader_row_is_right_to_left(0));
    REQUIRE(sharedatlas::fastatlas_shader_row_is_right_to_left(1));
    REQUIRE(sharedatlas::fastatlas_shader_row_is_right_to_left(2));
    REQUIRE_FALSE(sharedatlas::fastatlas_shader_row_is_right_to_left(3));
    REQUIRE(sharedatlas::fastatlas_shader_row_is_right_to_left(4));
    REQUIRE(sharedatlas::fastatlas_shader_row_is_right_to_left(5));

    const std::vector<sharedatlas::FastAtlasShaderBox> boxes{
        {0, 6, 10}, {1, 6, 9}, {2, 6, 8}, {3, 6, 7}};
    const auto plan =
        sharedatlas::plan_fastatlas_shader_fold(boxes, 10, 0);
    REQUIRE(plan.rows ==
            std::vector<std::vector<int>>{{0, 1}, {2, 3}});
    REQUIRE(plan.overfill_scale_factor ==
            Catch::Approx(10.0 / 12.0).margin(1e-12));
    REQUIRE(sharedatlas::kFastAtlasOfficialShaderArchiveSha256 ==
            "00ce31f745a65d85867dd1d695fdbadedf82a63c124b3d1cacf5c16433cbe43a");
}
