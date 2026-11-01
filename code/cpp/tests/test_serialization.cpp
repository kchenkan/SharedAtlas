#include <catch2/catch_test_macros.hpp>

#include <set>
#include <string>

#include "sharedatlas/serialization.hpp"

TEST_CASE("Metric JSON contains exactly the specified top-level fields") {
    sharedatlas::MetricReport report;
    report.mesh_id = "fixture";
    const auto json = sharedatlas::metric_report_to_json(report);
    const std::set<std::string> expected{
        "mesh_id", "method", "resolution", "input_texture_resolution",
        "atlas_width", "atlas_height",
        "allocated_atlas_pixels", "gutter_px", "valid",
        "max_common_texel_scale", "minimum_chart_texel_scale",
        "maximum_chart_texel_scale", "adaptive_chart_scales",
        "effective_texel_density",
        "paper_l2_stretch", "paper_linf_stretch",
        "output_to_input_texel_ratio", "texture_compression_ratio",
        "unique_stored_pixels", "gutter_aware_occupancy", "reuse_factor",
        "physical_chart_count", "canonical_chart_count", "seam_length_raw",
        "seam_length_normalized", "symmetric_dirichlet_mean", "conformal_p95",
        "conformal_max", "area_stretch_p95", "area_stretch_max", "flip_count",
        "self_overlap_pixels", "inter_chart_overlap_pixels",
        "out_of_bounds_pixels", "minimum_gutter_px", "runtime_ms",
        "peak_memory_mb"};
    std::set<std::string> actual;
    for (const auto& [key, value] : json.items()) {
        actual.insert(key);
        (void)value;
    }
    REQUIRE(actual == expected);
    REQUIRE(json.at("runtime_ms").size() == 6);
}
