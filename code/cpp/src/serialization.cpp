#include "sharedatlas/serialization.hpp"

#include <fstream>
#include <stdexcept>

namespace sharedatlas {

nlohmann::ordered_json metric_report_to_json(const MetricReport& report) {
    nlohmann::ordered_json json;
    json["mesh_id"] = report.mesh_id;
    json["method"] = report.method;
    json["resolution"] = report.resolution;
    json["input_texture_resolution"] = report.input_texture_resolution;
    json["atlas_width"] = report.atlas_width;
    json["atlas_height"] = report.atlas_height;
    json["allocated_atlas_pixels"] = report.allocated_atlas_pixels;
    json["gutter_px"] = report.gutter_px;
    json["valid"] = report.valid;
    json["max_common_texel_scale"] = report.max_common_texel_scale;
    json["minimum_chart_texel_scale"] = report.minimum_chart_texel_scale;
    json["maximum_chart_texel_scale"] = report.maximum_chart_texel_scale;
    json["adaptive_chart_scales"] = report.adaptive_chart_scales;
    json["effective_texel_density"] = report.effective_texel_density;
    json["paper_l2_stretch"] = report.paper_l2_stretch;
    json["paper_linf_stretch"] = report.paper_linf_stretch;
    json["output_to_input_texel_ratio"] =
        report.output_to_input_texel_ratio;
    json["texture_compression_ratio"] = report.texture_compression_ratio;
    json["unique_stored_pixels"] = report.unique_stored_pixels;
    json["gutter_aware_occupancy"] = report.gutter_aware_occupancy;
    json["reuse_factor"] = report.reuse_factor;
    json["physical_chart_count"] = report.physical_chart_count;
    json["canonical_chart_count"] = report.canonical_chart_count;
    json["seam_length_raw"] = report.seam_length_raw;
    json["seam_length_normalized"] = report.seam_length_normalized;
    json["symmetric_dirichlet_mean"] = report.symmetric_dirichlet_mean;
    json["conformal_p95"] = report.conformal_p95;
    json["conformal_max"] = report.conformal_max;
    json["area_stretch_p95"] = report.area_stretch_p95;
    json["area_stretch_max"] = report.area_stretch_max;
    json["flip_count"] = report.flip_count;
    json["self_overlap_pixels"] = report.self_overlap_pixels;
    json["inter_chart_overlap_pixels"] = report.inter_chart_overlap_pixels;
    json["out_of_bounds_pixels"] = report.out_of_bounds_pixels;
    json["minimum_gutter_px"] = report.minimum_gutter_px;
    json["runtime_ms"] = nlohmann::ordered_json{
        {"preprocess", report.runtime_ms.preprocess},
        {"matching", report.runtime_ms.matching},
        {"parameterization", report.runtime_ms.parameterization},
        {"search", report.runtime_ms.search},
        {"packing", report.runtime_ms.packing},
        {"total", report.runtime_ms.total}};
    json["peak_memory_mb"] = report.peak_memory_mb;
    return json;
}

void write_metric_report(const MetricReport& report,
                         const std::filesystem::path& path) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Unable to open metric output: " + path.string());
    }
    output << metric_report_to_json(report).dump(2) << '\n';
    if (!output) {
        throw std::runtime_error("Failed while writing metric output: " + path.string());
    }
}

}  // namespace sharedatlas
