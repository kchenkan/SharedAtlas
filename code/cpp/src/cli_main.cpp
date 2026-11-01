#include <algorithm>
#include <charconv>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <nlohmann/json.hpp>

#include "sharedatlas/correspondence.hpp"
#include "sharedatlas/distortion.hpp"
#include "sharedatlas/mesh.hpp"
#include "sharedatlas/metrics.hpp"
#include "sharedatlas/raster_validator.hpp"
#include "sharedatlas/serialization.hpp"
#include "sharedatlas/self_overlap.hpp"
#include "sharedatlas/topology.hpp"

namespace {

int parse_positive_integer(const std::string& text, const char* option,
                           bool allow_zero = false) {
    int value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        (allow_zero ? value < 0 : value <= 0)) {
        throw std::invalid_argument(std::string(option) + " expects " +
                                    (allow_zero ? "a non-negative" : "a positive") +
                                    " integer");
    }
    return value;
}

double parse_limit(const std::string& text, const char* option) {
    std::size_t consumed = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &consumed);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string(option) + " expects a number >= 1");
    }
    if (consumed != text.size() || !(value >= 1.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(option) + " expects a finite number >= 1");
    }
    return value;
}

double parse_positive_double(const std::string& text, const char* option) {
    std::size_t consumed = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &consumed);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string(option) +
                                    " expects a positive number");
    }
    if (consumed != text.size() || !(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(option) +
                                    " expects a finite positive number");
    }
    return value;
}

sharedatlas::PackingOracle parse_packing_oracle(const std::string& text) {
    if (text == "hybrid") {
        return sharedatlas::PackingOracle::Hybrid;
    }
    if (text == "xatlas") {
        return sharedatlas::PackingOracle::XatlasOnly;
    }
    if (text == "xatlas-common") {
        return sharedatlas::PackingOracle::XatlasCommonScale;
    }
    if (text == "integer") {
        return sharedatlas::PackingOracle::IntegerOnly;
    }
    if (text == "quality-ensemble") {
        return sharedatlas::PackingOracle::QualityEnsemble;
    }
    if (text == "chameleon-reference" || text == "chameleon") {
        return sharedatlas::PackingOracle::ChameleonReference;
    }
    if (text == "fastatlas-official-shader") {
        return sharedatlas::PackingOracle::FastAtlasOfficialShaderPort;
    }
    if (text == "chameleon-locked-repack") {
        return sharedatlas::PackingOracle::ChameleonLockedRepack;
    }
    if (text == "fastatlas-locked-repack") {
        return sharedatlas::PackingOracle::FastAtlasLockedRepack;
    }
    if (text == "tabi-cpu-port") {
        return sharedatlas::PackingOracle::TabiCpuPort;
    }
    if (text == "tabi-inspired-proxy") {
        return sharedatlas::PackingOracle::TabiInspiredProxy;
    }
    throw std::invalid_argument(
        "--packing-oracle expects hybrid, xatlas, xatlas-common, integer, "
        "quality-ensemble, chameleon-reference, fastatlas-official-shader, "
        "chameleon-locked-repack, fastatlas-locked-repack, tabi-cpu-port, or "
        "tabi-inspired-proxy");
}

void write_comparison(const sharedatlas::MetricReport& baseline,
                      const sharedatlas::MetricReport& candidate,
                      const std::optional<int>& orbit_id,
                      const std::optional<std::vector<int>>& orbit_ids,
                      const std::filesystem::path& path) {
    const double ratio = baseline.max_common_texel_scale > 0.0
                             ? candidate.max_common_texel_scale /
                                   baseline.max_common_texel_scale
                             : 0.0;
    nlohmann::ordered_json json;
    json["comparison_type"] =
        (orbit_id.has_value() || orbit_ids.has_value())
            ? "fixed_synchronized_merge"
            : (candidate.method == "SharedAtlas ParetoBeam"
                   ? "hierarchical_pareto_beam"
                   : "packing_aware_local_search");
    if (orbit_id.has_value()) {
        json["boundary_orbit_id"] = *orbit_id;
    }
    if (orbit_ids.has_value()) {
        json["boundary_orbit_ids"] = *orbit_ids;
    }
    json["baseline"] = sharedatlas::metric_report_to_json(baseline);
    json[(orbit_id.has_value() || orbit_ids.has_value()) ? "merged"
                                                         : "optimized"] =
        sharedatlas::metric_report_to_json(candidate);
    json["linear_scale_gain_percent"] = 100.0 * (ratio - 1.0);
    json["texel_sample_gain_percent"] = 100.0 * (ratio * ratio - 1.0);
    const double texture_area_ratio = baseline.allocated_atlas_pixels > 0
        ? static_cast<double>(candidate.allocated_atlas_pixels) /
              static_cast<double>(baseline.allocated_atlas_pixels)
        : 0.0;
    json["allocated_texture_area_ratio"] = texture_area_ratio;
    json["allocated_texture_reduction_percent"] =
        100.0 * (1.0 - texture_area_ratio);
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Unable to open comparison output: " +
                                 path.string());
    }
    output << json.dump(2) << '\n';
    if (!output) {
        throw std::runtime_error("Failed while writing comparison: " +
                                 path.string());
    }
}

std::vector<int> parse_integer_list(const std::string& text,
                                    const char* option) {
    if (text.empty()) {
        throw std::invalid_argument(std::string(option) +
                                    " expects comma-separated orbit IDs");
    }
    std::vector<int> values;
    std::size_t start = 0;
    while (start < text.size()) {
        const std::size_t end = text.find(',', start);
        const std::string token = text.substr(
            start, end == std::string::npos ? std::string::npos : end - start);
        values.push_back(parse_positive_integer(token, option, true));
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
        if (start == text.size()) {
            throw std::invalid_argument(std::string(option) +
                                        " contains an empty orbit ID");
        }
    }
    std::sort(values.begin(), values.end());
    if (std::adjacent_find(values.begin(), values.end()) != values.end()) {
        throw std::invalid_argument(std::string(option) +
                                    " contains duplicate orbit IDs");
    }
    return values;
}

sharedatlas::ParetoBeamOptions make_beam_options(
    const sharedatlas::EvaluationOptions& options) {
    sharedatlas::ParetoBeamOptions beam;
    beam.resolution = options.resolution;
    beam.gutter_px = options.gutter_px;
    beam.beam_width = options.beam_width;
    beam.oracle_interval = options.beam_oracle_interval;
    beam.final_local_iterations = options.beam_final_local_iterations;
    beam.scale_search_relative_tolerance =
        options.scale_search_relative_tolerance;
    beam.scale_search_max_iterations = options.scale_search_max_iterations;
    beam.enable_merge_decisions = options.beam_enable_merge_decisions;
    beam.enable_reuse_decisions = options.beam_enable_reuse_decisions;
    beam.enable_pareto_pruning = options.beam_enable_pareto_pruning;
    beam.enable_packing_feedback = options.beam_enable_packing_feedback;
    beam.enable_final_local_refinement =
        options.beam_enable_final_local_refinement;
    beam.initialize_may_share_as_shared =
        options.initialize_may_share_as_shared;
    beam.allow_quarter_turn_rotation = options.allow_quarter_turn_rotation;
    beam.allow_free_rotation = options.allow_free_rotation;
    beam.packing_multi_start_count = options.packing_multi_start_count;
    beam.packing_oracle = options.packing_oracle;
    beam.run_unbounded_xatlas = options.run_unbounded_xatlas;
    beam.run_silhouette_compaction = options.run_silhouette_compaction;
    beam.normalize_chart_areas =
        !(options.paper_l2_protocol || options.texture_size_protocol);
    beam.minimize_texture_size = options.texture_size_protocol;
    beam.input_texture_resolution =
        options.input_texture_resolution > 0 ? options.input_texture_resolution
                                             : options.resolution;
    beam.fixed_input_texel_scale = options.fixed_input_texel_scale;
    beam.texture_scale_steps = options.texture_scale_steps;
    beam.max_paper_l2_stretch = options.max_paper_l2_stretch;
    beam.max_paper_linf_stretch = options.max_paper_linf_stretch;
    beam.adaptive_chart_scales = options.adaptive_chart_scales;
    beam.candidate_merge_orbits = options.beam_candidate_merge_orbits;
    beam.merge_constraints = options.merge_constraints;
    return beam;
}

void print_usage(std::ostream& output) {
    output << "Usage: sharedatlas_eval --mesh input.obj --resolution 1024 "
              "--gutter 4 --output result.json [--repeat-manifest repeats.json] "
              "[--uv-output final_uv.json] [--orbit-output orbits.json] "
              "[--merge-orbit ID --comparison-output comparison.json] "
              "[--local-search --max-search-iterations 20 "
              "--search-log search.json] "
              "[--pareto-beam --beam-width 16 --oracle-interval 2 "
              "--beam-log beam.json --candidate-merge-orbits 1,2,3] "
              "[--max-conformal 10 --max-area-stretch 10] "
              "[--free-rotation] [--packing-starts 8] "
              "[--packing-oracle hybrid|xatlas|xatlas-common|integer|chameleon-reference|"
              "quality-ensemble|fastatlas-official-shader|chameleon-locked-repack|"
              "fastatlas-locked-repack|tabi-cpu-port|tabi-inspired-proxy] "
              "[--unbounded-xatlas] "
              "[--silhouette-compaction] "
              "[--paper-l2-protocol | --texture-size-protocol "
              "--input-resolution 1024 --texture-scale 0.5 "
              "--texture-scale-steps 64 "
              "--max-paper-l2 1.1 --max-paper-linf 2] "
              "[--allow-density-increase] "
              "[--single-texture-scale] "
              "[--adaptive-chart-scales] "
              "[--adaptive-only] "
              "[--validate-repeat-manifest] "
              "[--validate-packed-uv packed_uv.json] "
              "[--input-validity-output source_validity.json] "
              "[--diagnostic-output validity.json]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path mesh_path;
        std::filesystem::path output_path;
        std::filesystem::path uv_output_path;
        std::filesystem::path orbit_output_path;
        std::filesystem::path comparison_output_path;
        std::filesystem::path search_log_path;
        std::filesystem::path beam_log_path;
        std::filesystem::path diagnostic_output_path;
        std::filesystem::path input_validity_output_path;
        std::filesystem::path validate_packed_uv_path;
        bool validate_repeat_manifest = false;
        sharedatlas::EvaluationOptions options;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--help" || argument == "-h") {
                print_usage(std::cout);
                return 0;
            }
            if (argument == "--local-search") {
                options.run_local_search = true;
                continue;
            }
            if (argument == "--pareto-beam") {
                options.run_pareto_beam = true;
                continue;
            }
            if (argument == "--disable-merge-decisions") {
                options.beam_enable_merge_decisions = false;
                continue;
            }
            if (argument == "--disable-reuse-decisions") {
                options.beam_enable_reuse_decisions = false;
                continue;
            }
            if (argument == "--disable-pareto-pruning") {
                options.beam_enable_pareto_pruning = false;
                continue;
            }
            if (argument == "--disable-packing-feedback") {
                options.beam_enable_packing_feedback = false;
                continue;
            }
            if (argument == "--disable-final-local") {
                options.beam_enable_final_local_refinement = false;
                continue;
            }
            if (argument == "--start-unshared") {
                options.initialize_may_share_as_shared = false;
                continue;
            }
            if (argument == "--disable-packing-rotation") {
                options.allow_quarter_turn_rotation = false;
                continue;
            }
            if (argument == "--free-rotation") {
                options.allow_free_rotation = true;
                continue;
            }
            if (argument == "--unbounded-xatlas") {
                options.run_unbounded_xatlas = true;
                continue;
            }
            if (argument == "--silhouette-compaction") {
                options.run_silhouette_compaction = true;
                continue;
            }
            if (argument == "--paper-l2-protocol") {
                options.paper_l2_protocol = true;
                continue;
            }
            if (argument == "--texture-size-protocol") {
                options.texture_size_protocol = true;
                continue;
            }
            if (argument == "--allow-density-increase") {
                options.allow_density_increase = true;
                continue;
            }
            if (argument == "--adaptive-chart-scales") {
                options.adaptive_chart_scales = true;
                continue;
            }
            if (argument == "--adaptive-only") {
                options.adaptive_only = true;
                continue;
            }
            if (argument == "--single-texture-scale") {
                options.single_texture_scale = true;
                continue;
            }
            if (argument == "--validate-repeat-manifest") {
                validate_repeat_manifest = true;
                continue;
            }
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value after " + argument);
            }
            const std::string value = argv[++i];
            if (argument == "--mesh") {
                mesh_path = value;
            } else if (argument == "--resolution") {
                options.resolution = parse_positive_integer(value, "--resolution");
            } else if (argument == "--input-resolution") {
                options.input_texture_resolution =
                    parse_positive_integer(value, "--input-resolution");
            } else if (argument == "--gutter") {
                options.gutter_px = parse_positive_integer(value, "--gutter", true);
            } else if (argument == "--output") {
                output_path = value;
            } else if (argument == "--repeat-manifest") {
                options.repeat_manifest = std::filesystem::path(value);
            } else if (argument == "--uv-output") {
                uv_output_path = value;
            } else if (argument == "--orbit-output") {
                orbit_output_path = value;
            } else if (argument == "--comparison-output") {
                comparison_output_path = value;
            } else if (argument == "--search-log") {
                search_log_path = value;
            } else if (argument == "--beam-log") {
                beam_log_path = value;
            } else if (argument == "--diagnostic-output") {
                diagnostic_output_path = value;
            } else if (argument == "--input-validity-output") {
                input_validity_output_path = value;
            } else if (argument == "--validate-packed-uv") {
                validate_packed_uv_path = value;
            } else if (argument == "--merge-orbit") {
                options.merge_boundary_orbit =
                    parse_positive_integer(value, "--merge-orbit", true);
            } else if (argument == "--merge-orbits") {
                options.merge_boundary_orbits =
                    parse_integer_list(value, "--merge-orbits");
            } else if (argument == "--candidate-merge-orbits") {
                options.beam_candidate_merge_orbits =
                    parse_integer_list(value, "--candidate-merge-orbits");
            } else if (argument == "--max-search-iterations") {
                options.local_search_max_iterations = parse_positive_integer(
                    value, "--max-search-iterations", true);
            } else if (argument == "--beam-width") {
                options.beam_width = parse_positive_integer(
                    value, "--beam-width");
            } else if (argument == "--oracle-interval") {
                options.beam_oracle_interval = parse_positive_integer(
                    value, "--oracle-interval", true);
            } else if (argument == "--final-local-iterations") {
                options.beam_final_local_iterations = parse_positive_integer(
                    value, "--final-local-iterations", true);
            } else if (argument == "--packing-starts") {
                options.packing_multi_start_count = parse_positive_integer(
                    value, "--packing-starts");
            } else if (argument == "--packing-oracle") {
                options.packing_oracle = parse_packing_oracle(value);
            } else if (argument == "--max-conformal") {
                options.merge_constraints.max_conformal_stretch =
                    parse_limit(value, "--max-conformal");
            } else if (argument == "--max-area-stretch") {
                options.merge_constraints.max_normalized_area_stretch =
                    parse_limit(value, "--max-area-stretch");
            } else if (argument == "--texture-scale") {
                options.fixed_input_texel_scale =
                    parse_positive_double(value, "--texture-scale");
            } else if (argument == "--texture-scale-steps") {
                options.texture_scale_steps = parse_positive_integer(
                    value, "--texture-scale-steps");
            } else if (argument == "--max-paper-l2") {
                options.max_paper_l2_stretch =
                    parse_limit(value, "--max-paper-l2");
            } else if (argument == "--max-paper-linf") {
                options.max_paper_linf_stretch =
                    parse_limit(value, "--max-paper-linf");
            } else {
                throw std::invalid_argument("Unknown option: " + argument);
            }
        }
        if (mesh_path.empty() ||
            (output_path.empty() && input_validity_output_path.empty() &&
             validate_packed_uv_path.empty() && !validate_repeat_manifest)) {
            print_usage(std::cerr);
            throw std::invalid_argument(
                "--mesh and either --output or --input-validity-output are required");
        }
        if (options.merge_boundary_orbit.has_value() &&
            options.merge_boundary_orbits.has_value()) {
            throw std::invalid_argument(
                "Use either --merge-orbit or --merge-orbits");
        }
        if (options.paper_l2_protocol && options.texture_size_protocol) {
            throw std::invalid_argument(
                "Choose only one of --paper-l2-protocol and "
                "--texture-size-protocol");
        }
        if (options.texture_size_protocol &&
            options.fixed_input_texel_scale > 1.0 &&
            !(options.allow_density_increase &&
              options.single_texture_scale &&
              !options.adaptive_chart_scales)) {
            throw std::invalid_argument(
                "--texture-scale cannot exceed 1 in texture-size mode; "
                "use --allow-density-increase with --single-texture-scale "
                "for a bounded canonical-reuse candidate");
        }
        if (options.adaptive_chart_scales &&
            !options.texture_size_protocol) {
            throw std::invalid_argument(
                "--adaptive-chart-scales requires --texture-size-protocol");
        }
        if (options.adaptive_only && !options.adaptive_chart_scales) {
            throw std::invalid_argument(
                "--adaptive-only requires --adaptive-chart-scales");
        }
        if (options.adaptive_only && options.single_texture_scale) {
            throw std::invalid_argument(
                "--adaptive-only and --single-texture-scale are mutually exclusive");
        }
        const bool has_fixed_merge = options.merge_boundary_orbit.has_value() ||
                                     options.merge_boundary_orbits.has_value();
        if (options.packing_oracle ==
                sharedatlas::PackingOracle::XatlasOnly &&
            (options.run_local_search || options.run_pareto_beam ||
             has_fixed_merge || options.run_silhouette_compaction)) {
            throw std::invalid_argument(
                "Native xatlas layout is an occupancy baseline and cannot "
                "drive topology search, synchronized merging, or exact-scale "
                "silhouette compaction");
        }
        if (options.packing_oracle ==
                sharedatlas::PackingOracle::IntegerOnly &&
            options.run_unbounded_xatlas) {
            throw std::invalid_argument(
                "--unbounded-xatlas is incompatible with the integer oracle");
        }
        if (static_cast<int>(options.run_local_search) +
                static_cast<int>(options.run_pareto_beam) +
                static_cast<int>(has_fixed_merge) >
            1) {
            throw std::invalid_argument(
                "Choose only one of --local-search, --pareto-beam, or --merge-orbit");
        }
        if (!comparison_output_path.empty() && !options.run_local_search &&
            !options.run_pareto_beam &&
            !has_fixed_merge) {
            throw std::invalid_argument(
                "--comparison-output requires an optimizer or fixed merge");
        }
        if (!search_log_path.empty() && !options.run_local_search) {
            throw std::invalid_argument(
                "--search-log requires --local-search");
        }
        if (!beam_log_path.empty() && !options.run_pareto_beam) {
            throw std::invalid_argument("--beam-log requires --pareto-beam");
        }
        if (!options.beam_candidate_merge_orbits.empty() &&
            !options.run_pareto_beam) {
            throw std::invalid_argument(
                "--candidate-merge-orbits requires --pareto-beam");
        }

        if (validate_repeat_manifest) {
            if (!options.repeat_manifest.has_value()) {
                throw std::invalid_argument(
                    "--validate-repeat-manifest requires --repeat-manifest");
            }
            const sharedatlas::Mesh mesh = sharedatlas::load_obj(mesh_path);
            const sharedatlas::RepeatModel repeats =
                sharedatlas::load_repeat_manifest(*options.repeat_manifest, mesh);
            std::size_t member_count = 0;
            std::size_t reused_face_instances = 0;
            for (const sharedatlas::RepeatGroup& group : repeats.groups) {
                member_count += group.members.size();
                const sharedatlas::MeshComponent& canonical =
                    repeats.components.at(
                        static_cast<std::size_t>(group.canonical_component_id));
                reused_face_instances += canonical.faces.size() *
                                         group.members.size();
            }
            nlohmann::ordered_json json{
                {"valid", true},
                {"component_count", repeats.components.size()},
                {"repeat_group_count", repeats.groups.size()},
                {"repeat_member_count", member_count},
                {"reused_face_instances", reused_face_instances},
                {"relative_tolerance", repeats.relative_tolerance},
                {"scope", "exact proper-rigid repeat correspondence certificate"}};
            if (!diagnostic_output_path.empty()) {
                if (diagnostic_output_path.has_parent_path()) {
                    std::filesystem::create_directories(
                        diagnostic_output_path.parent_path());
                }
                std::ofstream output(diagnostic_output_path);
                if (!output) {
                    throw std::runtime_error(
                        "Unable to open repeat validation output: " +
                        diagnostic_output_path.string());
                }
                output << json.dump(2) << '\n';
            } else {
                std::cout << json.dump(2) << '\n';
            }
            return 0;
        }

        if (!input_validity_output_path.empty()) {
            const sharedatlas::Mesh mesh = sharedatlas::load_obj(mesh_path);
            const sharedatlas::ChartTopology topology =
                sharedatlas::extract_uv_charts(mesh);
            const sharedatlas::DistortionSummary distortion =
                sharedatlas::compute_distortion(mesh, topology);
            const sharedatlas::SelfOverlapResult overlap =
                sharedatlas::detect_self_overlap(mesh, topology);
            const bool valid = distortion.degenerate_3d_count == 0 &&
                               distortion.degenerate_uv_count == 0 &&
                               distortion.flip_count == 0 &&
                               overlap.overlapping_triangle_pairs.empty();
            nlohmann::ordered_json json{
                {"valid", valid},
                {"triangle_count", mesh.triangles.size()},
                {"chart_count", topology.chart_count},
                {"degenerate_3d_count", distortion.degenerate_3d_count},
                {"degenerate_uv_count", distortion.degenerate_uv_count},
                {"flip_count", distortion.flip_count},
                {"flip_free", distortion.flip_count == 0},
                {"geometric_self_overlap_pair_count",
                 overlap.overlapping_triangle_pairs.size()},
                {"geometric_self_overlap_area", overlap.overlap_area},
                {"scope",
                 "packing-invariant source face-corner UV parameterization"}};
            if (input_validity_output_path.has_parent_path()) {
                std::filesystem::create_directories(
                    input_validity_output_path.parent_path());
            }
            std::ofstream output(input_validity_output_path);
            if (!output) {
                throw std::runtime_error(
                    "Unable to open input validity output: " +
                    input_validity_output_path.string());
            }
            output << json.dump(2) << '\n';
            std::cout << "Wrote " << input_validity_output_path.string()
                      << " (valid=" << (valid ? "true" : "false") << ")\n";
            return valid ? 0 : 2;
        }

        if (!validate_packed_uv_path.empty()) {
            std::ifstream input(validate_packed_uv_path);
            if (!input) {
                throw std::runtime_error(
                    "Unable to open packed UV input: " +
                    validate_packed_uv_path.string());
            }
            nlohmann::ordered_json document;
            input >> document;
            const int width = document.at("atlas_width").get<int>();
            const int height = document.at("atlas_height").get<int>();
            if (width <= 0 || height <= 0) {
                throw std::runtime_error(
                    "Packed UV input has invalid atlas dimensions");
            }
            sharedatlas::Mesh packed_mesh = sharedatlas::load_obj(mesh_path);
            packed_mesh.texcoords.clear();
            // Packed UV JSON stores face-corner coordinates and does not
            // require explicit chart IDs.  Reconstruct UV adjacency by
            // welding corners only when both their 3D vertex and exact UV
            // coordinate agree.  Welding by UV alone could connect unrelated
            // geometry; keeping every corner unique would incorrectly turn
            // every triangle into a chart and report zero inter-chart gutter.
            std::map<std::tuple<int, double, double>, int> welded_texcoords;
            std::vector<bool> assigned(packed_mesh.triangles.size(), false);
            std::vector<int> declared_chart_ids(
                packed_mesh.triangles.size(), -1);
            std::vector<int> declared_canonical_faces(
                packed_mesh.triangles.size(), -1);
            for (const auto& face_document : document.at("faces")) {
                const int face = face_document.at("face").get<int>();
                if (face < 0 ||
                    face >= static_cast<int>(packed_mesh.triangles.size()) ||
                    assigned.at(static_cast<std::size_t>(face))) {
                    throw std::runtime_error(
                        "Packed UV input has a duplicate or invalid face id");
                }
                assigned[static_cast<std::size_t>(face)] = true;
                if (face_document.contains("chart")) {
                    const int chart = face_document.at("chart").get<int>();
                    if (chart < 0) {
                        throw std::runtime_error(
                            "Packed UV input has a negative chart id");
                    }
                    declared_chart_ids[static_cast<std::size_t>(face)] = chart;
                }
                if (face_document.contains("canonical_face")) {
                    const int canonical_face =
                        face_document.at("canonical_face").get<int>();
                    if (canonical_face < 0) {
                        throw std::runtime_error(
                            "Packed UV input has a negative canonical face id");
                    }
                    declared_canonical_faces[static_cast<std::size_t>(face)] =
                        canonical_face;
                }
                const auto& uv = face_document.at("uv");
                if (!uv.is_array() || uv.size() != 3) {
                    throw std::runtime_error(
                        "Packed UV face must contain three coordinates");
                }
                for (int corner = 0; corner < 3; ++corner) {
                    double u = uv.at(corner).at(0).get<double>();
                    double v = uv.at(corner).at(1).get<double>();
                    if (!std::isfinite(u) || !std::isfinite(v)) {
                        throw std::runtime_error(
                            "Packed UV input contains a non-finite coordinate");
                    }
                    // Normalize signed zero so numerically identical corners
                    // have one deterministic map key.
                    if (u == 0.0) {
                        u = 0.0;
                    }
                    if (v == 0.0) {
                        v = 0.0;
                    }
                    const int position =
                        packed_mesh.triangles[static_cast<std::size_t>(face)]
                            .position_indices[static_cast<std::size_t>(corner)];
                    const auto key = std::make_tuple(position, u, v);
                    const auto iterator = welded_texcoords.find(key);
                    int texcoord = 0;
                    if (iterator == welded_texcoords.end()) {
                        texcoord = static_cast<int>(packed_mesh.texcoords.size());
                        packed_mesh.texcoords.emplace_back(u, v);
                        welded_texcoords.emplace(key, texcoord);
                    } else {
                        texcoord = iterator->second;
                    }
                    packed_mesh.triangles[static_cast<std::size_t>(face)]
                        .texcoord_indices[static_cast<std::size_t>(corner)] =
                        texcoord;
                }
            }
            if (std::find(assigned.begin(), assigned.end(), false) !=
                assigned.end()) {
                throw std::runtime_error(
                    "Packed UV input does not contain every source face");
            }
            const sharedatlas::ChartTopology physical_topology =
                sharedatlas::extract_uv_charts(packed_mesh);
            sharedatlas::ChartTopology raster_topology;
            if (std::find(declared_chart_ids.begin(),
                          declared_chart_ids.end(), -1) ==
                declared_chart_ids.end()) {
                raster_topology.triangle_chart_ids = declared_chart_ids;
                raster_topology.chart_count =
                    1 + *std::max_element(declared_chart_ids.begin(),
                                          declared_chart_ids.end());
            } else {
                if (std::find_if(declared_chart_ids.begin(),
                                 declared_chart_ids.end(),
                                 [](int value) { return value >= 0; }) !=
                    declared_chart_ids.end()) {
                    throw std::runtime_error(
                        "Packed UV input declares charts for only some faces");
                }
                raster_topology = physical_topology;
            }
            const bool has_canonical_faces =
                std::find(declared_canonical_faces.begin(),
                          declared_canonical_faces.end(), -1) ==
                declared_canonical_faces.end();
            if (!has_canonical_faces &&
                std::find_if(declared_canonical_faces.begin(),
                             declared_canonical_faces.end(),
                             [](int value) { return value >= 0; }) !=
                    declared_canonical_faces.end()) {
                throw std::runtime_error(
                    "Packed UV input declares canonical ids for only some faces");
            }
            const sharedatlas::DistortionSummary distortion =
                sharedatlas::compute_distortion(packed_mesh, physical_topology);
            const sharedatlas::SelfOverlapResult overlap =
                sharedatlas::detect_self_overlap(packed_mesh, physical_topology);
            std::vector<sharedatlas::PackedTriangle> triangles;
            triangles.reserve(packed_mesh.triangles.size());
            std::map<int, std::pair<int, std::array<Eigen::Vector2d, 3>>>
                canonical_triangles;
            for (std::size_t face = 0; face < packed_mesh.triangles.size();
                 ++face) {
                sharedatlas::PackedTriangle packed;
                packed.chart_id = raster_topology.triangle_chart_ids.at(face);
                packed.triangle_id =
                    has_canonical_faces
                        ? declared_canonical_faces.at(face)
                        : static_cast<int>(face);
                packed.source_face_id = static_cast<int>(face);
                const sharedatlas::Triangle& source =
                    packed_mesh.triangles[face];
                for (int corner = 0; corner < 3; ++corner) {
                    const Eigen::Vector2d normalized =
                        packed_mesh.texcoords.at(
                            source.texcoord_indices[static_cast<std::size_t>(
                                corner)]);
                    packed.vertices[static_cast<std::size_t>(corner)] =
                        Eigen::Vector2d(normalized.x() * width,
                                        normalized.y() * height);
                }
                if (has_canonical_faces) {
                    const auto [iterator, inserted] =
                        canonical_triangles.emplace(
                            packed.triangle_id,
                            std::make_pair(packed.chart_id, packed.vertices));
                    if (!inserted) {
                        if (iterator->second.first != packed.chart_id) {
                            throw std::runtime_error(
                                "One canonical face belongs to multiple charts");
                        }
                        auto expected = iterator->second.second;
                        auto actual = packed.vertices;
                        const auto compare_vertex =
                            [](const Eigen::Vector2d& left,
                               const Eigen::Vector2d& right) {
                                if (left.x() != right.x()) {
                                    return left.x() < right.x();
                                }
                                return left.y() < right.y();
                            };
                        std::sort(expected.begin(), expected.end(),
                                  compare_vertex);
                        std::sort(actual.begin(), actual.end(),
                                  compare_vertex);
                        for (int corner = 0; corner < 3; ++corner) {
                            if (!expected[static_cast<std::size_t>(corner)]
                                     .isApprox(
                                         actual[static_cast<std::size_t>(corner)],
                                         1e-9)) {
                                throw std::runtime_error(
                                    "Canonical face copies disagree in packed UV");
                            }
                        }
                        continue;
                    }
                }
                triangles.push_back(packed);
            }
            const sharedatlas::RasterValidationResult raster =
                sharedatlas::validate_raster(triangles, width, height,
                                             options.gutter_px);
            const bool valid = distortion.degenerate_3d_count == 0 &&
                               distortion.degenerate_uv_count == 0 &&
                               distortion.flip_count == 0 &&
                               overlap.overlapping_triangle_pairs.empty() &&
                               raster.valid;
            nlohmann::ordered_json json{
                {"valid", valid},
                {"triangle_count", packed_mesh.triangles.size()},
                {"chart_count", raster_topology.chart_count},
                {"canonical_triangle_count", triangles.size()},
                {"atlas_width", width},
                {"atlas_height", height},
                {"degenerate_3d_count", distortion.degenerate_3d_count},
                {"degenerate_uv_count", distortion.degenerate_uv_count},
                {"flip_count", distortion.flip_count},
                {"geometric_self_overlap_pair_count",
                 overlap.overlapping_triangle_pairs.size()},
                {"geometric_self_overlap_area", overlap.overlap_area},
                {"raster_valid", raster.valid},
                {"self_overlap_pixels", raster.self_overlap_pixels},
                {"inter_chart_overlap_pixels",
                 raster.inter_chart_overlap_pixels},
                {"out_of_bounds_pixels", raster.out_of_bounds_pixels},
                {"geometry_out_of_bounds", raster.geometry_out_of_bounds},
                {"minimum_gutter_px", raster.minimum_gutter_px},
                {"unique_covered_pixels", raster.unique_covered_pixels},
                {"occupancy", raster.occupancy},
                {"requested_gutter_px", options.gutter_px},
                {"scope", "independent packed UV geometry and raster gate"}};
            if (!diagnostic_output_path.empty()) {
                if (diagnostic_output_path.has_parent_path()) {
                    std::filesystem::create_directories(
                        diagnostic_output_path.parent_path());
                }
                std::ofstream output(diagnostic_output_path);
                if (!output) {
                    throw std::runtime_error(
                        "Unable to open packed UV validation output: " +
                        diagnostic_output_path.string());
                }
                output << json.dump(2) << '\n';
            } else {
                std::cout << json.dump(2) << '\n';
            }
            return valid ? 0 : 2;
        }

        const sharedatlas::EvaluationArtifacts artifacts =
            sharedatlas::evaluate_mesh_with_artifacts(mesh_path, options);
        const sharedatlas::MetricReport& report = artifacts.metrics;
        sharedatlas::write_metric_report(report, output_path);
        if (!diagnostic_output_path.empty()) {
            if (diagnostic_output_path.has_parent_path()) {
                std::filesystem::create_directories(
                    diagnostic_output_path.parent_path());
            }
            const sharedatlas::ValidityDiagnostics& diagnostics =
                artifacts.validity_diagnostics;
            nlohmann::ordered_json json{
                {"valid", report.valid},
                {"degenerate_3d_count", diagnostics.degenerate_3d_count},
                {"degenerate_uv_count", diagnostics.degenerate_uv_count},
                {"geometric_self_overlap_pair_count",
                 diagnostics.geometric_self_overlap_pair_count},
                {"geometric_self_overlap_area",
                 diagnostics.geometric_self_overlap_area},
                {"scale_found_feasible", diagnostics.scale_found_feasible},
                {"packer_feasible", diagnostics.packer_feasible},
                {"raster_valid", diagnostics.raster_valid},
                {"flip_free", report.flip_count == 0},
                {"conformal_within_limit",
                 diagnostics.conformal_within_limit},
                {"area_stretch_within_limit",
                 diagnostics.area_stretch_within_limit},
                {"paper_l2_within_limit",
                 diagnostics.paper_l2_within_limit},
                {"paper_linf_within_limit",
                 diagnostics.paper_linf_within_limit},
                {"reuse_uv_consistent", diagnostics.reuse_uv_consistent},
                {"packer_failure_reason",
                 diagnostics.packer_failure_reason},
                {"attempted_atlas_count",
                 diagnostics.attempted_atlas_count},
                {"attempted_width", diagnostics.attempted_width},
                {"attempted_height", diagnostics.attempted_height},
                {"attempted_scale_preserved",
                 diagnostics.attempted_scale_preserved}};
            std::ofstream output(diagnostic_output_path);
            if (!output) {
                throw std::runtime_error(
                    "Unable to open diagnostic output: " +
                    diagnostic_output_path.string());
            }
            output << json.dump(2) << '\n';
        }
        if (!uv_output_path.empty() && artifacts.final_uv_layout.has_value()) {
            std::vector<int> merged_boundary_orbits;
            std::vector<int> canonical_components;
            if (artifacts.pareto_beam.has_value()) {
                merged_boundary_orbits =
                    artifacts.pareto_beam->best_state.merged_boundary_orbits;
                canonical_components = artifacts.pareto_beam->best_state
                                           .canonical_repeat_components;
            } else if (artifacts.local_search.has_value()) {
                merged_boundary_orbits =
                    artifacts.local_search->best_state.merged_boundary_orbits;
                canonical_components = artifacts.local_search->best_state
                                           .canonical_repeat_components;
            } else if (options.merge_boundary_orbits.has_value()) {
                merged_boundary_orbits = *options.merge_boundary_orbits;
            } else if (options.merge_boundary_orbit.has_value()) {
                merged_boundary_orbits = {*options.merge_boundary_orbit};
            }
            sharedatlas::write_final_uv_layout(
                *artifacts.final_uv_layout, artifacts.repeat_model,
                report.mesh_id, uv_output_path, artifacts.share_decisions,
                merged_boundary_orbits, canonical_components);
        }
        if (!orbit_output_path.empty()) {
            sharedatlas::write_orbit_graph(artifacts.orbit_graph,
                                           orbit_output_path);
        }
        if (!comparison_output_path.empty()) {
            sharedatlas::EvaluationOptions baseline_options = options;
            baseline_options.merge_boundary_orbit.reset();
            baseline_options.merge_boundary_orbits.reset();
            baseline_options.run_local_search = false;
            baseline_options.run_pareto_beam = false;
            const sharedatlas::MetricReport baseline =
                sharedatlas::evaluate_mesh(mesh_path, baseline_options);
            write_comparison(baseline, report, options.merge_boundary_orbit,
                             options.merge_boundary_orbits,
                             comparison_output_path);
        }
        if (!search_log_path.empty()) {
            if (!artifacts.local_search.has_value()) {
                throw std::logic_error(
                    "Local-search artifacts were not produced");
            }
            sharedatlas::LocalSearchOptions search_options;
            search_options.resolution = options.resolution;
            search_options.gutter_px = options.gutter_px;
            search_options.max_iterations =
                options.local_search_max_iterations;
            search_options.scale_search_relative_tolerance =
                options.scale_search_relative_tolerance;
            search_options.scale_search_max_iterations =
                options.scale_search_max_iterations;
            search_options.allow_quarter_turn_rotation =
                options.allow_quarter_turn_rotation;
            search_options.allow_free_rotation = options.allow_free_rotation;
            search_options.packing_multi_start_count =
                options.packing_multi_start_count;
            search_options.packing_oracle = options.packing_oracle;
            search_options.run_unbounded_xatlas =
                options.run_unbounded_xatlas;
            search_options.run_silhouette_compaction =
                options.run_silhouette_compaction;
            search_options.normalize_chart_areas =
                !(options.paper_l2_protocol || options.texture_size_protocol);
            search_options.minimize_texture_size =
                options.texture_size_protocol;
            search_options.input_texture_resolution =
                options.input_texture_resolution > 0
                    ? options.input_texture_resolution
                    : options.resolution;
            search_options.fixed_input_texel_scale =
                options.fixed_input_texel_scale;
            search_options.texture_scale_steps =
                options.texture_scale_steps;
            search_options.max_paper_l2_stretch =
                options.max_paper_l2_stretch;
            search_options.max_paper_linf_stretch =
                options.max_paper_linf_stretch;
            search_options.adaptive_chart_scales =
                options.adaptive_chart_scales;
            search_options.merge_constraints = options.merge_constraints;
            sharedatlas::write_search_log(
                *artifacts.local_search, artifacts.repeat_model,
                search_options, search_log_path);
        }
        if (!beam_log_path.empty()) {
            if (!artifacts.pareto_beam.has_value()) {
                throw std::logic_error("Pareto-beam artifacts were not produced");
            }
            sharedatlas::write_beam_search_log(
                *artifacts.pareto_beam, artifacts.repeat_model,
                make_beam_options(options), beam_log_path);
        }
        std::cout << "Wrote " << output_path.string() << " (valid="
                  << (report.valid ? "true" : "false")
                  << ", max_common_texel_scale="
                  << report.max_common_texel_scale << ")\n";
        return report.valid ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "sharedatlas_eval: " << error.what() << '\n';
        return 1;
    }
}
