#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "sharedatlas/mesh.hpp"
#include "sharedatlas/raster_validator.hpp"
#include "sharedatlas/topology.hpp"

namespace sharedatlas {

enum class PackingOracle {
    Hybrid,
    XatlasOnly,
    XatlasCommonScale,
    IntegerOnly,
    // Area-first ensemble used by SharedAtlas: compare the certified integer
    // and silhouette layouts against the Chameleon and FastAtlas paper ports
    // at the same prescribed chart scales.
    QualityEnsemble,
    ChameleonReference,
    FastAtlasOfficialShaderPort,
    // Preserve the reference packer's selected orientation for every chart,
    // then rerun SharedAtlas placement/scale search without further rotation.
    // These are SharedAtlas candidates, not reference-baseline results.
    ChameleonLockedRepack,
    FastAtlasLockedRepack,
    // Independent sequential CPU implementation of TABI's published packing
    // pipeline. This is paper-derived code, not the authors' unreleased GPU
    // implementation.
    TabiCpuPort,
    TabiInspiredProxy,
};

const char* packing_oracle_name(PackingOracle oracle);

struct PackingVertex {
    // Packing keeps charts separated by synthetic offsets that can be hundreds
    // of UV units.  Double precision is required so sub-texel triangles retain
    // their shape after those offsets are applied and later removed.
    Eigen::Vector2d uv = Eigen::Vector2d::Zero();
};

struct PackingInput {
    std::vector<PackingVertex> vertices;
    std::vector<int> vertex_chart_ids;
    std::vector<std::uint32_t> indices;
    std::vector<std::uint32_t> face_chart_ids;
    std::vector<int> face_source_ids;
    double total_world_area = 0.0;
    int chart_count = 0;
    bool cap_texel_scale_to_resolution = false;
    int discrete_scale_steps = 0;
};

struct PackOptions {
    int resolution = 1024;
    int gutter_px = 4;
    double texels_per_unit = 1.0;
    bool allow_quarter_turn_rotation = true;
    bool allow_free_rotation = false;
    bool pack_unbounded_single_atlas = false;
    bool estimate_texels_per_unit = false;
    bool keep_native_chart_scales = false;
    // Keep xatlas' integer-pixel extent rounding at a requested common scale.
    // The paper L2 evaluator measures the resulting sub-pixel stretch.
    bool accept_pixel_rounded_chart_scales = false;
    bool brute_force = true;
};

struct PackResult {
    bool feasible = false;
    double texels_per_unit = 0.0;
    int atlas_count = 0;
    int width = 0;
    int height = 0;
    bool scale_preserved = false;
    std::vector<PackedTriangle> triangles;
    RasterValidationResult validation;
    double packer_time_ms = 0.0;
    std::string failure_reason;
};

// By default, uniformly normalizes each recovered chart so its absolute UV
// area equals its world-space area.  With normalize_chart_areas=false, keeps
// the source UV scale and caps later scale search to one input-size atlas, as
// required by the FastAtlas/TABI L2-stretch evaluation protocol.
PackingInput make_packing_input(const Mesh& mesh, const ChartTopology& topology,
                                bool normalize_chart_areas = true);

PackResult pack_with_xatlas(const PackingInput& input, const PackOptions& options);

// Tries deterministic chart-order variants at one fixed scale and returns the
// feasible padded rectangle with the smallest allocated pixel area.
PackResult pack_with_xatlas_multistart(const PackingInput& input,
                                       const PackOptions& options,
                                       int max_starts = 4);

struct ScalarSearchResult {
    bool found_feasible = false;
    double value = 0.0;
    int iterations = 0;
};

ScalarSearchResult maximize_monotonic_feasible(
    const std::function<bool(double)>& feasible, double feasible_lower,
    double infeasible_upper, double relative_tolerance = 1e-4,
    int max_iterations = 48);

struct MaxScaleResult {
    bool found_feasible = false;
    double max_common_texel_scale = 0.0;
    // Texture-size runs may use a different source-relative scale per
    // canonical chart.  For uniform packings these are both equal to
    // max_common_texel_scale.  They make adaptive allocations auditable
    // without pretending that a heterogeneous layout has one common scale.
    double minimum_chart_texel_scale = 0.0;
    double maximum_chart_texel_scale = 0.0;
    bool adaptive_chart_scales = false;
    PackResult packing;
    int iterations = 0;
    double accumulated_packer_time_ms = 0.0;
};

MaxScaleResult find_max_common_texel_scale(const PackingInput& input,
                                           int resolution, int gutter_px,
                                           double relative_tolerance = 1e-3,
                                           int max_iterations = 32,
                                           bool allow_quarter_turn_rotation = true,
                                           int multi_start_count = 4,
                                           bool allow_free_rotation = false,
                                           PackingOracle oracle = PackingOracle::Hybrid,
                                           bool run_unbounded_xatlas = false,
                                           bool run_silhouette_compaction = false);

// Packs at one prescribed common texel scale and returns the certified layout
// with the smallest allocated rectangle. Unlike max-scale packing, this never
// inflates a successful layout to consume the available texture budget.
MaxScaleResult pack_fixed_common_texel_scale(
    const PackingInput& input, int resolution, int gutter_px,
    double common_texel_scale, bool allow_quarter_turn_rotation = true,
    int multi_start_count = 4, bool allow_free_rotation = false,
    PackingOracle oracle = PackingOracle::Hybrid,
    bool run_unbounded_xatlas = false,
    bool run_silhouette_compaction = false);

}  // namespace sharedatlas
