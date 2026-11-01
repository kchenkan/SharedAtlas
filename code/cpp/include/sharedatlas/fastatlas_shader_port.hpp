#pragma once

#include <vector>

namespace sharedatlas {

struct FastAtlasShaderBox {
    int chart = -1;
    int padded_width = 0;
    int padded_height = 0;
};

struct FastAtlasShaderFoldPlan {
    std::vector<std::vector<int>> rows;
    double overfill_scale_factor = 1.0;
};

// Mirrors the condition in the official pushCharts.txt loop, whose first row
// uses i=-1 and subsequent rows use i=0,1,... .
bool fastatlas_shader_row_is_right_to_left(int zero_based_row);

// Deterministic CPU port of the official foldCharts.txt prefix-sum relaxation
// and computeOverFillFactor.txt row correction. Input boxes must already be in
// decreasing-height order, as produced by the official sorting stages.
FastAtlasShaderFoldPlan plan_fastatlas_shader_fold(
    const std::vector<FastAtlasShaderBox>& sorted_boxes,
    int atlas_width, int per_chart_gutter_px);

}  // namespace sharedatlas
