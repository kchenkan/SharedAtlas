#include "sharedatlas/fastatlas_shader_port.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sharedatlas {

bool fastatlas_shader_row_is_right_to_left(int zero_based_row) {
    if (zero_based_row < 0) {
        throw std::invalid_argument("FastAtlas row index cannot be negative");
    }
    // Official pushCharts.txt iterates i=-1 for row zero, then i=0,1,...
    // and evaluates: i >= 0 && (i % 3 != 2).
    const int shader_i = zero_based_row - 1;
    return shader_i >= 0 && (shader_i % 3 != 2);
}

FastAtlasShaderFoldPlan plan_fastatlas_shader_fold(
    const std::vector<FastAtlasShaderBox>& sorted_boxes,
    int atlas_width, int per_chart_gutter_px) {
    if (atlas_width <= 0 || per_chart_gutter_px < 0) {
        throw std::invalid_argument("Invalid FastAtlas fold dimensions");
    }
    FastAtlasShaderFoldPlan plan;
    if (sorted_boxes.empty()) {
        return plan;
    }

    // foldCharts.txt consumes an exclusive prefix sum of sorted chart widths.
    // A row pivot is emitted whenever the next chart start crosses an atlas
    // boundary. This deliberately permits the pivot chart to overfill.
    long long prefix = 0;
    plan.rows.emplace_back();
    for (std::size_t index = 0; index < sorted_boxes.size(); ++index) {
        const FastAtlasShaderBox& box = sorted_boxes[index];
        if (box.chart < 0 || box.padded_width <= 0 ||
            box.padded_height <= 0 || box.padded_width > atlas_width) {
            throw std::invalid_argument("Invalid FastAtlas chart box");
        }
        plan.rows.back().push_back(box.chart);
        const long long current_row = prefix / atlas_width;
        prefix += box.padded_width;
        const long long next_row = prefix / atlas_width;
        if (index + 1 < sorted_boxes.size() && next_row != current_row) {
            plan.rows.emplace_back();
        }
    }

    // computeOverFillFactor.txt computes one global correction from the most
    // overfilled row. Gutters stay fixed while chart content is downscaled.
    std::size_t box_index = 0;
    for (const std::vector<int>& row : plan.rows) {
        long long content_width = 0;
        for (std::size_t offset = 0; offset < row.size(); ++offset) {
            const FastAtlasShaderBox& box = sorted_boxes.at(box_index++);
            const int content =
                box.padded_width - 2 * per_chart_gutter_px;
            content_width += std::max(1, content);
        }
        const long long fixed_gutter_width =
            2LL * per_chart_gutter_px * static_cast<long long>(row.size());
        const long long content_allowance =
            static_cast<long long>(atlas_width) - fixed_gutter_width;
        if (content_allowance <= 0) {
            plan.overfill_scale_factor = 0.0;
            continue;
        }
        if (content_width > content_allowance) {
            plan.overfill_scale_factor = std::min(
                plan.overfill_scale_factor,
                static_cast<double>(content_allowance) /
                    static_cast<double>(content_width));
        }
    }
    plan.overfill_scale_factor =
        std::clamp(plan.overfill_scale_factor, 0.0, 1.0);
    return plan;
}

}  // namespace sharedatlas
