#pragma once

#include <filesystem>
#include <string>

#include <nlohmann/json.hpp>

#include "sharedatlas/metrics.hpp"

namespace sharedatlas {

nlohmann::ordered_json metric_report_to_json(const MetricReport& report);
void write_metric_report(const MetricReport& report, const std::filesystem::path& path);

}  // namespace sharedatlas

