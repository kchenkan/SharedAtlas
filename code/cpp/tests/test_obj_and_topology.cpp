#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>

#include "sharedatlas/mesh.hpp"
#include "sharedatlas/topology.hpp"

namespace {

class TemporaryObj {
public:
    explicit TemporaryObj(const std::string& contents) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() /
                ("sharedatlas_test_" + std::to_string(stamp) + ".obj");
        std::ofstream output(path_);
        output << contents;
    }

    ~TemporaryObj() { std::filesystem::remove(path_); }
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

}  // namespace

TEST_CASE("OBJ UV discontinuities recover charts and physical seam length") {
    TemporaryObj object(R"OBJ(v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3
f 1/4 3/5 4/6
)OBJ");
    const auto mesh = sharedatlas::load_obj(object.path());
    const auto topology = sharedatlas::extract_uv_charts(mesh);

    REQUIRE(mesh.triangles.size() == 2);
    REQUIRE(topology.chart_count == 2);
    REQUIRE(topology.seams.size() == 1);
    REQUIRE(topology.seam_length_raw == Catch::Approx(std::sqrt(2.0)));
    REQUIRE(topology.seam_length_normalized == Catch::Approx(std::sqrt(2.0)));
}

TEST_CASE("Non-triangulated OBJ faces are rejected descriptively") {
    TemporaryObj object(R"OBJ(v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
)OBJ");
    REQUIRE_THROWS_WITH(sharedatlas::load_obj(object.path()),
                        Catch::Matchers::ContainsSubstring("expected a triangulated face"));
}
