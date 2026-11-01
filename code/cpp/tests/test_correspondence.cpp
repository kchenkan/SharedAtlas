#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>

#include "sharedatlas/correspondence.hpp"

namespace {

std::filesystem::path fixture(const char* name) {
    return std::filesystem::path(SHAREDATLAS_SOURCE_DIR) / "data" / "synthetic" /
           name;
}

class TemporaryManifest {
public:
    explicit TemporaryManifest(const std::string& contents) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() /
                ("sharedatlas_repeat_" + std::to_string(stamp) + ".json");
        std::ofstream output(path_);
        output << contents;
    }
    ~TemporaryManifest() { std::filesystem::remove(path_); }
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

}  // namespace

TEST_CASE("Exact repeat manifest validates four rigid components") {
    const auto mesh = sharedatlas::load_obj(fixture("four_squares.obj"));
    const auto components = sharedatlas::extract_mesh_components(mesh);
    const auto repeats = sharedatlas::load_repeat_manifest(
        fixture("four_squares_repeats.json"), mesh);

    REQUIRE(components.size() == 4);
    REQUIRE(repeats.groups.size() == 1);
    REQUIRE(repeats.groups.front().members.size() == 3);
    REQUIRE(repeats.groups.front().canonical_component_id == 0);
    REQUIRE(repeats.groups.front().permission ==
            sharedatlas::ReusePermission::MayShare);
}

TEST_CASE("Canonical UV indices are transferred to every member face corner") {
    const auto mesh = sharedatlas::load_obj(fixture("four_squares.obj"));
    const auto repeats = sharedatlas::load_repeat_manifest(
        fixture("four_squares_repeats.json"), mesh);
    const auto transferred = sharedatlas::transfer_canonical_uvs(mesh, repeats);

    for (int member = 1; member < 4; ++member) {
        for (int local_face = 0; local_face < 2; ++local_face) {
            const auto& canonical = transferred.triangles[static_cast<std::size_t>(local_face)];
            const auto& physical =
                transferred.triangles[static_cast<std::size_t>(member * 2 + local_face)];
            REQUIRE(physical.texcoord_indices == canonical.texcoord_indices);
        }
    }
}

TEST_CASE("A repeat group can be rebased through any member correspondence") {
    const auto mesh = sharedatlas::load_obj(fixture("four_squares.obj"));
    const auto repeats = sharedatlas::load_repeat_manifest(
        fixture("four_squares_repeats.json"), mesh);
    const auto rebased = sharedatlas::rebase_repeat_canonicals(repeats, {3});
    REQUIRE(rebased.groups.front().canonical_component_id == 3);
    REQUIRE(rebased.groups.front().members.size() == 3);

    const auto transferred = sharedatlas::transfer_canonical_uvs(mesh, rebased);
    const auto& selected = repeats.components.at(3);
    for (const auto& component : repeats.components) {
        for (std::size_t local_face = 0; local_face < component.faces.size();
             ++local_face) {
            const auto& expected = transferred.triangles.at(
                static_cast<std::size_t>(selected.faces.at(local_face)));
            const auto& actual = transferred.triangles.at(
                static_cast<std::size_t>(component.faces.at(local_face)));
            REQUIRE(actual.texcoord_indices == expected.texcoord_indices);
        }
    }
}

TEST_CASE("A non-bijective correspondence map is rejected") {
    const auto mesh = sharedatlas::load_obj(fixture("four_squares.obj"));
    TemporaryManifest manifest(R"JSON({
      "version": 1,
      "repeat_groups": [{
        "id": "bad",
        "canonical_component": 0,
        "members": [{
          "component": 1,
          "vertex_to_canonical": [0, 0, 2, 3],
          "face_to_canonical": [0, 1]
        }]
      }]
    })JSON");
    REQUIRE_THROWS_WITH(
        sharedatlas::load_repeat_manifest(manifest.path(), mesh),
        Catch::Matchers::ContainsSubstring("not bijective"));
}
