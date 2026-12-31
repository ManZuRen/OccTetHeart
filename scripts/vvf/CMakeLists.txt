cmake_minimum_required(VERSION 3.16)
project(occ_vvf LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_SANDBOX OFF CACHE BOOL "" FORCE)
set(USE_OPENMP ON CACHE BOOL "" FORCE)
set(GEOGRAM_LIB_ONLY ON CACHE BOOL "" FORCE)
set(GEOGRAM_WITH_GRAPHICS OFF CACHE BOOL "" FORCE)
add_subdirectory("${VVF_SOURCE}" vvf_core)
# Only build the published GeoGram surface-fitting executable.
add_subdirectory("${VVF_SOURCE}/examples/geogram" geogram_example)

# Leave upstream geogram_smooth untouched. Build a second executable from the
# pinned source, changing only its outer iteration cap to a runtime argument.
set(_vvf_original "${VVF_SOURCE}/examples/geogram/geogram_smooth.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_vvf_original}")
file(READ "${_vvf_original}" _vvf_src)
set(_vvf_cap "smoother.set_max_number_of_iteration(100);")
string(FIND "${_vvf_src}" "${_vvf_cap}" _vvf_cap_pos)
if(_vvf_cap_pos EQUAL -1)
    message(FATAL_ERROR "Pinned VVF iteration setter changed")
endif()
string(REPLACE "${_vvf_cap}" [=[
    unsigned cap = 100;
    if (argc == 4) {
        try {
            size_t end = 0;
            int parsed = std::stoi(argv[3], &end);
            if (parsed <= 0 || argv[3][end] != '\0') return EXIT_FAILURE;
            cap = static_cast<unsigned>(parsed);
        } catch (const std::exception&) {
            return EXIT_FAILURE;
        }
    } else if (argc != 3) {
        return EXIT_FAILURE;
    }
    std::cout << "[occ-vvf] outer_iteration_cap=" << cap << std::endl;
    smoother.set_max_number_of_iteration(cap);
]=] _vvf_capped_src "${_vvf_src}")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/geogram_smooth_capped.cpp"
     CONTENT "#include <string>
#include <exception>
${_vvf_capped_src}")
add_executable(geogram_smooth_capped "${CMAKE_CURRENT_BINARY_DIR}/geogram_smooth_capped.cpp")
target_link_libraries(geogram_smooth_capped PRIVATE Mesh_smoothing_3 geogram)

# Separate instrumented executable: the official outer-iteration callback
# copies actual mesh states. It never asks the solver to stop or changes its
# settings. Disk writes occur after optimization, not inside the callback.
string(REPLACE "smoother.run();" [=[
    std::vector<std::pair<unsigned, std::vector<GEO::vec3>>> snapshots;
    smoother.set_callback_function([&](const auto &status, const auto &, const auto &) {
        std::vector<GEO::vec3> points;
        points.reserve(mesh.vertices.nb());
        for (auto v : mesh.vertices) points.push_back(mesh.vertices.point(v));
        snapshots.emplace_back(status.outer_iter_nb, std::move(points));
        return false;
    });
    auto begin = std::chrono::steady_clock::now();
    smoother.run();
    std::cout << "[occ-vvf] solver_sec=" << std::setprecision(17)
              << std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()
              << std::endl;
]=] _vvf_video "${_vvf_capped_src}")
string(REPLACE "GEO::mesh_save(mesh, \"output.mesh\");" [=[
    if (!GEO::mesh_save(mesh, "output.mesh")) return EXIT_FAILURE;
    std::filesystem::create_directory("trajectory_raw");
    for (const auto &[iteration, points] : snapshots) {
        for (auto v : mesh.vertices) mesh.vertices.point(v) = points.at(v);
        if (!GEO::mesh_save(mesh, "trajectory_raw/iter_" + std::to_string(iteration) + ".mesh"))
            return EXIT_FAILURE;
    }
]=] _vvf_video "${_vvf_video}")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/geogram_smooth_trajectory.cpp"
     CONTENT "#include <chrono>
#include <iomanip>
#include <filesystem>
#include <string>
#include <exception>
${_vvf_video}")
add_executable(geogram_smooth_trajectory "${CMAKE_CURRENT_BINARY_DIR}/geogram_smooth_trajectory.cpp")
target_link_libraries(geogram_smooth_trajectory PRIVATE Mesh_smoothing_3 geogram)
