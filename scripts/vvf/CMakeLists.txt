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
