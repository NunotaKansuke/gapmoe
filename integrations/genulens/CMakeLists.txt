cmake_minimum_required(VERSION 3.19)
project(gapmoe_genulens LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

find_package(Python COMPONENTS Interpreter REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
        "import importlib.metadata as m; print(m.distribution('genulens').locate_file(''))"
    OUTPUT_VARIABLE genulens_prefix OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
find_library(genulens_core NAMES genulens_core
    PATHS "${genulens_prefix}/lib" "${genulens_prefix}/lib64" NO_DEFAULT_PATH REQUIRED)
find_path(genulens_include genulens/simulation/initialize.hpp
    PATHS "${genulens_prefix}/include" NO_DEFAULT_PATH REQUIRED)
list(APPEND CMAKE_PREFIX_PATH "$ENV{GSL_ROOT}")
find_package(GSL REQUIRED)

foreach(tool IN ITEMS calc_mass_dist calc_rho_profile calc_murel_dist generate_flow_samples)
    add_executable(${tool} ${tool}.cpp)
    target_include_directories(${tool} PRIVATE "${genulens_include}")
    target_link_libraries(${tool} PRIVATE "${genulens_core}" GSL::gsl GSL::gslcblas ${CMAKE_DL_LIBS})
    install(TARGETS ${tool} RUNTIME DESTINATION gapmoe_genulens/bin)
endforeach()
