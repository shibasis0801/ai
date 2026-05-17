cmake_minimum_required(VERSION 3.25)

project(ai_cpp LANGUAGES CXX)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_ai_cpp src/bindings.cpp)
target_compile_features(_ai_cpp PRIVATE cxx_std_20)
target_include_directories(_ai_cpp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

if(MSVC)
    target_compile_options(_ai_cpp PRIVATE /W4 /permissive-)
else()
    target_compile_options(_ai_cpp PRIVATE -Wall -Wextra -Wpedantic)
endif()
