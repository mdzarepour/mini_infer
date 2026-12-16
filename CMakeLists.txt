cmake_minimum_required(VERSION 3.20)
project(mini_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(cmake/Dependencies.cmake)

add_library(mini_infer_core STATIC
    src/gguf.cpp
    src/tokenizer.cpp
    src/model.cpp
    src/backend_scalar.cpp
    src/engine.cpp
)
target_include_directories(mini_infer_core PUBLIC include)
target_link_libraries(mini_infer_core PRIVATE ggml-base llama)

add_executable(mini_infer src/main.cpp)
target_link_libraries(mini_infer PRIVATE mini_infer_core CLI11::CLI11 llama)

foreach(target mini_infer_core mini_infer)
    target_compile_options(${target} PRIVATE -O3 -Wall -Wextra -Wpedantic)
endforeach()
