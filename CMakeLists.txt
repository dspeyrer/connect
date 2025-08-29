cmake_minimum_required(VERSION 3.5)
project(connect C)

include(FetchContent)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

FetchContent_Declare(
  llama
  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp
  GIT_TAG        b6199
)
FetchContent_MakeAvailable(llama)

add_executable(Runner runner.c)
add_library(Connect SHARED main.c)

target_link_libraries(Runner PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(Connect PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
