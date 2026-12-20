cmake_minimum_required(VERSION 3.24)
project(glint VERSION 0.4.1 LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT APPLE)
    message(WARNING "glint is designed natively for Apple Silicon (macOS Metal 4). Building host-only components.")
endif()

add_library(glint_core STATIC
    src/gguf.cpp
    src/kv_cache.cpp
    src/tokenizer.cpp
    src/dflash2.cpp
    src/server.cpp
)

if(APPLE)
    target_sources(glint_core PRIVATE src/metal/metal_engine.mm)
    target_compile_definitions(glint_core PUBLIC GLINT_HAS_METAL=1)
    target_link_libraries(glint_core PUBLIC
        "-framework Metal"
        "-framework Foundation"
        "-framework Accelerate"
        "-framework IOKit"
    )
    set_source_files_properties(src/metal/metal_engine.mm PROPERTIES
        COMPILE_FLAGS "-fobjc-arc"
    )
endif()

target_include_directories(glint_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(glint_core PRIVATE
    -O3
    -Wall
    -Wextra
    -Wno-unused-parameter
)

add_executable(glint src/main.cpp)
target_link_libraries(glint PRIVATE glint_core)
target_compile_options(glint PRIVATE -O3 -Wall -Wextra)

enable_testing()
add_executable(test_glint tests/test_glint.cpp)
target_link_libraries(test_glint PRIVATE glint_core)
target_compile_options(test_glint PRIVATE -O3 -Wall -Wextra)
add_test(NAME glint_unit_and_metal_tests COMMAND test_glint)
