#CMakeLists不会写，这是ai写的

# ============================================================
#  anime_classify C++ 客户端
#  构建：cmake -S . -B build -A x64
#        cmake --build build --config Release
#  产物：build/bin/Release/anime_client.exe
# ============================================================
cmake_minimum_required(VERSION 3.20)
project(anime_client LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 可执行文件统一输出到 build/bin/<配置>/ 下
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# 源码中有中文时，MSVC 需要按 UTF-8 解析
if(MSVC)
    add_compile_options(/utf-8)
endif()

# ------------------------------------------------------------
# OpenCV 4.12.0（预编译库位于 D:\dev\opencv）
# VS 2026 的编译器比预编译库新，必须手动指定 ARCH / RUNTIME。
# 注意：OpenCV_DIR 指向的是 build 目录，而不是 lib 目录。
# ------------------------------------------------------------
set(OpenCV_DIR "D:/dev/opencv/build" CACHE PATH "OpenCV build directory")
set(OpenCV_ARCH x64)
set(OpenCV_RUNTIME vc16)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn)
message(STATUS "OpenCV ${OpenCV_VERSION} -> ${OpenCV_DIR} (${OpenCV_ARCH}/${OpenCV_RUNTIME})")

# ------------------------------------------------------------
# 客户端程序
# ------------------------------------------------------------
add_executable(anime_client client/main.cpp)
target_include_directories(anime_client PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(anime_client PRIVATE ${OpenCV_LIBS})

# 把 OpenCV 的运行时 DLL 复制到 exe 旁边，运行时不用改 PATH
add_custom_command(TARGET anime_client POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "D:/dev/opencv/build/x64/vc16/bin/opencv_world4120.dll"
            "$<TARGET_FILE_DIR:anime_client>"
)
