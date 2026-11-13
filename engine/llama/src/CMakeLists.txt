llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-hot-experts.cpp
    llama-hot-experts-plan.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
    ssd/options.cpp
    ssd/model-adapter.cpp
    ssd/model-source.cpp
    ssd/model-pages.cpp
)

add_library(llama
            ../include/llama.h
            ../include/llama-ssd.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

# InferSSD port (SSD-PORT.md): the SSD runtime headers of the CPU sink and the ggml-ssd core.
target_include_directories(llama PRIVATE ../ggml/src/ggml-cpu ../ggml/src)
target_link_libraries(llama PRIVATE ggml-ssd)
# llama owns each context's source index; the CPU sink borrows its source view.
if (LLAMA_SSD_STORE)
    target_link_libraries(llama PRIVATE ggml-ssd-c0-store)
    target_compile_definitions(llama PRIVATE LLAMA_SSD_STORE=1)
endif()
# autoengine (VBATCH.md): the verify-batch planner (Rust staticlib, C ABI aeb_*)
if (LLAMA_AE_VERIFY_BATCH)
    set(AE_VERIFY_BATCH_LIB "${LLAMA_AE_VERIFY_BATCH_DIR}/libverify_batch.a")
    if (NOT EXISTS "${AE_VERIFY_BATCH_LIB}" OR NOT EXISTS "${LLAMA_AE_VERIFY_BATCH_DIR}/verify_batch.h")
        message(FATAL_ERROR "LLAMA_AE_VERIFY_BATCH: ${LLAMA_AE_VERIFY_BATCH_DIR} lacks libverify_batch.a or verify_batch.h "
            "(run engine/build-vbatch-prep.sh)")
    endif()
    target_include_directories(llama PRIVATE "${LLAMA_AE_VERIFY_BATCH_DIR}")
    target_compile_definitions(llama PRIVATE LLAMA_AE_VERIFY_BATCH=1)
    target_link_libraries(llama PRIVATE "${AE_VERIFY_BATCH_LIB}" ${CMAKE_DL_LIBS} m)
    message(STATUS "LLAMA_AE_VERIFY_BATCH: ${AE_VERIFY_BATCH_LIB}")
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
