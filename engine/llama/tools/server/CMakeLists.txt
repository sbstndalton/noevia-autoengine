include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-schema.cpp
    server-schema.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})

# autoengine (council r3 item 6): prompt cache disk tier (Rust staticlib, C ABI spill_*)
if (LLAMA_AE_PROMPT_SPILL)
    set(AE_PROMPT_SPILL_LIB "${LLAMA_AE_VERIFY_BATCH_DIR}/libprompt_spill.a")
    if (NOT EXISTS "${AE_PROMPT_SPILL_LIB}" OR NOT EXISTS "${LLAMA_AE_VERIFY_BATCH_DIR}/prompt_spill.h")
        message(FATAL_ERROR "LLAMA_AE_PROMPT_SPILL: ${LLAMA_AE_VERIFY_BATCH_DIR} lacks libprompt_spill.a or prompt_spill.h "
            "(run engine/build-vbatch-prep.sh)")
    endif()
    target_include_directories(${TARGET} PRIVATE "${LLAMA_AE_VERIFY_BATCH_DIR}")
    target_compile_definitions(${TARGET} PUBLIC LLAMA_AE_PROMPT_SPILL=1)
    target_link_libraries(${TARGET} PUBLIC "${AE_PROMPT_SPILL_LIB}" ${CMAKE_DL_LIBS} m rt util)
    # keep its Rust std copy out of the dynamic symbol table (libllama.so carries verify-batch's)
    target_link_options(${TARGET} INTERFACE "LINKER:--exclude-libs,libprompt_spill.a")
    message(STATUS "LLAMA_AE_PROMPT_SPILL: ${AE_PROMPT_SPILL_LIB}")
endif()

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-server executable

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
