configure_file(testdir.h.in ${CMAKE_CURRENT_BINARY_DIR}/testdir.h @ONLY)
include_directories(${CMAKE_CURRENT_BINARY_DIR})

set(LIBIME_SINGLE_FILE_TEST
    testtable
    testpinyindata
    testpinyinencoder
    testinputbuffer
    testhistorybigram
    testshuangpinprofile
    testtrie
    testautophrasedict
    testtablerule
    )

if (ENABLE_DATA)
    list(APPEND LIBIME_SINGLE_FILE_TEST
         testpinyinime_unit
         testdecoder
         testpinyincontext
         testpinyindictionary
         testprediction
         testpinyinprediction
         testtableime_unit
         )
endif()

foreach(TESTCASE ${LIBIME_SINGLE_FILE_TEST})
    add_executable(${TESTCASE} ${TESTCASE}.cpp)
    target_link_libraries(${TESTCASE} LibIME::Core LibIME::Pinyin LibIME::Table )
    add_test(NAME ${TESTCASE}
             COMMAND ${TESTCASE})
endforeach()

if (ENABLE_DATA)
    add_dependencies(testpinyinime_unit lm)
    add_dependencies(testdecoder dict lm)
    add_dependencies(testpinyincontext lm)
    add_dependencies(testpinyindictionary dict)
    add_dependencies(testprediction lm)
    add_dependencies(testpinyinprediction lm)
    add_dependencies(testtableime_unit lm)
endif()

if (ENABLE_TOOLS)
    add_executable(testprediction_cli testprediction_cli.cpp)
    target_link_libraries(testprediction_cli LibIME::Core)
    target_compile_definitions(testprediction_cli PRIVATE
        LIBIME_PREDICTION_BIN="$<TARGET_FILE:libime_prediction>"
        LIBIME_SLM_BUILD_BINARY_BIN="$<TARGET_FILE:libime_slm_build_binary>")
    add_dependencies(testprediction_cli libime_prediction libime_slm_build_binary)
    add_test(NAME testprediction_cli
             COMMAND testprediction_cli)

    add_executable(testpinyincacheparity testpinyincacheparity.cpp)
    target_link_libraries(testpinyincacheparity LibIME::Core LibIME::Pinyin)
    target_compile_definitions(testpinyincacheparity PRIVATE
        LIBIME_SLM_BUILD_BINARY_BIN="$<TARGET_FILE:libime_slm_build_binary>")
    add_dependencies(testpinyincacheparity libime_slm_build_binary)
    add_test(NAME testpinyincacheparity
             COMMAND testpinyincacheparity)
endif()

add_executable(triebench triebench.cpp)
target_link_libraries(triebench LibIME::Core)

add_executable(testmodel testmodel.cpp)
target_link_libraries(testmodel LibIME::Core)

add_executable(testusermodel testusermodel.cpp)
target_link_libraries(testusermodel LibIME::Core)

add_executable(testpinyinime testpinyinime.cpp)
target_link_libraries(testpinyinime LibIME::Pinyin)

add_executable(testtableime testtableime.cpp)
target_link_libraries(testtableime LibIME::Table)
