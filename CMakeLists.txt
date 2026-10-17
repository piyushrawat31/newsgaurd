cmake_minimum_required(VERSION 3.16)
project(newsguard LANGUAGES NONE)

include(CTest)

if(BUILD_TESTING)
    find_program(PYTHON_EXECUTABLE NAMES python3 python REQUIRED)

    add_test(
        NAME pytest_suite
        COMMAND ${PYTHON_EXECUTABLE} -m pytest -v tests/
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME smoke_eval
        COMMAND ${PYTHON_EXECUTABLE} -m ng.eval --smoke --n 50
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )
endif()
