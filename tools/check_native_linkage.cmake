execute_process(COMMAND ldd "${BINARY}" RESULT_VARIABLE result
                OUTPUT_VARIABLE libs ERROR_VARIABLE errors)
message(STATUS "${libs}")
if(NOT result EQUAL 0 OR libs MATCHES "amdhip|hsa-runtime|hiprtc|rocr|not found")
    message(FATAL_ERROR "Unexpected native executable dependencies ${errors}")
endif()
