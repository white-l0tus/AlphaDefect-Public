#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct Sts2AotiHandle Sts2AotiHandle;
// dtype codes: 0=f32, 1=i64, 2=i32, 3=bool(u8), 4=bf16(u16)
// 연속 호스트 메모리. 출력 data는 호출자가 제공하는 쓰기 가능한 버퍼다.
typedef struct {
    const void* data;
    int32_t dtype;
    int32_t ndim;
    const int64_t* shape;
} Sts2TensorDesc;

Sts2AotiHandle* sts2_aoti_load(const char* pt2_path, int32_t device_index, char* err_buf, size_t err_buf_len);
int32_t sts2_aoti_run(Sts2AotiHandle* handle, const Sts2TensorDesc* inputs, int32_t n_inputs,
                      Sts2TensorDesc* outputs, int32_t n_outputs, char* err_buf, size_t err_buf_len);
void sts2_aoti_free(Sts2AotiHandle* handle);
#ifdef __cplusplus
}
#endif
