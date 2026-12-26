// Host only. No retained pointers, CUDA objects, worker threads or TLS.
// The normal confidence policy already excluded unsafe/unavailable suffixes.
extern "C" int gguf_prefix_v1(const float * /*confidence*/, int available) {
    return available;
}
