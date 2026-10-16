// mgk_serve.cpp — gfx906 megakernel serving rail (dot4_serve.so pattern).
// First artifact: the ABI skeleton + a health/version probe. Real kernels
// (mlp_layer3 first) link/copy in here behind the same extern "C" surface.
#include <cstdio>
extern "C" {
// Version/health probe — the python rail calls this at load to fail loudly.
int mgk_serve_version() { return 1; }
const char* mgk_serve_status() { return "mgk_serve rail v1 (stub build)"; }
}
