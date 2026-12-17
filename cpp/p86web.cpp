// The engine for the browser (WebAssembly, built with Emscripten; see .github/workflows/build-engine.yml).
// Same code as the p86 program and library; one cached context to save memory.
#define P86_LIB
#define P86_CONTEXTS 1
#include "p86.cpp"
#include <cstdlib>
#include <emscripten/emscripten.h>

extern "C" {
EMSCRIPTEN_KEEPALIVE char* p86_call(int argc, char** argv) {
    std::string s = p86_run(argc, argv);
    char* r = (char*)malloc(s.size() + 1);
    memcpy(r, s.c_str(), s.size() + 1);
    return r;
}
EMSCRIPTEN_KEEPALIVE void p86_free(char* p) { free(p); }
}
