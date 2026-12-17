// The engine as a shared library (p86lib.dll / p86lib.so), loaded from Python with ctypes.
// Same code as the p86 and solve programs; see dashboard/engine.py.
//   p86_call(argc, argv)  -> JSON text (free with p86_free); argv[0] is ignored, argv[1] = command
//   p86_solve(argc, argv) -> 0 on success; creates the column tables, like the solve program
#ifndef P86_LIB
#define P86_LIB
#endif
#include "p86.cpp"
#include "solve.cpp"
#include <cstdlib>

#ifdef _WIN32
#define P86_EXPORT extern "C" __declspec(dllexport)
#else
#define P86_EXPORT extern "C" __attribute__((visibility("default")))
#endif

P86_EXPORT char* p86_call(int argc, char** argv) {
    std::string s = p86_run(argc, argv);
    char* r = (char*)malloc(s.size() + 1);
    memcpy(r, s.c_str(), s.size() + 1);
    return r;
}
P86_EXPORT void p86_free(char* p) { free(p); }
P86_EXPORT int p86_solve(int argc, char** argv) {
    try { int r = solve_main(argc, argv); fflush(stdout); return r; }
    catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}
P86_EXPORT int p86_version() { return 1; }
