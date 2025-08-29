#ifdef _WIN32

#include <strsafe.h>
#include <windows.h>

void *dlopen(const char *filename, int flag);
void *dlsym(void *handle, const char *symbol);
int dlclose(void *handle);

#ifdef DLO_IMPL

void *dlopen(const char *filename, int flag) { return LoadLibrary(filename); }

void *dlsym(void *handle, const char *symbol) {
  return GetProcAddress(handle, symbol);
}

int dlclose(void *handle) { return !FreeLibrary(handle); }

#endif // DLO_IMPL

#elif // _WIN32
#include <dlfcn.h>
#endif
