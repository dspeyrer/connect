#include "ggml.h"
#define DLO_IMPL
#include "dlo.h"
#undef DLO_IMPL

#include "llama.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void log_callback(enum ggml_log_level level, const char *text,
                         void *user_data) {
  if (level < GGML_LOG_LEVEL_WARN)
    return;

  switch (level) {
  case GGML_LOG_LEVEL_DEBUG:
    printf("\x1B[1;35m[DEBUG] \x1B[0m%s", text);
    break;
  case GGML_LOG_LEVEL_INFO:
    printf("\x1B[1;32m[INFO]  \x1B[0m%s", text);
    break;
  case GGML_LOG_LEVEL_WARN:
    printf("\x1B[1;33m[WARN]  \x1B[0m%s", text);
    break;
  case GGML_LOG_LEVEL_ERROR:
    printf("\x1B[1;31m[ERROR] \x1B[0m%s", text);
    break;
  case (GGML_LOG_LEVEL_CONT):
    printf("%s", text);
    break;
  default:
    assert(0);
  }
}

int main(int argc, char **argv) {
  if (argc < 3) {
    printf("Usage: %s <path/to/model.gguf> <path/to/build>", argv[0]);
    return 1;
  }

  const char *model_path = argv[1];
  const char *backends_path = argv[2];

  llama_log_set(log_callback, NULL);
  ggml_backend_load_all_from_path(backends_path);

  struct llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = 99;

  int64_t a = ggml_time_us();

  struct llama_model *model =
      llama_model_load_from_file(model_path, model_params);

  if (model == NULL) {
    fprintf(stderr, "%s: error: unable to load model\n", __func__);
    return 1;
  }

  int64_t b = ggml_time_us();

  printf("Loaded model in %fs -- ready!\n", (b - a) / 1000000.0);

  while (true) {
    switch (getchar()) {
    case 'r': {
      void *handle = dlopen("Connect.dll", 0);

      if (!handle) {
        printf("Failed to load runner\n");
        continue;
      }

      void (*exec)(struct llama_model *) = dlsym(handle, "runner_exec");
      exec(model);

      if (dlclose(handle))
        printf("Failed to close runner\n");
    } break;

    case 'q':
      goto exit;
    default:
      continue;
    }
  }

exit:
  llama_model_free(model);
  return 0;
}
