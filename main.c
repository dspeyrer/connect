#include "ggml.h"
#include "llama.h"
#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define DLLEXPORT __declspec(dllexport)
#else
#define DLLEXPORT
#endif

static void batch_free(struct llama_batch batch) {
  if (batch.token)
    free(batch.token);
  if (batch.logits)
    free(batch.logits);
}

static struct llama_batch tokenize(const struct llama_vocab *vocab,
                                   const char *text) {
  int32_t text_len = (int32_t)strlen(text);
  // First, measure the size of the tokenized text
  int32_t n_tokens =
      -llama_tokenize(vocab, text, text_len, NULL, 0, true, true);

  llama_token *tokens = malloc(n_tokens * sizeof(*tokens));

  if (llama_tokenize(vocab, text, text_len, tokens, n_tokens, true, true) < 0) {
    fprintf(stderr, "%s: error: failed to tokenize the prompt\n", __func__);
    assert(0);
  }

  return llama_batch_get_one(tokens, n_tokens);
}

typedef struct {
  llama_token token;
  float logit;
} Result;

static char *format(const char *fmt, ...) {
  va_list args;
  va_list argsC;

  va_start(args, fmt);

  va_copy(argsC, args);
  size_t n = vsnprintf(NULL, 0, fmt, argsC) + 1;
  va_end(argsC);

  char *buf = malloc(n);

  vsnprintf(buf, n, fmt, args);
  va_end(args);

  return buf;
}

static double confidence(struct llama_context *ctx, struct llama_batch batch) {
  if (llama_decode(ctx, batch)) {
    printf("Decoding failure\n");
    return NAN;
  }

  int32_t n_vocab =
      llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
  // Get the logits for the current token.
  float *logits = llama_get_logits_ith(ctx, -1);

  float max_logit = logits[0];
  for (int i = 1; i < n_vocab; ++i)
    max_logit = max(max_logit, logits[i]);

  double sum_p = 0.0;
  for (int i = 0; i < n_vocab; ++i)
    sum_p += exp(logits[i] - max_logit);

  return sum_p;
}

double cross_entropy(struct llama_context *ctx, struct llama_batch batch) {
  if (llama_decode(ctx, batch)) {
    printf("Decoding failure\n");
    return NAN;
  }

  int32_t n_vocab =
      llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
  float *logits = llama_get_logits_ith(ctx, -1);

  float max_logit = logits[0];
  for (int i = 1; i < n_vocab; ++i)
    max_logit = max(max_logit, logits[i]);

  double sum_p = 0.0;
  for (int i = 0; i < n_vocab; ++i)
    sum_p += exp((double)logits[i] - (double)max_logit);

  double entropy = 0.0;
  for (int i = 0; i < n_vocab; i++) {
    double p = exp((double)logits[i] - (double)max_logit) / sum_p;

    if (p > 0.0)
      entropy -= p * log(p);
  }

  return entropy;
}

static double logprob(struct llama_context *ctx, struct llama_batch batch) {
  // We don't need to decode the last token, since we will get the logits for it
  // regardless.
  batch.n_tokens--;
  // Decode the batch, excluding the last token.
  if (llama_decode(ctx, batch)) {
    printf("Decoding failure\n");
    return NAN;
  }

  int32_t n_vocab =
      llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));

  int32_t count = 0;
  double sum = 0.0;

  for (int32_t t = 0; t < batch.n_tokens; t++) {
    // Skip tokens which we aren't calculating logits for.
    if (!batch.logits[t])
      continue;

    // Get the logits for the current token.
    float *logits = llama_get_logits_ith(ctx, t);

    if (!logits)
      continue;

    // Find the max logit for the current token.
    float max_logit = logits[0];
    for (int i = 1; i < n_vocab; ++i)
      max_logit = max(max_logit, logits[i]);

    // Get the softmax denominator for the current token.
    double sum_p = 0.0;
    for (int i = 0; i < n_vocab; ++i)
      sum_p += exp(logits[i] - max_logit);

    // Calculate the log-probability of the actual token that follows, adding it
    // to the total.
    sum += logits[batch.token[t + 1]] - max_logit - log(sum_p);
    count++;
  }

  // Return the average log-probability.
  return sum / count;
}

typedef struct {
  double score;
  char *desc;
} Sequence;

static int pstrcmp(const void *a, const void *b) {
  return strcmp(*(const char **)a, *(const char **)b);
}

static int pseqcmp(const void *a, const void *b) {
  double as = ((const Sequence *)a)->score;
  double bs = ((const Sequence *)b)->score;

  return (as < bs ? 1 : as > bs ? -1 : 0);
}

#define SEQ_N 1820

DLLEXPORT void runner_exec(struct llama_model *model) {
  //   char *words[16] = {
  //       "BLAST",    "BLOWOUT", "RAVE",   "BASH",   "CHARACTER", "FIBER",
  //       "MAKEUP",   "NATURE",  "DRAM",   "OUNCE",  "POUND",     "STONE",
  //       "EYELINER", "GLASSES", "MARBLE", "NEBULA",
  //   };

  //   char *words[16] = {
  //       "FIBER",     "STRAND",  "STRING",      "THREAD",

  //       "ABANDON",   "FREEDOM", "SPONTANEITY", "UNRESTRAINT",

  //       "DUMP",      "GARBAGE", "MONSTER",     "PICKUP",

  //       "BEN FOLDS", "JACKSON", "MAROON",      "MC",
  //   };

  char *words[16] = {
      "NET",     "SNARE",      "TANGLE",  "WEB",

      "CUP",     "KETTLE",     "TEABAG",  "WATER",

      "DIAMOND", "NAILS",      "ROCK",    "STEEL",

      "CANTAB",  "CYBERSPACE", "ICECAPS", "MAKESHIFT",
  };

  char *correct[4] = {0};

  for (int i = 0; i < 16; i += 4)
    correct[i / 4] = format("%12s %12s %12s %12s", words[i], words[i + 1],
                            words[i + 2], words[i + 3]);

  qsort(words, 16, sizeof(const char *), pstrcmp);

  struct llama_context_params ctxP = llama_context_default_params();
  const struct llama_vocab *vocab = llama_model_get_vocab(model);

  struct llama_context *ctx = llama_init_from_model(model, ctxP);

  int n = 0;

  Sequence seq[SEQ_N] = {0};

  //   struct llama_batch prompt = tokenize(
  //       vocab, "Connections is a word game that challenges players to find "
  //              "themes between words.\n\n"
  //              "Players are given 16 words and find groups of four items "
  //              "that share something in common.\n\n"
  //              "For example:\n\n"
  //              "BASS, FLOUNDER, SALMON, TROUT: fish\n"
  //              "ANT, DRILL, ISLAND, OPAL: things that start with fire\n");

  //   struct llama_batch prompt =
  //       tokenize(vocab, "Each of these groups of four share a common
  //       theme:\n\n"
  //                       "BASS, FLOUNDER, SALMON, TROUT — fish species\n"
  //                       "ANT, DRILL, ISLAND, OPAL — fire + ____\n");

  //   struct llama_batch prompt = tokenize(
  //       vocab, "In this word game, players must find the common theme "
  //              "shared between groups of four words. Here are some
  //              examples:\n" " - BASS, FLOUNDER, SALMON, TROUT — fish
  //              species\n" " - ANT, DRILL, ISLAND, OPAL — fire + ____\n");

  struct llama_batch prompt = tokenize(
      vocab,
      "Below are groupings of four words, along with whether the connection or "
      "common theme shared between them is \"strong\" or \"weak\".\n\n"
      "BASS, FLOUNDER, SALMON, TROUT — strong\n");

  if (llama_decode(ctx, prompt))
    printf("Decoding failure\n");

  batch_free(prompt);

  llama_seq_id restore_point =
      llama_memory_seq_pos_max(llama_get_memory(ctx), 0);

  for (size_t i = 0; i < 16; i++) {
    for (size_t j = i + 1; j < 16; j++) {
      for (size_t k = j + 1; k < 16; k++) {
        for (size_t l = k + 1; l < 16; l++) {
          char *prompt_words_a = format(" - %s, ", words[i]);
          //   char *prompt_words_a = format("%s, %s, %s, %s ", words[i],
          //   words[j], words[k], words[l]);
          char *prompt_words_b =
              format("%s, %s, %s", words[j], words[k], words[l]);

          struct llama_batch batch_a = tokenize(vocab, prompt_words_a);
          struct llama_batch batch_b = tokenize(vocab, prompt_words_b);

          free(prompt_words_a);
          free(prompt_words_b);

          batch_a.logits = malloc(batch_a.n_tokens);
          batch_b.logits = malloc(batch_b.n_tokens);

          memset(batch_a.logits, false, batch_a.n_tokens);
          memset(batch_b.logits, true, batch_b.n_tokens);

          llama_decode(ctx, batch_a);

          double p = logprob(ctx, batch_b);
          //   double p = confidence(ctx, batch_a);
          //   double p = cross_entropy(ctx, batch_a);

          // Clear the context memory.
          llama_memory_seq_rm(llama_get_memory(ctx), 0, restore_point + 1, -1);

          batch_free(batch_a);
          batch_free(batch_b);

          char *desc = format("p=%10f %12s %12s %12s %12s", p, words[i],
                              words[j], words[k], words[l]);

          seq[n].score = p;
          seq[n].desc = desc;

          printf("n=%4d/%d %s\r", n, SEQ_N, desc);

          n++;
        }
      }
    }
  }

  qsort(seq, SEQ_N, sizeof(Sequence), pseqcmp);

  for (int32_t i = 0; i < SEQ_N; i++) {
    for (int j = 0; j < 4; j++)
      if (strcmp(correct[j], seq[i].desc + 13) == 0) {
        printf("rank=%4d/%d %s\n", i, SEQ_N, seq[i].desc);
        break;
      }

    free(seq[i].desc);
  }

  llama_free(ctx);
}
