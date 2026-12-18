/*
 * ESP-IDF semaphore mock for host tests.
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <stdlib.h>

#include "FreeRTOS.h"

#ifdef __cplusplus
inline bool g_freertos_fail_next_take = false;
inline bool g_freertos_track_binary_semaphores = false;
#endif

#if defined(ESPECTRE_TEST_REAL_MUTEX)
#include <chrono>
#include <mutex>

static inline SemaphoreHandle_t xSemaphoreCreateMutex(void) { return new std::timed_mutex; }
static inline void vSemaphoreDelete(SemaphoreHandle_t semaphore) { delete static_cast<std::timed_mutex *>(semaphore); }
static inline BaseType_t xSemaphoreTake(SemaphoreHandle_t semaphore, TickType_t ticks) {
  auto *mutex = static_cast<std::timed_mutex *>(semaphore);
  if (ticks == portMAX_DELAY) {
    mutex->lock();
    return pdTRUE;
  }
  if (g_freertos_fail_next_take) {
    g_freertos_fail_next_take = false;
    return pdFALSE;
  }
  return mutex->try_lock_for(std::chrono::milliseconds(ticks * portTICK_PERIOD_MS)) ? pdTRUE : pdFALSE;
}
static inline BaseType_t xSemaphoreGive(SemaphoreHandle_t semaphore) {
  static_cast<std::timed_mutex *>(semaphore)->unlock();
  return pdTRUE;
}
#else
// Opt in to a nonblocking binary semaphore for tests that drive the producer explicitly.
typedef struct {
  int binary;
  int available;
} mock_semaphore_t;

static inline SemaphoreHandle_t xSemaphoreCreateMutex(void) {
  return calloc(1U, sizeof(mock_semaphore_t));
}
static inline SemaphoreHandle_t xSemaphoreCreateBinary(void) {
  mock_semaphore_t *state = (mock_semaphore_t *)calloc(1U, sizeof(mock_semaphore_t));
#ifdef __cplusplus
  if (state != NULL) state->binary = g_freertos_track_binary_semaphores;
#endif
  return state;
}
static inline void vSemaphoreDelete(SemaphoreHandle_t semaphore) { free(semaphore); }
static inline BaseType_t xSemaphoreTake(SemaphoreHandle_t semaphore, TickType_t ticks) {
  (void) ticks;
#ifdef __cplusplus
  if (g_freertos_fail_next_take) {
    g_freertos_fail_next_take = false;
    return pdFALSE;
  }
#endif
  mock_semaphore_t *state = (mock_semaphore_t *)semaphore;
  if (state == NULL || (state->binary && !state->available)) return pdFALSE;
  if (state->binary) state->available = 0;
  return pdTRUE;
}
static inline BaseType_t xSemaphoreGive(SemaphoreHandle_t semaphore) {
  mock_semaphore_t *state = (mock_semaphore_t *)semaphore;
  if (state == NULL || (state->binary && state->available)) return pdFALSE;
  if (state->binary) state->available = 1;
  return pdTRUE;
}
#endif
