/*
 * Copyright © 2024 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_QUERY_POOL_H
#define PANVK_QUERY_POOL_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include <stdint.h>

#include "panvk_mempool.h"
#include "vk_query_pool.h"

#if PAN_ARCH >= 10
#include "panvk_cmd_buffer.h"
#endif

struct panvk_query_report {
   uint64_t value;
};

struct panvk_query_available_obj {
#if PAN_ARCH >= 10
   struct panvk_cs_sync32 sync_obj;
#else
   uint32_t value;
#endif
};

static_assert(sizeof(struct panvk_query_report) == 8,
              "panvk_query_report size is expected to be 8");

struct panvk_query_pool {
   struct vk_query_pool vk;

   uint32_t query_stride;
   uint32_t reports_per_query;

   struct panvk_priv_mem mem;
   struct panvk_priv_mem available_mem;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(panvk_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

static inline uint32_t
panvk_query_available_offset(struct panvk_query_pool *pool, uint32_t query)
{
   assert(query < pool->vk.query_count);
   return query * sizeof(struct panvk_query_available_obj);
}

static inline uint64_t
panvk_query_available_dev_addr(struct panvk_query_pool *pool, uint32_t query)
{
   return panvk_priv_mem_dev_addr(pool->available_mem) +
          panvk_query_available_offset(pool, query);
}

static inline uint64_t
panvk_query_offset(struct panvk_query_pool *pool, uint32_t query)
{
   assert(query < pool->vk.query_count);
   return query * (uint64_t)pool->query_stride;
}

static inline uint64_t
panvk_query_report_dev_addr(struct panvk_query_pool *pool, uint32_t query)
{
   return panvk_priv_mem_dev_addr(pool->mem) + panvk_query_offset(pool, query);
}

/* Query types whose results the Valhall job manager backend works out on the
 * CPU, when the batch holding the commands is submitted: a job chain can't
 * count primitives, and has nothing like the CSF command stream to accumulate
 * counters in memory. The memory of such a pool is only ever touched by the
 * CPU (see the PANVK_JM_QUERY_* fixups in jm/panvk_cmd_buffer.h and
 * panvk_jm_resolve_query_*() in jm/panvk_vX_gpu_queue.c), and every report of
 * a query is one of the values the query returns. */
static inline bool
panvk_query_pool_is_cpu_counted(const struct panvk_query_pool *pool)
{
#if PAN_ARCH == 9
   return pool->vk.query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT ||
          pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT;
#else
   return false;
#endif
}

/* How many 64-bit values one query of a CPU counted pool returns: the
 * primitives generated, or the primitives written and the primitives needed
 * of a transform feedback query, in that order. */
static inline uint32_t
panvk_query_pool_cpu_value_count(const struct panvk_query_pool *pool)
{
   return pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT ? 2
                                                                            : 1;
}

#endif
